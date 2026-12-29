"""Object flow in the image plane and the reward computed from it, following OmniTacTune and GenFlowRL (arXiv 2508.11049).

Everything here uses 2D points only: 32 tracked points on the charger, (u, v) divided by the image size, and the flow that
the generator predicted from the first image. No simulator state enters.
"""
import torch

L, N_POINTS = 30, 32                                                         # sub-goals, keypoints
SWITCH = .03                                                                 # a sub-goal is reached within this mean distance (paper)
SELECT = torch.tensor([r * 32 + c for r in (3, 12, 20, 28) for c in (2, 6, 10, 14, 17, 21, 25, 29)])       # keypoints among the 32 x 32 points
FLOW_DIM = 2 + 6 + 2 + 6 + 6
IMAGE, PX_PER_MM = 256, .86                                                  # image size [px]; scale of the image at the strip


def affine(k0, k):
    """Least-squares A, c with k ~ (k0 - mean(k0)) A + c. k0 (B, P, 2), k (B, ..., P, 2) -> A (B, ..., 2, 2), c (B, ..., 2)."""
    x = k0 - k0.mean(-2, keepdim=True)
    c = k.mean(-2)
    pinv = torch.linalg.solve(x.transpose(-1, -2) @ x, x.transpose(-1, -2))
    while pinv.dim() < k.dim():
        pinv = pinv.unsqueeze(1)
    return pinv @ (k - c.unsqueeze(-2)), c


def relative(k0, k):
    """Transformation k0 -> k as 6 numbers: affine matrix minus identity, shift of the centre. Also returns the centre of k."""
    A, c = affine(k0, k)
    shift = c - k0.mean(-2).view(len(k0), *[1] * (c.dim() - 2), 2)
    return torch.cat([(A - torch.eye(2, device=k.device)).flatten(-2), shift], -1), c


def subgoals(track, k0):
    """Generated track (B, 32, 1024, 2) and its first points (B, 1024, 2) -> sub-goals (B, L, 32, 2). The charger is rigid, so
    each frame is replaced by its best affine map, which averages out the generator's noise over 1024 points."""
    A, c = affine(k0, track)
    q = torch.linspace(0, track.shape[1] - 1, L, device=track.device)
    i = q.long().clamp(max=track.shape[1] - 2)
    w = q - i
    A = A[:, i] * (1 - w)[None, :, None, None] + A[:, i + 1] * w[None, :, None, None]
    c = c[:, i] * (1 - w)[None, :, None] + c[:, i + 1] * w[None, :, None]
    return (k0[:, SELECT.to(k0.device)] - k0.mean(1, keepdim=True))[:, None] @ A + c[:, :, None]


class ObjectFlow:
    """Flow observation of the policies. The current sub-goal stays until the keypoints are close to it."""

    def reset(self, k0, goals):
        self.k0, self.goals = k0, goals
        self.level = torch.zeros(len(k0), dtype=torch.long, device=k0.device)
        self.goal_maps, self.goal_centres = relative(k0, goals)
        return self.update(k0)

    def update(self, k):
        """Keypoints (B, 32, 2) -> (B, FLOW_DIM): centre and motion so far, centre and motion of the sub-goal, motion still to go."""
        i = torch.arange(len(k), device=k.device)
        for _ in range(L):
            reached = ((k - self.goals[i, self.level]).norm(dim=-1).mean(-1) < SWITCH) & (self.level < L - 1)
            if not reached.any():
                break
            self.level = self.level + reached.long()
        moved, centre = relative(self.k0, k)
        to_go, _ = relative(k, self.goals[i, self.level])
        return torch.cat([centre, moved, self.goal_centres[i, self.level], self.goal_maps[i, self.level], to_go], -1)


class FlowReward:
    """reward = scale * ( (1 - w) * min(progress, cap) + w * align - 1 ), both terms in [0, 1]

    progress  sub-goals reached along the generated flow, as in the paper
    align     1 - tanh( e / 2 mm ), e = mean distance of the keypoints to the last part of the generated flow (from 8 mm above
              the strip until seated). Without it, all positions on the surface of the strip pay almost the same.

    The cap keeps "resting on the strip" well below "inserted". Success pays 0 and ends the episode, so finishing early is best.
    """
    SPACING = .05                                                            # distance over which progress grows between two sub-goals
    INSERTION_PX = 20                                                        # length of the last part of the flow

    def __init__(self, cfg):
        self.cfg = cfg

    def reset(self, goals):
        self.goals = goals
        self.level = torch.zeros(len(goals), dtype=torch.long, device=goals.device)
        self.line = self.insertion(goals)

    def insertion(self, goals, samples=40):
        """The last INSERTION_PX of the generated flow as (B, samples, 32, 2)."""
        c = goals.mean(2)
        step = (c[:, 1:] - c[:, :-1]).norm(dim=-1)
        left = torch.cat([step.flip(1).cumsum(1).flip(1), torch.zeros_like(step[:, :1])], 1)
        first = (left > self.INSERTION_PX / IMAGE).sum(1).clamp(max=L - 2).float()
        q = first[:, None] + (L - 1 - first)[:, None] * torch.linspace(0, 1, samples, device=goals.device)
        i = q.long().clamp(max=L - 2)
        w = (q - i)[..., None, None]
        b = torch.arange(len(goals), device=goals.device)[:, None]
        return goals[b, i] * (1 - w) + goals[b, i + 1] * w

    def progress(self, k):
        i, index = torch.arange(len(k), device=k.device), torch.arange(L, device=k.device)
        distance = (k[:, None] - self.goals).norm(dim=-1).mean(-1)
        reached = ((distance < SWITCH) * (index + 1)).max(1)[0]              # any later sub-goal counts, go on from there
        self.level = torch.maximum(self.level, reached.clamp(max=L - 1))
        return self.level / L + (1 - (distance[i, self.level] / self.SPACING).clamp(0, 1)) / L

    def align(self, k):
        e = (k[:, None] - self.line).norm(dim=-1).mean(-1).min(1)[0] * IMAGE / PX_PER_MM
        return 1 - torch.tanh(e / self.cfg.align_mm)

    def __call__(self, progress, align):
        w = self.cfg.align_weight
        return self.cfg.reward_scale * ((1 - w) * progress.clamp(max=self.cfg.progress_cap) + w * align - 1)
