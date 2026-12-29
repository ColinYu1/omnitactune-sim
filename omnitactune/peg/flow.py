"""Object flow: the reference motion of the peg, the flow observation and the flow reward.

OmniTacTune predicts the object flow with a video-conditioned generator and tracks the real object with a point
tracker. In simulation both are replaced by geometry: the reference flow is an analytic trajectory of the peg, and
the current keypoints come from the simulated peg pose. Everything after that (sub-goals, flow observation, dense
progress reward) keeps the role it has in the paper. Dense rewards from object flow go back to GenFlowRL (arXiv 2508.11049).

    reference trajectory     L = 30 peg poses = 18 (move above the hole and upright the peg) + 12 (straight down)
    keypoints                32 points on the peg surface (4 rings of 8), carried along the trajectory
    observation              keypoints now, and the arrow from each keypoint to the next sub-goal, in the image (u, v, depth)
    progress p in [0, 1]     1 - 0.5 * path_term - 0.5 * align_term        (see `FlowReward`)
    reward                   REWARD_SCALE * (p - 1) at every step; 0 at the step that completes the insertion
"""
import torch

from ..geometry import quat_from_angle_axis, quat_mul, quat_rotate, transform_points

# reference trajectory
N_APPROACH, N_INSERT = 18, 12
L = N_APPROACH + N_INSERT
HOVER = 0.008                 # the approach ends this far above the hole opening [m]
PEG_DIAMETER = 0.016
N_RINGS, N_PER_RING = 4, 8
N_KEYPOINTS = N_RINGS * N_PER_RING
LOOKAHEAD = 2                 # sub-goal = nearest trajectory pose + LOOKAHEAD

# reward
INSERT_WEIGHT = 3.0           # weight of the insertion part when the length of the path is added up
OFF_PATH_WEIGHT = 1.5         # price per metre for moving to a trajectory pose directly instead of along the path
PATH_NORM = 0.35              # weighted distance to go at which the path term saturates [m]
ALIGN_SCALE = 0.004           # length scale of the alignment term [m]
REWARD_SCALE = 0.2

FLOW_DIM = N_KEYPOINTS * 3 * 2 + 1 + N_RINGS * 3


def peg_keypoints(length, device):
    """32 surface points in the peg frame: 4 rings from the tip (z = 0) to the top, 8 points each."""
    z = torch.linspace(0, length, N_RINGS, device=device)
    th = torch.arange(N_PER_RING, device=device) * (2 * torch.pi / N_PER_RING)
    zz, tt = torch.meshgrid(z, th, indexing='ij')
    r = PEG_DIAMETER / 2
    return torch.stack([r * tt.cos(), r * tt.sin(), zz], -1).view(-1, 3)


def rings_to_axis(points):
    """(..., 32, C) surface keypoints -> (..., 4, C) points on the peg axis. Spin about the axis cancels out."""
    return points.unflatten(-2, (N_RINGS, N_PER_RING)).mean(-2)


def reference_trajectory(peg_pos, peg_quat, hole_pos, hole_depth, keypoints):
    """Keypoints of the reference motion, (B, L, 32, 3).

    peg_pos is the peg tip, hole_pos the bottom of the hole. First the tip moves in a straight line to HOVER above the
    opening while the peg turns upright (both with a smooth start and stop), then it goes straight down to the bottom.
    """
    up = torch.zeros_like(peg_pos)
    up[:, 2] = 1
    axis = quat_rotate(peg_quat, up)                                 # peg axis now
    rot_axis = torch.cross(axis, up, dim=-1)
    s = rot_axis.norm(dim=-1)
    tilt = torch.atan2(s, axis[:, 2])                                # shortest rotation that makes the peg vertical
    rot_axis = rot_axis / s.clamp(min=1e-8)[:, None]
    above = hole_pos.clone()
    above[:, 2] += hole_depth + HOVER

    poses = []
    for i in range(1, N_APPROACH + 1):
        u = i / N_APPROACH
        u = u * u * (3 - 2 * u)
        quat = quat_mul(quat_from_angle_axis(tilt * u, rot_axis), peg_quat)
        poses.append(transform_points(quat, peg_pos + (above - peg_pos) * u, keypoints))
    quat = quat_mul(quat_from_angle_axis(tilt, rot_axis), peg_quat)
    for i in range(1, N_INSERT + 1):
        poses.append(transform_points(quat, above + (hole_pos - above) * (i / N_INSERT), keypoints))
    return torch.stack(poses, 1)


class FlowReward:
    """Dense progress along the reference trajectory `traj` (B, L, 32, 3).

    path_term   how far the peg still has to travel: for every trajectory pose l, 1.5 x the distance to l plus the length
                of the path from l to the end; the cheapest l counts. Divided by 0.35 m, at most 1.
                Far away the cheapest way is along the reference path. Near the hole it is the last pose itself, because
                1.5 per metre is less than the weight 3 of the insertion: there the term is 1.5 x (distance to the final
                pose). It leads the peg to the hole from anywhere, but hardly changes with a millimetre of misalignment.
    align_term  tanh(e / 4 mm), e = mean distance of the peg axis to the insertion segment (hover pose -> bottom).
                It is about 1 far away and becomes sensitive when the peg is near the hole, which is where a residual of
                a few millimetres decides between sliding in and getting stuck on the rim.
    """

    def __init__(self, traj):
        self.traj = traj
        seg = (traj[:, 1:] - traj[:, :-1]).norm(dim=-1).mean(-1)     # mean keypoint motion between consecutive poses
        seg[:, N_APPROACH - 1:] *= INSERT_WEIGHT
        to_go = seg.flip(1).cumsum(1).flip(1)
        self.to_go = torch.cat([to_go, torch.zeros_like(to_go[:, :1])], 1)            # (B, L), 0 at the last pose
        insert = rings_to_axis(traj[:, N_APPROACH - 1:]).flatten(2)                   # (B, N_INSERT + 1, 12)
        self.seg_a, self.seg_ab = insert[:, :-1], insert[:, 1:] - insert[:, :-1]

    def distances(self, keypoints):
        """Mean keypoint distance to every trajectory pose, (B, L)."""
        return (self.traj - keypoints[:, None]).norm(dim=-1).mean(-1)

    def path_term(self, keypoints):
        cost = (self.distances(keypoints) * OFF_PATH_WEIGHT + self.to_go).min(1).values
        return (cost / PATH_NORM).clamp(max=1.)

    def align_term(self, keypoints):
        x = rings_to_axis(keypoints).flatten(1)[:, None]             # the 4 axis points as one 12-D point
        u = ((x - self.seg_a) * self.seg_ab).sum(-1) / (self.seg_ab ** 2).sum(-1).clamp(min=1e-12)
        closest = self.seg_a + u.clamp(0, 1)[..., None] * self.seg_ab
        error = (closest - x).unflatten(-1, (N_RINGS, 3)).norm(dim=-1).mean(-1).min(1).values
        return torch.tanh(error / ALIGN_SCALE)

    def progress(self, keypoints):
        """p in [0, 1]: 0 = far away, 1 = the peg is at the bottom of the hole."""
        return 1 - .5 * self.path_term(keypoints) - .5 * self.align_term(keypoints)


def reward(progress, success):
    """Per-step reward. A successful episode ends, and its last step counts as progress 1.

    Shifting the reward from p to p - 1 makes ending the episode equivalent to staying at p = 1 for ever: both add
    exactly 0 from then on. So finishing early is never worse than hovering next to the hole and collecting reward.
    """
    return REWARD_SCALE * (torch.where(success, torch.ones_like(progress), progress) - 1)


class ObjectFlow:
    """Flow observation and progress for a batch of environments. Uses the simulator's peg and hole pose."""

    def __init__(self, env):
        self.env = env
        self.keypoints = peg_keypoints(env.peg_length, env.device)

    def reset(self):
        """Plan the reference flow from the current peg pose. Returns (observation, progress)."""
        env = self.env
        self.traj = reference_trajectory(env.peg_pos.clone(), env.peg_quat.clone(), env.hole_pos.clone(), env.hole_depth, self.keypoints)
        self.traj_uvd = env.project(self.traj.flatten(1, 2)).view(env.n, L, N_KEYPOINTS, 3)
        self.reward = FlowReward(self.traj)
        self.subgoal = torch.zeros(env.n, dtype=torch.long, device=env.device)
        self.rows = torch.arange(env.n, device=env.device)
        return self.update()

    def update(self):
        now = transform_points(self.env.peg_quat, self.env.peg_pos, self.keypoints)
        # sub-goal: a little ahead of the nearest reference pose, never moving backwards
        nearest = self.reward.distances(now).argmin(1)
        self.subgoal = torch.maximum(self.subgoal, (nearest + LOOKAHEAD).clamp(max=L - 1))
        now_uvd, goal_uvd = self.env.project(now), self.traj_uvd[self.rows, self.subgoal]
        arrows = goal_uvd - now_uvd                                   # the object flow still to be executed
        fine = torch.tanh(rings_to_axis(arrows) * arrows.new_tensor([60., 60., 300.]))         # magnified, for the last millimetres
        self.now_uvd = now_uvd
        obs = torch.cat([now_uvd.flatten(1), (arrows * 10).flatten(1), self.subgoal[:, None] / L, fine.flatten(1)], -1)
        return obs, self.reward.progress(now)
