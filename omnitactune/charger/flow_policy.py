"""Flow policy of OmniTacTune: flow observation + proprioception -> chunk of 8 actions (x, y, z, yaw)."""
import torch
import torch.nn as nn

from .flow import FLOW_DIM

CHUNK, ACTION_DIM, PROPRIO_DIM = 8, 4, 6


def proprio6(p):
    """InsertionEnv.proprio() (11) -> hand position (3), cos and sin of its yaw (2), finger opening (1)."""
    return torch.cat([p[..., :3], p[..., 3:5], p[..., 9:].sum(-1, keepdim=True)], -1)


def mlp(i, o, hidden=256):
    return nn.Sequential(nn.Linear(i, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, o))


class FlowPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.flow, self.proprio = mlp(FLOW_DIM, 128), mlp(PROPRIO_DIM, 128)
        self.head = nn.Sequential(nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, CHUNK * ACTION_DIM))
        for name, dim in (('flow', FLOW_DIM), ('proprio', PROPRIO_DIM)):     # normalisation, also used by the residual
            self.register_buffer(f'{name}_mean', torch.zeros(dim))
            self.register_buffer(f'{name}_std', torch.ones(dim))

    def normalize(self, flow, proprio):
        return (flow - self.flow_mean) / self.flow_std, (proprio - self.proprio_mean) / self.proprio_std

    def forward(self, flow, proprio):
        f, q = self.normalize(flow, proprio)
        return self.head(torch.cat([self.flow(f), self.proprio(q)], -1)).view(-1, CHUNK, ACTION_DIM)


def load_flow_policy(path, device='cuda'):
    policy = FlowPolicy().to(device)
    policy.load_state_dict(torch.load(path, map_location=device))
    return policy.eval().requires_grad_(False)
