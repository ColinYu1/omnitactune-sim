"""Tactile encoder, residual actor and twin critic."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ACTION_DIM = 6                                                        # peg insertion; the charger uses 4

MARKER_DIM = 2 * 9 * 7 * 2                                            # two fingers, 9 x 7 markers, (dx, dy)
LATENT_DIM = 32


class TactileEncoder(nn.Module):
    """MLP on the marker displacements of two consecutive frames, with a reconstruction decoder as regulariser."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(MARKER_DIM * 2, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, LATENT_DIM), nn.LayerNorm(LATENT_DIM), nn.Tanh())
        self.decoder = nn.Sequential(nn.Linear(LATENT_DIM, 128), nn.GELU(), nn.Linear(128, MARKER_DIM))

    def forward(self, previous, current):
        return self.encoder(torch.cat([previous, current], -1))


class ResidualActor(nn.Module):
    """Squashed Gaussian over the residual, in units of the residual limit. Starts at zero mean."""

    def __init__(self, obs_dim, hidden=256, action_dim=ACTION_DIM):
        super().__init__()
        layers, d = [], obs_dim
        for _ in range(3):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU()]
            d = hidden
        self.net = nn.Sequential(*layers, nn.Linear(hidden, action_dim * 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[action_dim:] = -1.

    def forward(self, obs, noise=None):
        """-> sample, log-probability, mean (all after tanh)."""
        mean, log_std = self.net(obs).chunk(2, -1)
        log_std = log_std.clamp(-5, 1)
        eps = torch.randn_like(mean) if noise is None else noise
        sample = (mean + log_std.exp() * eps).tanh()
        log_prob = (-.5 * eps ** 2 - log_std - .5 * math.log(2 * math.pi) - torch.log(1 - sample ** 2 + 1e-6)).sum(-1)
        return sample, log_prob, mean.tanh()


class TwinCritic(nn.Module):
    """Two Q networks on (observation, executed action), evaluated together with batched matrix products.

    The executed action is dominated by the base action, so the critic additionally gets the residual itself in units of
    the residual limit; otherwise differences between residuals are hard to see in its input.
    """

    def __init__(self, obs_dim, residual_limit, n=2, hidden=256, action_dim=ACTION_DIM):
        super().__init__()
        self.n, self.residual_limit = n, residual_limit
        dims = [obs_dim + 2 * action_dim, hidden, hidden, hidden, 1]
        uniform = lambda *shape, k: nn.Parameter(torch.empty(*shape).uniform_(-k, k))
        self.weight = nn.ParameterList([uniform(n, i, o, k=i ** -.5) for i, o in zip(dims[:-1], dims[1:])])
        self.bias = nn.ParameterList([uniform(n, 1, o, k=i ** -.5) for i, o in zip(dims[:-1], dims[1:])])
        self.norm_scale = nn.ParameterList([nn.Parameter(torch.ones(n, 1, hidden)) for _ in range(3)])
        self.norm_bias = nn.ParameterList([nn.Parameter(torch.zeros(n, 1, hidden)) for _ in range(3)])

    def forward(self, obs, base_action, action):                      # -> (n, B)
        x = torch.cat([obs, action, (action - base_action) / self.residual_limit], -1).expand(self.n, -1, -1)
        for i in range(4):
            x = torch.baddbmm(self.bias[i], x, self.weight[i])
            if i < 3:
                x = F.gelu(F.layer_norm(x, x.shape[-1:]) * self.norm_scale[i] + self.norm_bias[i])
        return x[..., 0]
