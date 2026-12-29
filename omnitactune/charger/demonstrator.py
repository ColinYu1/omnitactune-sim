"""Scripted demonstrator with contact. It aims at the slots with an error, touches down, and notices from the stalled descent that it
missed. It then slides over the strip in light contact, in a widening search, until the prongs drop in, and pushes them home. It
never lifts. Most demonstrations aim well and need little or no search; a fraction HARD starts far off and searches for long.
It reads the simulator state and is only used to collect data."""
import math

import torch

from .geometry import PRONG_LENGTH

HARD = .2
AIM, AIM_HARD = (.0008, .00025), (.0035, .0025)                              # std of the aim error, front-back and left-right [m]
YAW, YAW_HARD = .012, .035                                                   # [rad]
TRAVEL, DESCEND, SEARCH, PUSH = range(4)


class Demonstrator:
    def __init__(self, env):
        self.env = env

    def reset(self, seed):
        n, d = self.env.n, self.env.device
        g = torch.Generator(d)
        g.manual_seed(seed)
        self.hard = torch.rand(n, device=d, generator=g) < HARD
        self.aim = torch.randn(n, 2, device=d, generator=g) * torch.where(self.hard[:, None], torch.tensor(AIM_HARD, device=d), torch.tensor(AIM, device=d))
        self.yaw_error = torch.randn(n, 1, device=d, generator=g)[:, 0] * torch.where(self.hard, YAW_HARD, YAW)
        self.mode, self.steps, self.contact = torch.zeros(3, n, dtype=torch.long, device=d)
        self.heights = torch.ones(n, 6, device=d)
        self.angle = 2 * math.pi * torch.rand(n, device=d, generator=g)
        self.speed = .7 + .3 * torch.rand(n, device=d, generator=g)
        self.centre = torch.zeros(n, 2, device=d)

    def _switch(self, xy, height, yaw):
        m, k = self.mode, self.steps
        self.heights = torch.cat([self.heights[:, 1:], height[:, None]], 1)
        stalled = (self.heights.max(1)[0] - self.heights.min(1)[0]) < .0006
        inside = height < -.0025
        new = m.clone()
        new[(m == TRAVEL) & ((xy - self.aim).norm(dim=-1) < .001) & (height < .0105) & ((yaw - self.yaw_error).abs() < .02)] = DESCEND
        missed = (m == DESCEND) & stalled & (k > 6) & ~inside
        new[missed] = SEARCH
        self.centre[missed] = xy[missed]
        new[((m == DESCEND) | (m == SEARCH)) & inside] = PUSH
        new[(m == PUSH) & ~inside & (k > 3)] = SEARCH
        self.steps = torch.where(new != m, torch.zeros_like(k), k + 1)
        self.mode = new
        self.contact += (new == SEARCH).long()

    def act(self):
        """-> action (n, 4) in [-1, 1]"""
        tip = self.env.tip_error()
        xy, height, yaw = tip[:, :2], tip[:, 2] - PRONG_LENGTH, self.env.charger_yaw()
        self._switch(xy, height, yaw)
        dz = lambda v: torch.full_like(height, v)[:, None]
        to_aim = self.aim - xy

        travel = torch.cat([to_aim, torch.where(to_aim.norm(dim=-1) < .012, .008 - height, .022 - height)[:, None]], 1)
        travel = travel * (.010 / travel.norm(dim=-1, keepdim=True).clamp(min=.010)) * self.speed[:, None]
        # outward spiral, repeated every 3 s; its centre drifts to the slots, so the search always ends
        c = self.contact.float()
        self.centre = self.centre * torch.where((self.mode == SEARCH) & (c > 25), .985, 1.)[:, None]
        turn = (c % 60) / 60
        radius, angle = .0003 + .0030 * turn, self.angle + 2 * 6.28 * 2.5 * turn ** .7
        spiral = self.centre + torch.stack([1.2 * radius * angle.cos(), radius * angle.sin()], -1)

        move = torch.zeros(len(xy), 3, device=xy.device)
        for mode, v in ((TRAVEL, travel), (DESCEND, torch.cat([to_aim, dz(-.0035)], 1)), (SEARCH, torch.cat([(spiral - xy) * 1.6, dz(-.0025)], 1)),
                        (PUSH, torch.cat([torch.zeros_like(xy), dz(-.006)], 1))):
            move = torch.where((self.mode == mode)[:, None], v, move)
        want = torch.where(self.mode >= SEARCH, self.yaw_error * .9 ** (c / 5), self.yaw_error)
        turn_by = (want - yaw).clamp(-.03, .03)
        return torch.cat([move / .01, turn_by[:, None] / .05], 1).clamp(-1, 1)
