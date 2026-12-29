"""Runs a few episodes and draws the successful one with the median time in contact as a GIF."""
import argparse
import os

import _path  # noqa: F401
from omnitactune.env import InsertionEnv
import numpy as np
import torch

from omnitactune import video
from omnitactune.geometry import transform_points
from omnitactune.peg.agent import ResidualAgent
from omnitactune.peg.base_policy import load_base
from omnitactune.peg.config import Config
from omnitactune.peg.rollout import Runner

p = argparse.ArgumentParser()
p.add_argument('--policy', required=True)
p.add_argument('--base', default='checkpoints/peg/base.pt')
p.add_argument('--out', default='peg.gif')
p.add_argument('--seed', type=int, default=90101)
p.add_argument('--sim_seed', type=int, default=1000)
p.add_argument('--envs', type=int, default=8)
a = p.parse_args()
policy, base, out = map(os.path.abspath, (a.policy, a.base, a.out))

env = InsertionEnv(a.envs, seed=a.sim_seed)
s = torch.load(policy, map_location=env.device)
cfg = Config.from_dict(s['config'])
agent = ResidualAgent(cfg, load_base(base), env.device)
agent.load_policy(s)
frames = []
unit = lambda uvd: (uvd[..., :2] + 1) / 2


def record(runner, progress):
    f = runner.flow
    k = transform_points(env.peg_quat, env.peg_pos, f.keypoints)
    x = dict(image=env.images()['front'].permute(0, 2, 3, 1)[..., :3], now=unit(f.now_uvd), goal=unit(f.traj_uvd[f.rows, f.subgoal]), markers=env.markers(),
             path=1 - f.reward.path_term(k), align=1 - f.reward.align_term(k), height=(env.peg_pos - env.hole_pos)[:, 2])
    frames.append({q: v.cpu().numpy().copy() for q, v in x.items()})


runner = Runner(env, agent)
runner.run(torch.full((env.n,), cfg.residual_limit, device=env.device), seed=a.seed, on_step=record)
length, height = env.length.tolist(), np.stack([f['height'] for f in frames])
touch = [int(np.argmax(height[:, i] < env.hole_depth + 1e-3)) for i in range(env.n)]
i = video.choose(env.success.tolist(), length, touch)
print('success', env.success.tolist(), 'steps', length, 'drawn', i, 'contact from step', touch[i])
get = lambda k: np.stack([f[k][i] for f in frames[:length[i] + 1]])
video.write_gif(out, 'Peg insertion', get('image'), get('now'), get('goal'), unit(runner.flow.traj_uvd[i, :, ::3]).cpu().numpy(), get('markers'),
                {'1 - path term': get('path'), '1 - align term': get('align')}, size=.3)
