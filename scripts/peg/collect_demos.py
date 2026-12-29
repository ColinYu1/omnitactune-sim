"""Collect successful demonstrations from HydroShear's released teacher: two camera views, proprioception, actions."""
import argparse
import json
import os

import _path  # noqa: F401
from omnitactune.env import CAMERAS, InsertionEnv, Teacher
import h5py
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument('--out', default='data/peg/demos.h5')
p.add_argument('--n', type=int, default=50, help='successful demonstrations to keep')
p.add_argument('--envs', type=int, default=32)
p.add_argument('--seed', type=int, default=10000)
p.add_argument('--noise', type=float, default=.6, help='random disturbance of the executed action; the clean teacher action is the label')
p.add_argument('--noise_steps', type=int, default=5, help='a disturbance is held for this many steps')
a = p.parse_args()
out = os.path.abspath(a.out)
os.makedirs(os.path.dirname(out), exist_ok=True)

env = InsertionEnv(a.envs, tactile=False)
teacher = Teacher(env)
demos, tried, seed = [], 0, a.seed
while len(demos) < a.n:
    env.reset(seed)
    teacher.reset()
    steps = []
    while not bool(env.done.all()):
        obs = {k: v.permute(0, 2, 3, 1).cpu().numpy() for k, v in env.images().items()}
        obs['proprio'] = env.proprio().cpu().numpy()
        if env.t % a.noise_steps == 0:
            noise = torch.randn(a.envs, 6, device=env.device) * a.noise
        obs['action'] = env.step_teacher(teacher, noise).cpu().numpy()
        steps.append(obs)
    tried += a.envs
    for i in torch.nonzero(env.success)[:, 0].tolist()[:a.n - len(demos)]:
        demos.append({k: np.stack([s[k][i] for s in steps[:int(env.length[i])]]) for k in steps[0]})
    print(f'seed {seed}: {int(env.success.sum())}/{a.envs} successful, {len(demos)} kept', flush=True)
    seed += 1

with h5py.File(out, 'w') as f:
    f.attrs['meta'] = json.dumps(dict(n=a.n, envs=a.envs, seed=a.seed, noise=a.noise, noise_steps=a.noise_steps, tried=tried))
    for i, d in enumerate(demos):
        g = f.create_group(f'demo_{i:03d}')
        for k, v in d.items():
            image = k in CAMERAS
            g.create_dataset(k, data=v, **(dict(compression='lzf', chunks=(1, *v.shape[1:])) if image else {}))
print('saved', out)
