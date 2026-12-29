"""Successful demonstrations of the scripted demonstrator: images, point tracks, proprioception, markers, actions."""
import argparse
import json
import os

import _path  # noqa: F401
from omnitactune.charger.env import ChargerEnv
import h5py
import numpy as np
import torch

from omnitactune.charger.demonstrator import Demonstrator

p = argparse.ArgumentParser()
p.add_argument('--out', default='data/charger/demos.h5')
p.add_argument('--episodes', type=int, default=50)
p.add_argument('--seed', type=int, default=1000)
p.add_argument('--envs', type=int, default=16)
a = p.parse_args()
out = os.path.abspath(a.out)
os.makedirs(os.path.dirname(out), exist_ok=True)

env = ChargerEnv(a.envs, wrist_camera=True, depth=True, max_steps=300)
expert, demos, tried, seed = Demonstrator(env), [], 0, a.seed
while len(demos) < a.episodes:
    env.reset(seed)
    expert.reset(seed)
    steps = []
    while True:
        im = env.env.get_camera_image_tensors_dict()
        env.env.gym.end_access_image_tensors(env.env.sim)
        depth = next(v for k, v in im.items() if 'front' in k and 'depth' in k).view(env.n, *im['front'].shape[1:3])
        uvd, action = env.track(), expert.act()
        row = dict(rgb=im['front'][..., :3], wrist=im['wrist'][..., :3], uvd=uvd, visible=env.visible(uvd, depth), proprio=env.proprio(),
                   markers=env.markers(), action=action, mode=expert.mode, tip_error=env.tip_error())
        steps.append({k: v.cpu().numpy() for k, v in row.items()})
        if env.done.all():
            break
        env.step(action)
    tried += env.n
    for i in torch.nonzero(env.success)[:, 0].tolist()[:a.episodes - len(demos)]:
        demos.append(dict({k: np.stack([s[k][i] for s in steps[:int(env.length[i]) + 1]]) for k in steps[0]}, contact_steps=int(expert.contact[i])))
    print(f'seed {seed}: {int(env.success.sum())}/{env.n} successful, {len(demos)} kept', flush=True)
    seed += 1
print(f"points visible in the worst frame: {min(d['visible'].mean(1).min() for d in demos):.1%}; "
      f"demonstrations without any search: {sum(d['contact_steps'] == 0 for d in demos)} of {len(demos)}")
with h5py.File(out, 'w') as f:
    f.attrs['meta'] = json.dumps(dict(tried=tried, seed=a.seed))
    for i, d in enumerate(demos):
        g = f.create_group(f'demo_{i:03d}')
        g.attrs['contact_steps'] = d.pop('contact_steps')
        for k, v in d.items():
            g.create_dataset(k, data=v, compression='lzf')
print('saved', out)
