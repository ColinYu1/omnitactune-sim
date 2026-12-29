"""Behaviour cloning of the flow policy. Every demonstration is used with its own flow and with generated flows for its first image."""
import argparse
import os

import _path  # noqa: F401
import h5py
import numpy as np
import torch

from omnitactune.charger.demos import reference_track
from omnitactune.charger.flow import SELECT, ObjectFlow, subgoals
from omnitactune.charger.flow_policy import CHUNK, FlowPolicy, proprio6
from omnitactune.charger.remote import Generator

p = argparse.ArgumentParser()
p.add_argument('--data', default='data/charger/demos.h5')
p.add_argument('--generator', default='checkpoints/charger/flow_generator.pt')
p.add_argument('--generated', type=int, default=6, help='generated flows per demonstration')
p.add_argument('--out', default='checkpoints/charger/flow_policy.pt')
p.add_argument('--steps', type=int, default=20000)
p.add_argument('--seed', type=int, default=0)
a = p.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
torch.manual_seed(a.seed)
f = h5py.File(a.data, 'r')
keys = sorted(f)
own = np.stack([reference_track(f[k]) for k in keys])
images = np.stack([f[k]['rgb'][0] for k in keys])
tracks = [own[:, 1:]]
if a.generated:
    generator = Generator(a.generator, steps=25)
    tracks += [generator(images, own[:, 0], 100 * s) for s in range(a.generated)]

flows, proprios, chunks, masks = [], [], [], []
for track in tracks:
    for j, k in enumerate(keys):
        d, n = f[k], len(f[k]['action']) - 1                                 # the last row is the finished state
        uv = torch.tensor(d['uvd'][()][:, :, :2]).float().cuda()[:, SELECT.cuda()]
        action = torch.tensor(d['action'][()][:n]).cuda()
        goals = subgoals(torch.tensor(track[j:j + 1]).float().cuda(), torch.tensor(own[j:j + 1, 0]).cuda())
        observer = ObjectFlow()
        flows.append(torch.cat([observer.reset(uv[:1], goals)] + [observer.update(uv[i:i + 1]) for i in range(1, n)]))
        proprios.append(proprio6(torch.tensor(d['proprio'][()][:n]).float().cuda()))
        index = torch.arange(n, device='cuda')[:, None] + torch.arange(CHUNK, device='cuda')
        chunks.append(action[index.clamp(max=n - 1)])
        masks.append((index < n).float())
flows, proprios, chunks, masks = map(torch.cat, (flows, proprios, chunks, masks))

policy = FlowPolicy().cuda()
for name, x in (('flow', flows), ('proprio', proprios)):
    getattr(policy, f'{name}_mean').copy_(x.mean(0))
    getattr(policy, f'{name}_std').copy_(x.std(0).clamp(min=1e-3))
opt = torch.optim.AdamW(policy.parameters(), 1e-3, weight_decay=1e-4)
for step in range(a.steps):
    i = torch.randint(len(flows), (512,), device='cuda')
    flow = flows[i] + torch.randn_like(flows[i]) * policy.flow_std * .01
    proprio = proprios[i] + torch.randn_like(proprios[i]) * policy.proprio_std * .01
    loss = ((policy(flow, proprio) - chunks[i]).abs().mean(-1) * masks[i]).sum() / masks[i].sum()
    opt.zero_grad()
    loss.backward()
    opt.step()
    for g in opt.param_groups:
        g['lr'] = 1e-3 * (.5 + .5 * np.cos(np.pi * step / a.steps))
    if step <= 1000:                                                         # exponential moving average of the weights
        average = {k: v.clone() for k, v in policy.state_dict().items()}
    else:
        for k, v in policy.state_dict().items():
            average[k].lerp_(v, .002)
    if step % 2000 == 0:
        print(step, round(loss.item(), 4), flush=True)
torch.save(average, a.out)
print('saved', a.out)
