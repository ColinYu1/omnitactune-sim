"""Train the base diffusion policy on the demonstrations. Does not need the simulator."""
import argparse
import copy
import math
import os
import time

import _path  # noqa: F401
import h5py
import torch
import torch.nn.functional as F

from omnitactune.peg.base_policy import CAMERAS, HORIZON, IMAGE_SIZE, DiffusionPolicy
from omnitactune.geometry import rot6d_to_matrix

p = argparse.ArgumentParser()
p.add_argument('--data', default='data/peg/demos.h5')
p.add_argument('--out', default='checkpoints/peg/base.pt')
p.add_argument('--iters', type=int, default=10000)
p.add_argument('--schedule_iters', type=int, default=30000, help='length of the cosine learning-rate schedule; training stops at --iters')
p.add_argument('--batch', type=int, default=32)
p.add_argument('--lr', type=float, default=1e-4)
p.add_argument('--seed', type=int, default=0)
a = p.parse_args()
torch.manual_seed(a.seed)
dev = 'cuda'

data, steps, offset = {k: [] for k in (*CAMERAS, 'proprio', 'action')}, [], 0
with h5py.File(a.data, 'r') as f:
    for name in sorted(f):
        g, n = f[name], len(f[name]['action'])
        for k in CAMERAS:
            x = torch.from_numpy(g[k][:]).permute(0, 3, 1, 2).float()
            data[k].append(F.interpolate(x, size=IMAGE_SIZE, mode='area').round().byte())
        for k in ('proprio', 'action'):
            data[k].append(torch.from_numpy(g[k][:]))
        steps += [(offset + t, offset + n - 1) for t in range(n)]     # (step, last step of its episode)
        offset += n
data = {k: torch.cat(v).to(dev) for k, v in data.items()}
steps = torch.tensor(steps, device=dev)


def targets(index):
    """The next HORIZON hand targets of the teacher, relative to the hand pose now (the last one is repeated at the end)."""
    now, last = steps[index].T
    future = torch.minimum(now[:, None] + torch.arange(HORIZON, device=dev), last[:, None])
    return model.relative_targets(data['proprio'][future], data['action'][future], data['proprio'][now])


model = DiffusionPolicy().to(dev)
prop = data['proprio']
model.proprio_mean.copy_(prop.mean(0))
model.proprio_std.copy_(prop.std(0).clamp(min=1e-3))
m = prop.mean(0)[3:9]                                                 # mean hand rotation, re-orthogonalised
x = F.normalize(m[:3], dim=0)
y = F.normalize(m[3:] - (m[3:] * x).sum() * x, dim=0)
model.ref_rot.copy_(rot6d_to_matrix(torch.cat([x, y])))
model.target_range.copy_(targets(torch.arange(len(steps), device=dev)).abs().amax((0, 1)) * 1.05)

model.train()
ema = copy.deepcopy(model)
opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4, betas=(.95, .999))
bf16, t0, total = torch.cuda.is_bf16_supported(), time.time(), 0.
for it in range(a.iters):
    i = torch.randint(0, len(steps), (a.batch,), device=dev)
    now = steps[i, 0]
    for group in opt.param_groups:
        group['lr'] = a.lr * min(1, it / 500) * .5 * (1 + math.cos(math.pi * it / a.schedule_iters))
    with torch.autocast('cuda', torch.bfloat16, enabled=bf16):
        loss = model.loss({k: data[k][now] for k in CAMERAS}, prop[now], targets(i) / model.target_range)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    opt.step()
    decay = min(.9995, (1 + it) / (10 + it))
    with torch.no_grad():
        for e, q in zip(ema.parameters(), model.parameters()):
            e.lerp_(q, 1 - decay)
    total += loss.item()
    if (it + 1) % 500 == 0:
        print(f'step {it + 1}  loss {total / 500:.4f}  {(it + 1) / (time.time() - t0):.1f} it/s', flush=True)
        total = 0.
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
torch.save(dict(model=ema.state_dict()), a.out)
print('saved', a.out)
