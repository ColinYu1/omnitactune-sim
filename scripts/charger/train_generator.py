"""LoRA finetuning of Im2Flow2Act's flow generator on the demonstrations. Run it with the Python of the Im2Flow2Act environment."""
import argparse
import json
import os
import time

import _path  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from omnitactune.charger.demos import first_images_and_tracks
from omnitactune.charger.generator import FlowGenerator

p = argparse.ArgumentParser()
p.add_argument('--data', default='data/charger/demos.h5')
p.add_argument('--val', default='data/charger/val.h5')
p.add_argument('--out', default='checkpoints/charger/flow_generator.pt', help='keeps the best checkpoint on --val')
p.add_argument('--steps', type=int, default=6000)
p.add_argument('--batch', type=int, default=8)
p.add_argument('--lr', type=float, default=1e-4)
a = p.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
torch.manual_seed(0)
train, val, g = first_images_and_tracks(a.data), first_images_and_tracks(a.val), FlowGenerator()


def report(name):
    """Mean pixel error (image size 256) of the generated tracks, over all frames and at the last one."""
    truth = np.stack([track for _, track in val])
    out = np.concatenate([g.sample([im for im, _ in val[i:i + 8]], truth[i:i + 8, 0], seed=i) for i in range(0, len(val), 8)])
    e = np.linalg.norm(out - truth[:, 1:], axis=-1) * 256
    r = dict(name=name, error_px=round(float(e.mean()), 2), last_frame_px=round(float(e[:, -1].mean()), 2))
    print(json.dumps(r), flush=True)
    return r['error_px']


report('released weights')
images, points = map(torch.cat, zip(*[g.condition([im], track[None, 0]) for im, track in train]))
mean, std = g.encode(np.stack([track[1:] for _, track in train]))
params = [q for q in g.model.parameters() if q.requires_grad]
opt, scaler = torch.optim.AdamW(params, a.lr, weight_decay=1e-2), torch.cuda.amp.GradScaler()
best, losses, t0 = float('inf'), [], time.time()
for step in range(1, a.steps + 1):
    g.model.train()
    for q in opt.param_groups:
        q['lr'] = a.lr * min(1, step / 200) * (.5 + .5 * np.cos(np.pi * step / a.steps))
    i = torch.randint(len(images), (a.batch,))
    z = mean[i] + std[i] * torch.randn_like(std[i])
    noise, t = torch.randn_like(z), torch.randint(0, 1000, (a.batch,), device=z.device)
    text = torch.where(torch.rand(a.batch, 1, 1, device=z.device) < .1, g.text[1:], g.text[:1])      # 10% without text, for the guidance
    with torch.autocast('cuda'):
        loss = F.mse_loss(g.model(g.scheduler.add_noise(z, noise, t), t, text, images[i], points[i]).float(), noise)
    opt.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.)
    scaler.step(opt)
    scaler.update()
    losses.append(loss.item())
    if step % 100 == 0:
        print(step, 'loss', round(float(np.mean(losses[-100:])), 4), f'{time.time() - t0:.0f} s', flush=True)
    if step % 1000 == 0 or step == a.steps:
        error = report(f'step {step}')
        if error < best:
            best = error
            torch.save(g.trained_state(), a.out)
print('best error', best, 'px, saved', a.out)
