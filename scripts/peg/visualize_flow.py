"""Run a policy once and draw the reference flow, the current flow and the progress that is rewarded."""
import argparse
import os

import _path  # noqa: F401
from omnitactune.env import InsertionEnv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

from omnitactune.peg.agent import ResidualAgent
from omnitactune.peg.base_policy import load_base
from omnitactune.peg.config import Config
from omnitactune.peg.flow import rings_to_axis
from omnitactune.geometry import transform_points
from omnitactune.peg.rollout import Runner

p = argparse.ArgumentParser()
p.add_argument('--policy', required=True)
p.add_argument('--base', default='checkpoints/peg/base.pt')
p.add_argument('--out', default='flow.png')
p.add_argument('--seed', type=int, default=90101)
p.add_argument('--sim_seed', type=int, default=1000)
p.add_argument('--envs', type=int, default=8, help='the first successful episode is drawn')
a = p.parse_args()
policy, base, out = map(os.path.abspath, (a.policy, a.base, a.out))
BLUE, ORANGE, YELLOW, GREEN, INK = '#2a78d6', '#eb6834', '#f5d90a', '#008300', '#0b0b0b'

env = InsertionEnv(a.envs, seed=a.sim_seed)
s = torch.load(policy, map_location=env.device)
cfg = Config.from_dict(s['config'])
agent = ResidualAgent(cfg, load_base(base), env.device)
agent.load_policy(s)
frames = []


def record(runner, progress):
    f = runner.flow
    k = transform_points(env.peg_quat, env.peg_pos, f.keypoints)
    x = dict(image=env.images()['front'].permute(0, 2, 3, 1), now=f.now_uvd, goal=f.traj_uvd[f.rows, f.subgoal], subgoal=f.subgoal,
             progress=progress, path=f.reward.path_term(k), align=f.reward.align_term(k))
    frames.append({q: v.cpu().numpy().copy() for q, v in x.items()})


runner = Runner(env, agent)
runner.run(torch.full((a.envs,), cfg.residual_limit, device=env.device), seed=a.seed, on_step=record)
print('success', env.success.tolist(), 'steps', env.length.tolist(), f'peg length {env.peg_length * 1e3:.1f} mm, hole depth {env.hole_depth * 1e3:.1f} mm')
i = int(env.success.float().argmax())
n = int(env.length[i])
size = frames[0]['image'].shape[1]
px = lambda uvd: (uvd[..., :2] + 1) / 2 * size - .5
axis = lambda uvd: px(rings_to_axis(torch.as_tensor(uvd)).cpu().numpy())
reference = axis(runner.flow.traj_uvd[i].cpu().numpy())               # (L, 4, 2)
tip = np.stack([axis(f['now'][i])[0] for f in frames[:n + 1]])

shown = [0, int(n * .3), int(n * .6), n]
fig = plt.figure(figsize=(13, 10.6), facecolor='white')
grid = fig.add_gridspec(3, 4, height_ratios=[1, 1, .8], hspace=.16, wspace=.04, left=.05, right=.99, top=.93, bottom=.06)


def view(ax, t, points, margin, smallest):
    lo, hi = points.min(0), points.max(0)
    c, h = (lo + hi) / 2, max((hi - lo).max() / 2 + margin, smallest)
    ax.imshow(frames[t]['image'][i], interpolation='lanczos')
    ax.set(xlim=(c[0] - h, c[0] + h), ylim=(c[1] + h, c[1] - h), xticks=[], yticks=[])


for col, t in enumerate(shown):
    f = frames[t]
    ax = fig.add_subplot(grid[0, col])
    view(ax, t, np.concatenate([reference.reshape(-1, 2), tip]), 12, 40)
    for r in range(4):
        ax.plot(*reference[:, r].T, color=YELLOW, lw=1.6)
    for j in range(0, len(reference), 3):
        ax.plot(*reference[j].T, color='white', lw=1, alpha=.5)
    ax.plot(*tip[:t + 1].T, color=BLUE, lw=2)
    ax.plot(*axis(f['now'][i]).T, 'o-', color=BLUE, ms=4.5, lw=1.4, mec='white', mew=.6)
    ax.set_title(f'{t / 20:.2f} s' + (' (inserted)' if t == n else ''), loc='left', fontsize=11, color=INK)
    ax = fig.add_subplot(grid[1, col])
    now, goal = px(f['now'][i]), px(f['goal'][i])
    view(ax, t, np.concatenate([now, goal]), 5, 20)
    ax.quiver(*now.T, *(goal - now).T, angles='xy', scale_units='xy', scale=1, color=ORANGE, width=.006, headwidth=4, headlength=5)
    ax.scatter(*goal.T, s=24, facecolors='none', edgecolors=ORANGE, linewidths=1.3)
    ax.scatter(*now.T, s=20, color=BLUE, edgecolors='white', linewidths=.6)
    ax.set_title(f"zoom: sub-goal {f['subgoal'][i] + 1}/30", loc='left', fontsize=10, color=INK)
fig.legend([Line2D([], [], color=YELLOW, lw=2.5), Line2D([], [], color=BLUE, lw=2, marker='o', ms=5), Line2D([], [], color=ORANGE, lw=2, marker='>', ms=5)],
           ['reference flow (peg axis, 30 poses)', 'peg now and path of its tip', 'flow observation: keypoints to sub-goal'], loc='upper left', bbox_to_anchor=(.045, .985), ncol=3, frameon=False)

ax = fig.add_subplot(grid[2, :])
time = np.arange(n + 1) / 20
curve = lambda k: np.array([f[k][i] for f in frames[:n + 1]])
total = curve('progress')
total[-1] = 1                                                         # the step that completes the insertion
ax.plot(time, 1 - curve('path'), color=ORANGE, lw=1.6, ls='--', label='1 - path term')
ax.plot(time, 1 - curve('align'), color=GREEN, lw=1.6, ls=':', label='1 - align term')
ax.plot(time, total, color=BLUE, lw=2.4, label='progress p')
ax.set(xlim=(0, time[-1]), ylim=(0, 1.03), xlabel='time [s]')
ax.set_title('progress p = mean of the two terms; every step is rewarded with 0.2 (p - 1)', loc='left', fontsize=11, color=INK)
ax.grid(axis='y', color='#e6e5e0', lw=.8)
ax.spines[['top', 'right', 'left']].set_visible(False)
ax.legend(loc='upper left', frameon=False)
fig.savefig(out, dpi=110)
print('saved', out)
