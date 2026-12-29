"""Runs ten episodes of a residual on the flow policy and draws one successful episode as a GIF: the median time in contact, or the longest."""
import argparse
import os

import _path  # noqa: F401
from omnitactune.charger.env import ChargerEnv
import numpy as np
import torch

from omnitactune import video
from omnitactune.charger.agent import ResidualAgent
from omnitactune.charger.config import ChargerConfig
from omnitactune.charger.flow_policy import load_flow_policy
from omnitactune.charger.geometry import PRONG_LENGTH
from omnitactune.charger.rollout import FlowCache, Runner

p = argparse.ArgumentParser()
p.add_argument('--policy', required=True)
p.add_argument('--flow_policy', default='checkpoints/charger/flow_policy.pt')
p.add_argument('--flows', default='data/charger/flows.npz')
p.add_argument('--out', default='charger.gif')
p.add_argument('--seed', type=int, default=90000)
p.add_argument('--longest', action='store_true', help='the success with the longest contact instead of the median one')
p.add_argument('--stride', type=int, default=1, help='draw every n-th step; 2 is real time')
a = p.parse_args()
policy, flow_policy, flows, out = map(os.path.abspath, (a.policy, a.flow_policy, a.flows, a.out))

env = ChargerEnv(FlowCache.ENVS, seed=FlowCache.SIM_SEED, image_size=512)
s = torch.load(policy, map_location=env.device)
cfg = ChargerConfig.from_dict(s['config'])
assert cfg.base == 'flow', 'only for residuals on the flow policy'
agent = ResidualAgent(cfg, load_flow_policy(flow_policy), env.device)
agent.load_policy(s)
frames = []


def record(runner, keypoints, observer, reward):
    i = torch.arange(env.n, device=env.device)
    x = dict(image=env.images()['front'].permute(0, 2, 3, 1)[..., :3], now=keypoints, goal=observer.goals[i, observer.level], markers=env.markers(),
             progress=reward.progress(keypoints), align=reward.align(keypoints), height=env.tip_error()[:, 2])
    frames.append({k: v.cpu().numpy().copy() for k, v in x.items()})


runner = Runner(env, agent, FlowCache(flows))
runner.run(torch.full((env.n,), cfg.residual_limit, device=env.device), a.seed, on_step=record)
length, height = env.length.tolist(), np.stack([f['height'] for f in frames])
touch = [int(np.argmax(height[:, i] < PRONG_LENGTH + 5e-4)) for i in range(env.n)]
i = video.choose(env.success.tolist(), length, touch, a.longest)
print('success', env.success.tolist(), 'steps', length, 'drawn', i, 'contact from step', touch[i])
get = lambda k: np.stack([f[k][i] for f in frames[:length[i] + 1]])
video.write_gif(out, 'Charger insertion', get('image'), get('now'), get('goal'), runner.observer.goals[i, :, ::3].cpu().numpy(), get('markers'),
                {'progress along the flow': get('progress'), 'alignment': get('align')}, size=.2, stride=a.stride)
