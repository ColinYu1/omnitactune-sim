"""Generated flows for all start poses used in training, evaluation and the final test. Continues where it stopped."""
import argparse
import os

import _path  # noqa: F401
from omnitactune.charger.env import ChargerEnv
import numpy as np
import torch

from omnitactune.charger.flow import subgoals
from omnitactune.charger.remote import Generator
from omnitactune.charger.rollout import EVAL_SEEDS, TEST_SEEDS, TRAIN_SEEDS, FlowCache

p = argparse.ArgumentParser()
p.add_argument('--generator', default='checkpoints/charger/flow_generator.pt')
p.add_argument('--out', default='data/charger/flows.npz')
a = p.parse_args()
out, generator = os.path.abspath(a.out), Generator(a.generator)
os.makedirs(os.path.dirname(out), exist_ok=True)
env, done = ChargerEnv(FlowCache.ENVS, tactile=True, seed=FlowCache.SIM_SEED), {}
if os.path.exists(out):
    with np.load(out) as z:
        done = {int(s): (g, c) for s, g, c in zip(z['seeds'], z['goals'], z['centres'])}


def save():
    np.savez(f'{out}.tmp.npz', seeds=np.array(list(done)), goals=np.stack([g for g, _ in done.values()]), centres=np.stack([c for _, c in done.values()]))
    os.replace(f'{out}.tmp.npz', out)


for seed in [s for r in (TRAIN_SEEDS, EVAL_SEEDS, TEST_SEEDS) for s in r if s not in done]:
    env.reset(seed)
    k0 = env.track()[..., :2]
    track = generator(env.images()['front'].permute(0, 2, 3, 1)[..., :3].cpu().numpy(), k0.cpu().numpy(), seed)
    done[seed] = subgoals(torch.tensor(track, device=env.device), k0).cpu().numpy(), k0.mean(1).cpu().numpy()
    if len(done) % 10 == 0:
        print(len(done), 'start poses', flush=True)
        save()
save()
print('saved', out)
