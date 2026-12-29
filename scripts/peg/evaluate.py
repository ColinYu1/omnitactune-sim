"""Success rate of a policy, of the base policy alone (--base_only) or of HydroShear's teacher (--teacher)."""
import argparse
import json
import os

import _path  # noqa: F401
from omnitactune.env import InsertionEnv, Teacher
import torch

from omnitactune.peg.agent import ResidualAgent
from omnitactune.peg.base_policy import load_base
from omnitactune.peg.config import Config
from omnitactune.peg.rollout import Runner, evaluate, summary

p = argparse.ArgumentParser()
p.add_argument('--policy', help='policy.pt written by train.py')
p.add_argument('--base', default='checkpoints/peg/base.pt')
p.add_argument('--base_only', action='store_true')
p.add_argument('--teacher', action='store_true')
p.add_argument('--envs', type=int, default=50)
p.add_argument('--rounds', type=int, default=10)
p.add_argument('--seed', type=int, default=90000, help='start poses')
p.add_argument('--sim_seed', type=int, default=1000, help='per-robot physics randomisation; keep it different from the training seeds')
p.add_argument('--out', help='append the result to this jsonl file')
a = p.parse_args()
assert sum([bool(a.policy), a.base_only, a.teacher]) == 1, 'choose one of --policy, --base_only, --teacher'
paths = {k: v and os.path.abspath(v) for k, v in dict(policy=a.policy, base=a.base, out=a.out).items()}

env = InsertionEnv(a.envs, seed=a.sim_seed)
if a.teacher:
    teacher, parts = Teacher(env), []
    for r in range(a.rounds):
        env.reset(a.seed + r)
        teacher.reset()
        while not bool(env.done.all()):
            env.step_teacher(teacher, 0.)
        parts.append((env.success.clone(), env.length.clone(), env.max_force.clone()))
    result = dict(zip(('success', 'length', 'max_force'), map(torch.cat, zip(*parts))))
else:
    s = torch.load(paths['policy'], map_location=env.device) if a.policy else None
    cfg = Config.from_dict(s['config']) if s else Config()
    agent = ResidualAgent(cfg, load_base(paths['base']), env.device)
    if s:
        agent.load_policy(s)
    result = evaluate(Runner(env, agent), a.rounds, a.seed, cfg.residual_limit if s else None)
line = json.dumps(dict(policy='teacher' if a.teacher else a.policy or 'base', **summary(result), seed=a.seed, sim_seed=a.sim_seed))
print(line)
if a.out:
    with open(paths['out'], 'a') as f:
        f.write(line + '\n')
