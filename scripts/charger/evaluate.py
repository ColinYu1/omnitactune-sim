"""Success rate on 200 start poses that were never used in training, without exploration noise."""
import argparse
import json
import os

import _path  # noqa: F401
import omnitactune.charger.env  # noqa: F401  (Isaac Gym before torch)
import torch

from omnitactune.charger.config import ChargerConfig
from omnitactune.charger.rollout import TEST_SEEDS, evaluate
from omnitactune.charger.setup import add_arguments, make_runner

p = argparse.ArgumentParser()
p.add_argument('--policy', help='policy.pt written by train.py')
p.add_argument('--base_only', choices=['flow', 'pi05'], help='test this base policy without a residual')
p.add_argument('--rounds', type=int, default=len(TEST_SEEDS), help='rounds of 10 episodes')
p.add_argument('--out', help='append the result to this jsonl file')
add_arguments(p)
a = p.parse_args()
assert bool(a.policy) != bool(a.base_only), 'choose one of --policy and --base_only'
for k in ('policy', 'out', 'flows', 'flow_policy', 'pi05'):
    setattr(a, k, getattr(a, k) and os.path.abspath(getattr(a, k)))

s = torch.load(a.policy, map_location='cpu') if a.policy else None
cfg = ChargerConfig.from_dict(s['config']) if s else ChargerConfig(base=a.base_only)
runner = make_runner(cfg, a, 0)
if s:
    runner.agent.load_policy(s)
result = evaluate(runner, TEST_SEEDS[:a.rounds], cfg.residual_limit if s else None)
line = json.dumps(dict(policy=a.policy or 'base', base=cfg.base, **result))
print(line)
if a.out:
    with open(a.out, 'a') as f:
        f.write(line + '\n')
