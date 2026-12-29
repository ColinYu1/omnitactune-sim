"""Train the tactile residual on top of a frozen base policy. Continues from <out>/resume.pt if it exists."""
import argparse
import json
import os
import time

import _path  # noqa: F401
import omnitactune.charger.env  # noqa: F401  (Isaac Gym before torch)
import numpy as np
import torch

from omnitactune.charger.config import ChargerConfig
from omnitactune.charger.rollout import EVAL_SEEDS, evaluate
from omnitactune.charger.setup import add_arguments, make_runner
from omnitactune.replay import EpisodeBuffer

p = argparse.ArgumentParser()
p.add_argument('--config', default='configs/charger/flow_30.yaml')
p.add_argument('--out', required=True)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--steps', type=int, help='overrides the config, for short test runs')
add_arguments(p)
a = p.parse_args()
cfg = ChargerConfig.load(a.config)
cfg.steps = a.steps or cfg.steps
for k in ('out', 'flows', 'flow_policy', 'pi05'):
    setattr(a, k, os.path.abspath(getattr(a, k)))
out = a.out
os.makedirs(out, exist_ok=True)

runner = make_runner(cfg, a, a.seed)
env, agent = runner.env, runner.agent
buf = EpisodeBuffer(cfg.steps + (cfg.warmup_episodes + 2 * env.n) * (env.max_steps + 1) + 20000, agent.replay_fields(), env.device)
state = dict(steps=0, episodes=0, next_eval=cfg.eval_every, recent=[])
t0 = time.time()


def log(**k):
    line = json.dumps(dict(k, wall=round(time.time() - t0)))
    print(line, flush=True)
    with open(f'{out}/log.jsonl', 'a') as f:
        f.write(line + '\n')


def save(obj, name):
    torch.save(obj, f'{out}/{name}.tmp')
    os.replace(f'{out}/{name}.tmp', f'{out}/{name}')


def save_resume():
    save(dict(state=state, agent=agent.state_dict(), buffer=buf.state_dict()), 'resume.pt')


if os.path.exists(f'{out}/resume.pt'):
    s = torch.load(f'{out}/resume.pt', map_location='cpu')
    state = s['state']
    agent.load_state_dict(s['agent'])
    buf.load_state_dict(s['buffer'])
    torch.manual_seed(a.seed + state['steps'])
    log(event='resumed', steps=state['steps'])
else:                                                                        # warm-up: base policy alone, then critic and encoder only
    episodes = []
    while buf.episodes < cfg.warmup_episodes:
        for e in runner.run(None, record=True):
            buf.add(e)
            episodes.append(e)
    log(event='warmup', episodes=buf.episodes, success=round(float(np.mean([e['inserted'] for e in episodes])), 3))
    for _ in range(cfg.warmup_updates):
        agent.update(buf, 0., train_actor=False)
    log(event='eval_base', **evaluate(runner, EVAL_SEEDS, None))
    save_resume()

owed, batches = 0., 0
while state['steps'] < cfg.steps:
    ids = state['episodes'] + 1 + torch.arange(env.n, device=env.device)
    limits = cfg.residual_limit * (ids / cfg.ramp_episodes).clamp(max=1.)
    episodes = runner.run(limits, explore=True, record=True)
    for e in episodes:
        buf.add(e)
    n = sum(e['length'] for e in episodes)
    state['steps'] += n
    state['episodes'] += env.n
    state['recent'] = (state['recent'] + [float(e['inserted']) for e in episodes])[-100:]
    owed += n * cfg.updates_per_step
    while owed >= 1:
        info = agent.update(buf, float(limits[-1]), state['steps'])
        owed -= 1
    batches += 1
    if batches % 5 == 0:
        log(event='train', steps=state['steps'], episodes=state['episodes'], success_last_100=round(float(np.mean(state['recent'])), 3),
            episode_reward=round(float(np.mean([float(e['reward'].sum()) for e in episodes])), 3), **{k: round(float(v), 4) for k, v in info.items()})
    if state['steps'] >= min(state['next_eval'], cfg.steps):
        log(event='eval', steps=state['steps'], **evaluate(runner, EVAL_SEEDS, cfg.residual_limit))
        state['next_eval'] += cfg.eval_every
        save(dict(agent.policy_state(), steps=state['steps'], seed=a.seed), f"policy_{state['steps'] // 1000:03d}k.pt")
        save_resume()
save(dict(agent.policy_state(), steps=state['steps'], seed=a.seed), 'policy.pt')
os.remove(f'{out}/resume.pt')
log(event='done', steps=state['steps'])
