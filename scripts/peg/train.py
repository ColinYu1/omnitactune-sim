"""Train the tactile residual on top of the frozen base policy. Continues from <out>/resume.pt if it exists."""
import argparse
import json
import os
import time

import _path  # noqa: F401
from omnitactune.env import InsertionEnv
import numpy as np
import torch

from omnitactune.peg.agent import ResidualAgent
from omnitactune.peg.base_policy import load_base
from omnitactune.peg.config import Config
from omnitactune.replay import EpisodeBuffer
from omnitactune.peg.rollout import Runner, evaluate, summary

p = argparse.ArgumentParser()
p.add_argument('--config', default='configs/peg/mlp_30.yaml')
p.add_argument('--base', default='checkpoints/peg/base.pt')
p.add_argument('--out', required=True)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--steps', type=int, help='overrides the config, for short test runs')
a = p.parse_args()
cfg = Config.load(a.config)
cfg.steps = a.steps or cfg.steps
out, base_path = os.path.abspath(a.out), os.path.abspath(a.base)
os.makedirs(out, exist_ok=True)
EVAL_SEED = 30000                                                     # start poses of the evaluations during training

env = InsertionEnv(cfg.envs, seed=a.seed)                             # changes the working directory
torch.manual_seed(a.seed)
agent = ResidualAgent(cfg, load_base(base_path), env.device)
runner = Runner(env, agent)
capacity = cfg.steps + (cfg.warmup_episodes + 2 * cfg.envs) * (env.max_steps + 1) + 20000
buf = EpisodeBuffer(capacity, agent.replay_fields(), env.device)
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
else:                                                                 # warm-up: base policy alone, then critic and encoder only
    while buf.episodes < cfg.warmup_episodes:
        for e in runner.run(None, record=True)[:cfg.warmup_episodes - buf.episodes]:
            buf.add(e)
    log(event='warmup', episodes=buf.episodes, successes=int(buf.success.sum()))
    for _ in range(cfg.warmup_updates):
        agent.update(buf, 0., train_actor=False)
    log(event='eval_base', **summary(evaluate(runner, cfg.eval_rounds, EVAL_SEED, None)))
    save_resume()

owed, batches = 0., 0
while state['steps'] < cfg.steps:
    ids = state['episodes'] + 1 + torch.arange(cfg.envs, device=env.device)
    limits = cfg.residual_limit * (ids / cfg.ramp_episodes).clamp(max=1.)
    episodes = runner.run(limits, explore=True, step=state['steps'], record=True)
    for e in episodes:
        buf.add(e)
    n = sum(e['length'] for e in episodes)
    state['steps'] += n
    state['episodes'] += cfg.envs
    state['recent'] = (state['recent'] + [float(e['success']) for e in episodes])[-100:]
    owed += n * cfg.updates_per_step
    while owed >= 1:
        info = agent.update(buf, float(limits[-1]), state['steps'])
        owed -= 1
    batches += 1
    if batches % 5 == 0:
        log(event='train', steps=state['steps'], episodes=state['episodes'], success_last_100=round(float(np.mean(state['recent'])), 3),
            episode_reward=round(float(np.mean([float(e['reward'].sum()) for e in episodes])), 3), **{k: round(float(v), 4) for k, v in info.items()})
    if state['steps'] >= min(state['next_eval'], cfg.steps):
        log(event='eval', steps=state['steps'], **summary(evaluate(runner, cfg.eval_rounds, EVAL_SEED, cfg.residual_limit)))
        state['next_eval'] += cfg.eval_every
        save(dict(agent.policy_state(), steps=state['steps'], seed=a.seed), f"policy_{state['steps'] // 1000:03d}k.pt")
        save_resume()
save(dict(agent.policy_state(), steps=state['steps'], seed=a.seed), 'policy.pt')
os.remove(f'{out}/resume.pt')
log(event='done', steps=state['steps'])
