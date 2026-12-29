"""One batch of episodes: base chunk + tactile residual, flow observation and reward."""
import numpy as np
import torch

from .flow import SELECT, FlowReward, ObjectFlow
from .flow_policy import ACTION_DIM, proprio6

TRAIN_SEEDS, EVAL_SEEDS, TEST_SEEDS = range(1000000, 1000240), range(30000, 30010), range(90000, 90020)      # seeds of the start poses, 10 episodes each


class FlowCache:
    """Flows generated in advance by scripts/charger/cache_flows.py. The generator runs in another Python environment and is slow, so
    training uses a fixed pool of start poses. The poses, and with them the flows, belong to 10 robots created with seed 0."""
    ENVS, SIM_SEED = 10, 0

    def __init__(self, path):
        with np.load(path) as z:
            self.index = {int(s): i for i, s in enumerate(z['seeds'])}
            self.goals, self.centres = z['goals'], z['centres']
        self.drift = 0.

    def __call__(self, seed, k0):
        i = self.index[seed]
        # a reset depends slightly on the episodes before it; the generated flow must still start at the charger
        drift = float((k0.mean(1) - torch.tensor(self.centres[i], device=k0.device)).norm(dim=-1).max()) * 256
        assert drift < 4, f'the charger starts {drift:.1f} px away from where the flow of seed {seed} was generated'
        self.drift = max(self.drift, drift)
        return torch.tensor(self.goals[i], device=k0.device)


class Runner:
    def __init__(self, env, agent, flows, pi05=None):
        assert env.n == flows.ENVS, f'the cached flows are for {flows.ENVS} robots'
        self.env, self.agent, self.flows, self.pi05, self.calls = env, agent, flows, pi05, 0
        self.order = torch.randperm(len(TRAIN_SEEDS)).tolist()
        self.select = SELECT.to(env.device)

    def _keypoints(self):
        """Tracked keypoints with the error of a point tracker: an offset per episode and noise per point."""
        k = self.env.track()[..., :2][:, self.select]
        return k + self.offset + torch.randn_like(k) * self.agent.cfg.tracking_error * .7 / 256

    def _base_chunk(self, flow, proprio):
        if self.pi05:
            chunk = torch.tensor(self.pi05(self.env.images(), self.env.proprio()), device=self.env.device)
        else:
            chunk = self.agent.flow_policy(flow, proprio)
        return chunk[:, :self.agent.cfg.chunk].clamp(-1, 1)

    @torch.no_grad()
    def run(self, limit=None, seed=None, explore=False, record=False, on_step=None):
        """limit: residual limit per robot, None = base policy alone. seed: start poses, None = next one of the training pool."""
        env, agent, cfg = self.env, self.agent, self.agent.cfg
        if seed is None:
            self.calls += 1
            seed = TRAIN_SEEDS[self.order[self.calls % len(self.order)]]
        env.reset(seed)
        n, device = env.n, env.device
        k0 = env.track()[..., :2]
        self.offset = torch.randn(n, 1, 2, device=device) * cfg.tracking_error / 256
        goals = self.flows(seed, k0)
        observer, reward = self.observer, self.reward = ObjectFlow(), FlowReward(cfg)
        flow = observer.reset(k0[:, self.select], goals)
        reward.reset(goals)
        keypoints, previous, log = self._keypoints(), None, []
        while True:
            markers = env.markers().flatten(1) / cfg.marker_scale
            proprio = proprio6(env.proprio())
            tactile = agent.encoder(markers if previous is None else previous, markers)
            previous = markers
            phase = env.t % cfg.chunk
            if phase == 0:
                chunk = self._base_chunk(flow, proprio)
                noise = torch.randn(n, ACTION_DIM, device=device)            # exploration noise is held for one chunk
            plan = chunk[:, (phase + torch.arange(cfg.chunk)).clamp(max=cfg.chunk - 1)]
            phases = torch.full((n,), phase, device=device)
            action = plan[:, 0]
            if limit is not None:
                sample, _, mean = agent.actor(agent.observation(proprio, flow, tactile, plan, phases), noise)
                action = (action + limit[:, None] * (sample if explore else mean)).clamp(-1, 1)
            if record:
                log.append(dict(markers=markers, proprio=proprio, flow=flow, plan=plan, phase=phases, action=action,
                                reward=reward(reward.progress(keypoints), reward.align(keypoints))))
            if on_step is not None:
                on_step(self, keypoints, observer, reward)
            if env.done.all():
                break
            env.step(action)
            keypoints = self._keypoints()
            flow = observer.update(keypoints)
        return self._episodes(log) if record else None

    def _episodes(self, log):
        """The reward logged at step t + 1 belongs to action t."""
        cfg, episodes = self.agent.cfg, []
        data = {k: torch.stack([x[k] for x in log], 1) for k in log[0]}
        for i in range(self.env.n):
            n, success, unsafe = int(self.env.length[i]), bool(self.env.success[i]), bool(self.env.unsafe[i])
            e = {k: v[i, :n + 1] for k, v in data.items()}
            r = e['reward'][1:].clone()
            if success:
                r[-1] = 0.
            if unsafe:
                r[-1] = cfg.unsafe_reward
            total, returns = 0., []
            for x in reversed(r.tolist()):
                total = x + cfg.gamma * total
                returns.append(total)
            e.update(reward=r, returns=torch.tensor(returns[::-1], device=r.device), action=e['action'][:n], length=n,
                     success=success or unsafe, inserted=success, unsafe=unsafe)                     # `success` ends the return in the buffer
            episodes.append(e)
        return episodes


def evaluate(runner, seeds, limit, explore=False):
    """Success rate over ten episodes per seed, without exploration noise unless explore is set."""
    env, parts = runner.env, []
    limits = None if limit is None else torch.full((env.n,), limit, device=env.device)
    for seed in seeds:
        runner.run(limits, seed, explore)
        parts.append([x.clone() for x in (env.success, env.length, env.unsafe, env.max_force)])
    success, length, unsafe, force = map(torch.cat, zip(*parts))
    return dict(episodes=len(success), success=round(float(success.float().mean()), 3),
                seconds_to_success=round(float(length[success].float().mean()) / 20, 2) if success.any() else None,
                safety_stops=round(float(unsafe.float().mean()), 3), median_max_force=round(float(force.median()), 1))
