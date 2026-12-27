"""One synchronous batch of episodes with base policy + residual."""
import torch

from .base_policy import ACTION_DIM
from .flow import ObjectFlow, reward


class Runner:
    def __init__(self, env, agent):
        self.env, self.agent, self.flow = env, agent, ObjectFlow(env)

    @torch.no_grad()
    def run(self, limit, seed=None, explore=False, step=0, record=False, generator=None, on_step=None):
        """limit: (n,) residual limit per environment; None runs the base policy alone.
        explore: sample the residual and phase in the choice between base candidates (training). Returns the episodes if `record`."""
        env, agent, c = self.env, self.agent, self.agent.cfg
        n, dev = env.n, env.device
        env.reset(seed)
        flow, progress = self.flow.reset()
        previous, log, rows = None, [], torch.arange(n, device=dev)
        while True:
            markers, proprio = env.markers().flatten(1) / c.marker_scale, env.proprio()
            latent = agent.encoder(markers if previous is None else previous, markers)
            previous, phase = markers, env.t % c.chunk
            if on_step is not None:
                on_step(self, progress)

            if phase == 0:                                            # new base chunk, accumulated residual back to zero
                # exploration noise is drawn once per chunk, so that it moves the hand instead of averaging out
                noise = torch.randn(n, ACTION_DIM, device=dev) if explore else None
                available = agent.base.sample(env.images(), proprio, c.candidates, generator)[:, :, :c.chunk]
                pick = torch.zeros_like(rows)
                if limit is not None:
                    pick = agent.select_chunk(available, proprio, flow, latent, limit)
                    if explore:
                        pick = torch.where(torch.rand(n, device=dev) < step / c.select_ramp_steps, pick, torch.zeros_like(pick))
                chunk, offset, n_chunks = available[rows, pick], torch.zeros(n, ACTION_DIM, device=dev), c.candidates
            else:
                available, n_chunks = chunk[:, None].expand(-1, c.candidates, -1, -1), 1

            phases = torch.full_like(rows, phase)
            obs, base_action = agent.observation(proprio, flow, latent, chunk, phases, offset)
            offset_before, action = offset, base_action
            if limit is not None:
                sample, _, mean = agent.actor(obs, noise)
                residual = limit[:, None] * (sample if explore else mean)
                action = (base_action + residual).clamp(-1, 1)
                offset = (offset + residual).clamp(-c.offset_limit, c.offset_limit)
            if record:
                log.append(dict(markers=markers, proprio=proprio, flow=flow, chunks=available, n_chunks=torch.full_like(rows, n_chunks),
                                phase=phases, offset=offset_before, action=action, progress=progress))
            if bool(env.done.all()):
                break
            env.step(action)
            flow, progress = self.flow.update()
        return self._episodes(log) if record else None

    def _episodes(self, log):
        env, gamma = self.env, self.agent.cfg.gamma
        data = {k: torch.stack([x[k] for x in log], 1) for k in log[0]}
        episodes = []
        for i in range(env.n):
            n = int(env.length[i])
            e = {k: v[i, :n + 1] for k, v in data.items()}
            # reward of action t is the progress it leads to
            success = torch.zeros(n, dtype=torch.bool, device=env.device)
            success[-1] = env.success[i]
            e['reward'] = reward(e.pop('progress')[1:], success)
            ret, g = [], 0.
            for r in reversed(e['reward'].tolist()):                  # observed discounted return
                g = r + gamma * g
                ret.append(g)
            e['ret'] = torch.tensor(ret[::-1], device=env.device)
            e['action'] = e['action'][:n]
            episodes.append(dict(e, length=n, success=bool(env.success[i])))
        return episodes


def evaluate(runner, rounds, seed, limit):
    """Deterministic policy from reproducible start poses. limit=None evaluates the base policy."""
    env, out = runner.env, []
    limits = None if limit is None else torch.full((env.n,), limit, device=env.device)
    for r in range(rounds):
        generator = torch.Generator(env.device)
        generator.manual_seed(r)
        runner.run(limits, seed=seed + r, generator=generator)
        out.append(dict(success=env.success.clone(), length=env.length.clone(), max_force=env.max_force.clone()))
    return {k: torch.cat([o[k] for o in out]) for k in out[0]}


def summary(result):
    s = result['success']
    return dict(episodes=len(s), success_rate=round(s.float().mean().item(), 4),
                seconds_to_success=round(result['length'][s].float().mean().item() / 20, 2) if s.any() else None,
                median_max_force=round(result['max_force'].median().item(), 1))
