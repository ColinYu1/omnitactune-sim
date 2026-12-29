"""Tactile residual on a frozen base policy, trained with SAC. The same method as omnitactune/peg/agent.py, for 4D actions, one base
chunk per query and residuals that do not accumulate."""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..networks import LATENT_DIM, MARKER_DIM, ResidualActor, TactileEncoder, TwinCritic

from .flow import FLOW_DIM
from .flow_policy import ACTION_DIM, PROPRIO_DIM


class ResidualAgent:
    TRAINED = ('encoder', 'actor', 'critic', 'encoder_target', 'critic_target', 'actor_opt', 'critic_opt', 'alpha_opt')

    def __init__(self, cfg, flow_policy, device):
        """flow_policy: the base with cfg.base == 'flow'; with pi0.5 only its input normalisation is used."""
        self.cfg, self.flow_policy, self.device = cfg, flow_policy, device
        obs_dim = PROPRIO_DIM + FLOW_DIM + LATENT_DIM + cfg.chunk * ACTION_DIM + cfg.chunk
        self.encoder = TactileEncoder().to(device)
        self.actor = ResidualActor(obs_dim, action_dim=ACTION_DIM).to(device)
        self.critic = TwinCritic(obs_dim, cfg.residual_limit, action_dim=ACTION_DIM).to(device)
        self.encoder_target, self.critic_target = copy.deepcopy(self.encoder), copy.deepcopy(self.critic)
        self.log_alpha = torch.tensor(cfg.init_alpha, device=device).log().requires_grad_()
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), cfg.lr)
        self.critic_opt = torch.optim.Adam([dict(params=self.critic.parameters(), lr=cfg.lr),
                                            dict(params=self.encoder.parameters(), lr=cfg.lr_encoder)])
        self.alpha_opt = torch.optim.Adam([self.log_alpha], cfg.lr)

    def replay_fields(self):
        f = torch.float32
        return dict(markers=((MARKER_DIM,), f), proprio=((PROPRIO_DIM,), f), flow=((FLOW_DIM,), f), plan=((self.cfg.chunk, ACTION_DIM), f),
                    phase=((), torch.long), action=((ACTION_DIM,), f), reward=((), f), returns=((), f))

    def observation(self, proprio, flow, tactile, plan, phase):
        """plan: base actions from now to the end of the chunk, the last one repeated; phase: step within the chunk."""
        flow, proprio = self.flow_policy.normalize(flow, proprio)
        return torch.cat([proprio, flow, tactile, plan.flatten(1), F.one_hot(phase, self.cfg.chunk).float()], -1)

    def _anneal(self, start, end, step, steps):
        return start + (end - start) * min(1., step / steps)

    def update(self, buf, limit, step=0, train_actor=True):
        c, D = self.cfg, buf.data
        episode, t = buf.sample(c.batch)
        start, length = buf.start[episode], buf.length[episode]
        t_next = torch.minimum(t + c.n_step, length)
        now, later = start + t, start + t_next
        gain = 1 + (torch.rand(c.batch, 1, device=self.device) - .5) * .4    # tactile augmentation: sensor gain and noise

        def markers(i):
            x = D['markers'][i]
            return x * gain + torch.randn_like(x) * .01

        def observe(i, tactile):
            return self.observation(D['proprio'][i], D['flow'][i], tactile, D['plan'][i], D['phase'][i])

        # critic and tactile encoder
        current = markers(now)
        tactile = self.encoder(markers(torch.maximum(now - 1, start)), current)
        before, after = markers(torch.maximum(later - 1, start)), markers(later)
        with torch.no_grad():
            tactile_next, tactile_target = self.encoder(before, after), self.encoder_target(before, after)
            k = torch.arange(c.n_step, device=self.device)
            tk = t[:, None] + k
            rewards = D['reward'][start[:, None] + torch.minimum(tk, length[:, None])] * (tk < length[:, None])
            base = D['plan'][later][:, 0]
            action = (base + limit * self.actor(observe(later, tactile_next))[0]).clamp(-1, 1) if limit > 0 else base
            q_next = self.critic_target(observe(later, tactile_target), base, action).min(0).values
            ended = (t_next == length) & (buf.success[episode] > 0)          # success or safety stop; the time limit bootstraps
            target = (rewards * c.gamma ** k).sum(1) + c.gamma ** (t_next - t) * q_next * ~ended
        base = D['plan'][now][:, 0]
        q = self.critic(observe(now, tactile), base, D['action'][now])
        q_loss = ((q - target) ** 2).mean(1).sum()
        reconstruction = F.mse_loss(self.encoder.decoder(tactile), current)
        self.critic_opt.zero_grad()
        (q_loss + c.reconstruction_weight * reconstruction).backward()
        nn.utils.clip_grad_norm_([*self.critic.parameters(), *self.encoder.parameters()], 10.)
        self.critic_opt.step()
        info = dict(q_loss=q_loss, reconstruction=reconstruction, q=q.mean())

        if train_actor:
            obs = observe(now, tactile.detach())
            sample, log_prob, mean = self.actor(obs)
            self.critic.requires_grad_(False)
            q_sample = self.critic(obs, base, (base + limit * sample).clamp(-1, 1)).min(0).values
            with torch.no_grad():                                            # keep the residual small where the critic sees no gain
                q_mean = self.critic(obs, base, (base + limit * mean).clamp(-1, 1)).min(0).values
                q_base = self.critic(obs, base, base).min(0).values
                free = (q_mean >= q_base) & (q_mean - D['returns'][now] <= c.bc_margin)
            bc = self._anneal(c.bc_weight, c.bc_weight_end, step, c.bc_decay_steps)
            alpha = self.log_alpha.exp().detach()
            loss = (alpha * log_prob - q_sample).mean() + bc * (~free * (mean ** 2).sum(-1)).mean()
            self.actor_opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 10.)
            self.actor_opt.step()
            self.critic.requires_grad_(True)
            entropy = self._anneal(c.entropy_start, c.entropy_end, step, c.entropy_steps)
            alpha_loss = -(self.log_alpha * (log_prob.detach() + entropy)).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()
            info.update(alpha=alpha, entropy=-log_prob.mean(), residual_sq=(mean ** 2).sum(-1).mean(), q_gain=(q_mean - q_base).mean())
        with torch.no_grad():
            for net, net_target in ((self.encoder, self.encoder_target), (self.critic, self.critic_target)):
                for p, p_target in zip(net.parameters(), net_target.parameters()):
                    p_target.lerp_(p, c.tau)
        return info

    # ---- saving ----------------------------------------------------------
    def policy_state(self):
        return dict(config=self.cfg.to_dict(), encoder=self.encoder.state_dict(), actor=self.actor.state_dict())

    def load_policy(self, s):
        self.encoder.load_state_dict(s['encoder'])
        self.actor.load_state_dict(s['actor'])

    def state_dict(self):
        return dict(log_alpha=self.log_alpha.detach().cpu(), **{k: getattr(self, k).state_dict() for k in self.TRAINED})

    def load_state_dict(self, s):
        self.log_alpha.data.copy_(s['log_alpha'])
        for k in self.TRAINED:
            getattr(self, k).load_state_dict(s[k])
