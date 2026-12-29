"""Residual policy on top of the frozen base policy, trained with SAC."""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_policy import ACTION_DIM, PROPRIO_DIM
from .flow import FLOW_DIM
from ..networks import LATENT_DIM, MARKER_DIM, ResidualActor, TactileEncoder, TwinCritic


class ResidualAgent:
    """Observation of actor and critic: proprioception, object flow, tactile latent, what is left of the current base chunk
    (as delta actions from the current hand pose), the position in the chunk, the base action of this step and the
    residual accumulated since the chunk started."""

    def __init__(self, cfg, base, device):
        self.cfg, self.base, self.device = cfg, base, device
        C = cfg.chunk
        obs_dim = PROPRIO_DIM + FLOW_DIM + LATENT_DIM + C * ACTION_DIM + C + 2 * ACTION_DIM
        self.encoder = TactileEncoder().to(device)
        self.actor = ResidualActor(obs_dim).to(device)
        self.critic = TwinCritic(obs_dim, cfg.residual_limit).to(device)
        self.encoder_target, self.critic_target = copy.deepcopy(self.encoder), copy.deepcopy(self.critic)
        self.log_alpha = torch.tensor(cfg.init_alpha, device=device).log().requires_grad_()
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), cfg.lr)
        self.opt_critic = torch.optim.Adam([dict(params=self.critic.parameters(), lr=cfg.lr), dict(params=self.encoder.parameters(), lr=cfg.lr_encoder)])
        self.opt_alpha = torch.optim.Adam([self.log_alpha], cfg.lr)

    def replay_fields(self):
        c, f, i = self.cfg, torch.float32, torch.long
        return dict(markers=((MARKER_DIM,), torch.float16), proprio=((PROPRIO_DIM,), f), flow=((FLOW_DIM,), f),
                    chunks=((c.candidates, c.chunk, ACTION_DIM), f),  # base chunks that were available at this step
                    n_chunks=((), i),                                 # all candidates at the start of a chunk, else 1 (the chosen one)
                    phase=((), i), offset=((ACTION_DIM,), f), action=((ACTION_DIM,), f), reward=((), f), ret=((), f))

    # ---- acting ----------------------------------------------------------
    def observation(self, proprio, flow, latent, chunk, phase, offset):
        """chunk: absolute base targets (B, chunk, 6). Returns the observation and the base action of this step.

        Residuals act as an offset of the base targets: the base action already contains the residuals of the earlier
        steps of this chunk. Without that, the base policy would pull the hand back to its own target at the next step."""
        C = self.cfg.chunk
        index = (phase[:, None] + torch.arange(C, device=self.device)).clamp(max=C - 1)
        targets = chunk.gather(1, index[..., None].expand(-1, -1, ACTION_DIM))
        actions = self.base.to_action(targets, proprio[:, None].expand(-1, C, -1)) + offset[:, None]
        base_action = actions[:, 0].clamp(-1, 1)
        obs = torch.cat([(proprio - self.base.proprio_mean) / self.base.proprio_std, flow, latent,
                         (actions / 3).clamp(-3, 3).flatten(1), F.one_hot(phase, C).float(), base_action, offset], -1)
        return obs, base_action

    @torch.no_grad()
    def select_chunk(self, chunks, proprio, flow, latent, limit):
        """Index of the candidate (B, K, chunk, 6) whose first action, with its residual, has the highest Q."""
        b, k = chunks.shape[:2]
        rep = lambda x: x.repeat_interleave(k, 0)
        zeros = torch.zeros(b * k, dtype=torch.long, device=self.device)
        obs, base = self.observation(rep(proprio), rep(flow), rep(latent), chunks.flatten(0, 1), zeros, torch.zeros(b * k, ACTION_DIM, device=self.device))
        action = base if limit is None else (base + rep(limit)[:, None] * self.actor(obs)[2]).clamp(-1, 1)
        return self.critic(obs, base, action).min(0).values.view(b, k).argmax(1)

    # ---- learning --------------------------------------------------------
    def bc_weight(self, step):
        c = self.cfg
        return c.bc_weight + (c.bc_weight_end - c.bc_weight) * min(1., step / c.bc_decay_steps)

    def _draw_chunks(self, buf, row, m):
        """m base chunks per row that were available there -> (B * m, chunk, 6)."""
        i = (torch.rand(len(row), m, device=self.device) * buf.data['n_chunks'][row][:, None]).long()
        return buf.data['chunks'][row[:, None], i].flatten(0, 1)

    def update(self, buf, limit, step=0, train_actor=True):
        c, D = self.cfg, buf.data
        episode, t = buf.sample(c.batch)
        start, length = buf.start[episode], buf.length[episode]
        t_next = torch.minimum(t + c.n_step, length)
        row, row_next = start + t, start + t_next
        M = c.batch_candidates
        rep = lambda x: x.repeat_interleave(M, 0)

        # tactile latents now and n steps later; each sample gets its own random gain and a little noise
        gain = 1 + (torch.rand(c.batch, 1, device=self.device) - .5) * .4
        frame = lambda r: (lambda x: x * gain + torch.randn_like(x) * .01)(D['markers'][r].float())
        first = lambda r: torch.maximum(r - 1, start)                 # the first frame of an episode is its own predecessor
        now = frame(row)
        latent = self.encoder(frame(first(row)), now)
        prev_next, now_next = frame(first(row_next)), frame(row_next)

        # n-step target. Only success is terminal; a time-out still bootstraps.
        with torch.no_grad():
            k = torch.arange(c.n_step, device=self.device)
            tk = t[:, None] + k
            rewards = D['reward'][start[:, None] + torch.minimum(tk, length[:, None])] * (tk < length[:, None])
            args = [rep(D['proprio'][row_next]), rep(D['flow'][row_next])]
            tail = [self._draw_chunks(buf, row_next, M), rep(D['phase'][row_next]), rep(D['offset'][row_next])]
            obs, base = self.observation(*args, rep(self.encoder(prev_next, now_next)), *tail)
            action = (base + limit * self.actor(obs)[0]).clamp(-1, 1) if limit > 0 else base
            obs_target, _ = self.observation(*args, rep(self.encoder_target(prev_next, now_next)), *tail)
            value = self.critic_target(obs_target, base, action).min(0).values.view(c.batch, M).mean(1)
            terminal = (t_next == length) & (buf.success[episode] > 0)
            target = (rewards * c.gamma ** k).sum(1) + c.gamma ** (t_next - t) * value * ~terminal

        # critic and tactile encoder. The executed chunk is stored at the step after a chunk was chosen.
        executed = torch.where((D['phase'][row] < c.chunk - 1)[:, None, None], D['chunks'][torch.minimum(row + 1, start + length), 0], D['chunks'][row, 0])
        obs, base = self.observation(D['proprio'][row], D['flow'][row], latent, executed, D['phase'][row], D['offset'][row])
        q = self.critic(obs, base, D['action'][row])
        q_loss = ((q - target) ** 2).mean(1).sum()
        rec_loss = F.mse_loss(self.encoder.decoder(latent), now)
        self.opt_critic.zero_grad(set_to_none=True)
        (q_loss + c.reconstruction_weight * rec_loss).backward()
        nn.utils.clip_grad_norm_([*self.critic.parameters(), *self.encoder.parameters()], 10.)
        self.opt_critic.step()
        info = dict(q_loss=q_loss, reconstruction=rec_loss, q=q.mean())

        if train_actor:
            info.update(self._update_actor(buf, row, latent.detach(), limit, step, rep))
        with torch.no_grad():
            for net, net_target in ((self.encoder, self.encoder_target), (self.critic, self.critic_target)):
                for p, p_target in zip(net.parameters(), net_target.parameters()):
                    p_target.lerp_(p, c.tau)
        return info

    def _update_actor(self, buf, row, latent, limit, step, rep):
        c, D = self.cfg, buf.data
        chunks = self._draw_chunks(buf, row, c.batch_candidates)
        obs, base = self.observation(rep(D['proprio'][row]), rep(D['flow'][row]), rep(latent), chunks, rep(D['phase'][row]), rep(D['offset'][row]))
        residual, log_prob, mean = self.actor(obs)
        self.critic.requires_grad_(False)
        q = self.critic(obs, base, (base + limit * residual).clamp(-1, 1)).min(0).values
        with torch.no_grad():
            q_mean = self.critic(obs, base, (base + limit * mean).clamp(-1, 1)).min(0).values
            q_base = self.critic(obs, base, base).min(0).values
            free = (q_mean >= q_base) & (q_mean - rep(D['ret'][row]) <= c.bc_margin)
        penalty = (~free * (mean ** 2).sum(-1)).mean()
        alpha = self.log_alpha.exp().detach()
        loss = (alpha * log_prob - q).mean() + self.bc_weight(step) * penalty
        self.opt_actor.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.)
        self.opt_actor.step()
        self.critic.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (log_prob.detach() + c.target_entropy)).mean()
        self.opt_alpha.zero_grad()
        alpha_loss.backward()
        self.opt_alpha.step()
        return dict(alpha=alpha, entropy=-log_prob.mean(), residual_sq=(mean ** 2).sum(-1).mean(), gain_over_base=(q_mean - q_base).mean())

    # ---- checkpoints -----------------------------------------------------
    def policy_state(self):
        return dict(config=self.cfg.to_dict(), encoder=self.encoder.state_dict(), actor=self.actor.state_dict(), critic=self.critic.state_dict())

    def load_policy(self, s):
        for k in ('encoder', 'actor', 'critic'):
            getattr(self, k).load_state_dict(s[k])

    _TRAINED = ('encoder', 'actor', 'critic', 'encoder_target', 'critic_target', 'opt_actor', 'opt_critic', 'opt_alpha')

    def state_dict(self):
        return dict(log_alpha=self.log_alpha.detach().cpu(), **{k: getattr(self, k).state_dict() for k in self._TRAINED})

    def load_state_dict(self, s):
        self.log_alpha.data.copy_(s['log_alpha'])
        for k in self._TRAINED:
            getattr(self, k).load_state_dict(s[k])
