"""All settings of the residual policy. The yaml files in configs/ only hold what differs from these defaults."""
from dataclasses import asdict, dataclass, fields

import yaml


@dataclass
class Config:
    # residual
    residual_limit: float = 0.3       # largest residual per step, as a fraction of the action range (0.3 = 3 mm, 0.015 rad)
    ramp_episodes: int = 10           # the limit grows linearly to its final value over the first episodes
    chunk: int = 4                    # the base policy is queried every 4 steps; residuals accumulate in between
    offset_limit: float = 1.5         # bound on the accumulated residual
    # base policy candidates and regulariser
    candidates: int = 8               # chunks sampled from the base policy; the critic picks the one to execute
    select_ramp_steps: int = 20000    # this choice is phased in over the first steps of training
    bc_weight: float = 0.1            # penalty that keeps the residual small where the critic sees no gain
    bc_weight_end: float = 0.01
    bc_decay_steps: int = 20000
    bc_margin: float = -1.0           # penalty is lifted only if Q(residual) - observed return <= bc_margin
    # SAC
    steps: int = 150000               # environment steps, summed over the parallel environments
    warmup_episodes: int = 30         # episodes of the base policy alone ...
    warmup_updates: int = 3000        # ... followed by updates of critic and tactile encoder only
    updates_per_step: float = 1.0
    batch: int = 256
    batch_candidates: int = 4         # base candidates per sampled transition
    gamma: float = 0.99
    n_step: int = 3
    tau: float = 0.005
    lr: float = 3e-4
    lr_encoder: float = 1e-4
    target_entropy: float = -6.0
    init_alpha: float = 0.01
    reconstruction_weight: float = 0.1
    marker_scale: float = 10.0        # pixels
    # run
    envs: int = 10
    eval_every: int = 15000
    eval_rounds: int = 10             # rounds of `envs` episodes

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    @classmethod
    def from_dict(cls, d):
        unknown = set(d) - {f.name for f in fields(cls)}
        assert not unknown, f'unknown settings: {sorted(unknown)}'
        return cls(**d)

    def to_dict(self):
        return asdict(self)
