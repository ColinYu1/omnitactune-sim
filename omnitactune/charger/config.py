"""Settings of the charger residual. The yaml files in configs/charger/ only hold what differs from these defaults."""
from dataclasses import dataclass

from ..peg.config import Config


@dataclass
class ChargerConfig(Config):
    base: str = 'flow'                    # frozen base policy: 'flow' or 'pi05'
    updates_per_step: float = 3.0
    marker_scale: float = 1.0             # pixels
    eval_every: int = 10000
    # exploration: the target entropy of the four residual dimensions falls over the first steps, so the noise fades out
    entropy_start: float = 0.0
    entropy_end: float = -8.0
    entropy_steps: int = 30000
    # reward, see omnitactune/charger/flow.py
    reward_scale: float = 0.2
    align_weight: float = 0.5
    align_mm: float = 2.0
    progress_cap: float = 0.7
    unsafe_reward: float = -5.0
    # observation
    tracking_error: float = 0.35          # [px] added to the simulator's point tracks: an offset per episode and noise per point
