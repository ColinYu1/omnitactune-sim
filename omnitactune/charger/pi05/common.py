"""pi0.5 on the charger demonstrations: front and wrist image + hand pose -> chunk of (x, y, z, yaw) actions. Shared by training and
inference. Runs in the openpi environment; OPENPI_ROOT is the checkout of https://github.com/Physical-Intelligence/openpi."""
import dataclasses
import os
import sys

OPENPI_ROOT = os.path.abspath(os.environ.get('OPENPI_ROOT', 'openpi'))
sys.path.insert(0, f'{OPENPI_ROOT}/scripts')

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import openpi.models.model as model_lib  # noqa: E402
import openpi.models.pi0_config as pi0_config  # noqa: E402
import openpi.shared.download as download  # noqa: E402
import openpi.shared.normalize as normalize  # noqa: E402
import openpi.training.config as config_lib  # noqa: E402
import openpi.training.optimizer as optimizer  # noqa: E402
import openpi.training.weight_loaders as weight_loaders  # noqa: E402
import openpi.transforms as transforms  # noqa: E402

BASE = 'gs://openpi-assets/checkpoints/pi05_base/params'
PROMPT = 'insert the charger into the power strip'
HORIZON, ACTION_DIM = 10, 4

# only two cameras: the empty third one would be masked anyway and costs time
_preprocess = model_lib.preprocess_observation
model_lib.preprocess_observation = lambda rng, obs, *, train=False, **k: _preprocess(rng, obs, train=train, image_keys=('base_0_rgb', 'left_wrist_0_rgb'))


def proprio6(p):
    """The same as omnitactune.charger.flow_policy.proprio6."""
    return np.concatenate([p[..., :5], p[..., 9:].sum(-1, keepdims=True)], -1).astype(np.float32)


class Demos:
    """One item per time step; actions beyond the end repeat the last one."""

    def __init__(self, path):
        self.episodes, self.index = [], []
        with h5py.File(path, 'r') as f:
            for k in sorted(f):
                d, n = f[k], len(f[k]['action']) - 1
                self.index += [(len(self.episodes), t) for t in range(n)]
                self.episodes.append((d['rgb'][:n], d['wrist'][:n], proprio6(d['proprio'][:n]), d['action'][:n].astype(np.float32)))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        e, t = self.index[int(i)]
        front, wrist, state, actions = self.episodes[e]
        return dict(front=front[t], wrist=wrist[t], state=state[t], actions=actions[np.minimum(np.arange(t, t + HORIZON), len(actions) - 1)], prompt=PROMPT)

    def stats(self):
        def f(x):
            return normalize.NormStats(mean=x.mean(0), std=x.std(0), q01=np.quantile(x, .01, 0), q99=np.quantile(x, .99, 0))
        return dict(state=f(np.concatenate([e[2] for e in self.episodes])), actions=f(np.concatenate([e[3] for e in self.episodes])))


@dataclasses.dataclass(frozen=True)
class Inputs(transforms.DataTransformFn):
    def __call__(self, d):
        o = dict(state=d['state'], image=dict(base_0_rgb=d['front'], left_wrist_0_rgb=d['wrist']),
                 image_mask=dict(base_0_rgb=np.True_, left_wrist_0_rgb=np.True_), prompt=d['prompt'])
        if 'actions' in d:
            o['actions'] = d['actions']
        return o


@dataclasses.dataclass(frozen=True)
class DataConfig(config_lib.DataConfigFactory):
    repo_id: str = 'charger'
    norm_stats: dict = None

    def create(self, assets_dirs, model_config):
        return config_lib.DataConfig(repo_id='charger', asset_id='charger', norm_stats=self.norm_stats, data_transforms=transforms.Group(inputs=[Inputs()]),
                                     model_transforms=config_lib.ModelTransformFactory()(model_config), use_quantile_norm=True)


def make_config(norm_stats, steps=1000, batch=32, devices=1, out='.'):
    m = pi0_config.Pi0Config(pi05=True, action_horizon=HORIZON, max_token_len=64, paligemma_variant='gemma_2b_lora', action_expert_variant='gemma_300m_lora')
    return config_lib.TrainConfig(
        name='charger', exp_name='pi05', model=m, data=DataConfig(norm_stats=norm_stats), freeze_filter=m.get_freeze_filter(), ema_decay=None,
        weight_loader=weight_loaders.CheckpointWeightLoader(BASE), batch_size=batch, num_workers=2, fsdp_devices=devices,
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=300, peak_lr=5e-5, decay_steps=2000, decay_lr=5e-6),
        optimizer=optimizer.AdamW(clip_gradient_norm=1.), num_train_steps=steps, log_interval=50, save_interval=1000, keep_period=None,
        wandb_enabled=False, overwrite=True, checkpoint_base_dir=out)


def pack_stats(stats):
    return {f'stats/{name}/{q}': np.asarray(getattr(s, q)) for name, s in stats.items() for q in ('mean', 'std', 'q01', 'q99')}


def unpack_stats(z):
    return {name: normalize.NormStats(**{q: z[f'stats/{name}/{q}'] for q in ('mean', 'std', 'q01', 'q99')}) for name in ('state', 'actions')}


def base_params(dtype):
    return model_lib.restore_params(download.maybe_download(BASE), restore_type=np.ndarray, dtype=dtype)
