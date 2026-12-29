"""LoRA finetuning of pi0.5 with openpi's own trainer. Run it with the Python of the openpi environment.

Only the trained parameters are saved (LoRA layers, image encoder, action heads), together with the normalisation of states and
actions. The frozen ones stay in the official base checkpoint, which is downloaded on first use."""
import argparse
import os
import tempfile

import common                                                                # first: puts openpi/scripts on the path
import flax.traverse_util as traverse_util
import jax
import numpy as np
import openpi.training.checkpoints as checkpoints
import openpi.training.data_loader as data_loader
import train as openpi_trainer                                               # openpi/scripts/train.py


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/charger/demos.h5')
    p.add_argument('--out', default='checkpoints/charger/pi05.npz')
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--devices', type=int, default=1, help='GPUs the parameters are spread over')
    a = p.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    demos = common.Demos(a.data)
    stats = demos.stats()
    cfg = common.make_config(stats, a.steps, a.batch, a.devices, tempfile.mkdtemp(prefix='pi05_'))

    def save_state(manager, state, loader, step):
        params = traverse_util.flatten_dict(state.params.filter(cfg.trainable_filter).to_pure_dict(), sep='/')
        np.savez(f'{out}.tmp.npz', **common.pack_stats(stats), **{k: np.asarray(jax.device_get(v), np.float32) for k, v in params.items()})
        os.replace(f'{out}.tmp.npz', out)
        print('saved', out, 'at step', step, flush=True)

    data_loader.create_torch_dataset = lambda *args, **kwargs: demos
    checkpoints.save_state = save_state
    openpi_trainer.main(cfg)


if __name__ == '__main__':
    main()
