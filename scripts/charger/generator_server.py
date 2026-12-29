"""Started by omnitactune/charger/remote.py in the Im2Flow2Act environment:  generator_server.py LORA DENOISING_STEPS"""
import sys

import _path  # noqa: F401
from omnitactune.charger.remote import serve


def load():
    from omnitactune.charger.generator import FlowGenerator
    g = FlowGenerator(sys.argv[1])
    g.model.unet = g.model.unet.merge_and_unload()
    return lambda images, points, seed: g.sample(list(images), points, seed=seed, steps=int(sys.argv[2]))


serve(load)
