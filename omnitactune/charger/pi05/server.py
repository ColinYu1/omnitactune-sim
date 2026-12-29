"""Started by omnitactune/charger/remote.py in the openpi environment:  server.py CHECKPOINT.npz
(front images, wrist images, proprioception) -> actions (B, 10, 4). Denoising starts from zero, so the same input gives the same action."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 3)))
from omnitactune.charger.remote import serve  # noqa: E402


def load():
    import common
    import flax.traverse_util as traverse_util
    import jax
    import jax.numpy as jnp
    import numpy as np
    import openpi.models.model as model_lib
    import openpi.shared.nnx_utils as nnx_utils
    import openpi.transforms as transforms

    params = traverse_util.flatten_dict(common.base_params(jnp.bfloat16), sep='/')
    with np.load(sys.argv[1]) as z:
        stats = common.unpack_stats(z)
        params.update({k: z[k] for k in z.files if not k.startswith('stats/')})

    def cast(name, v):                                                       # language model in half precision
        return jnp.asarray(v, jnp.bfloat16 if v.dtype != np.float32 or 'llm' in name else jnp.float32)

    cfg = common.make_config(stats)
    model = cfg.model.load(traverse_util.unflatten_dict(
        {tuple(int(x) if x.isdigit() else x for x in k.split('/')): cast(k, v) for k, v in params.items()}))
    model.eval()
    sample = nnx_utils.module_jit(model.sample_actions)
    data = cfg.data.create('.', cfg.model)
    before = transforms.compose([*data.data_transforms.inputs, transforms.Normalize(stats, use_quantiles=True), *data.model_transforms.inputs])
    after = transforms.Unnormalize(stats, use_quantiles=True)

    def act(front, wrist, proprio):
        n = len(front)
        x = [before(dict(front=front[i], wrist=wrist[i], state=common.proprio6(proprio[i]), prompt=common.PROMPT)) for i in range(n)]
        batch = jax.tree.map(lambda *v: jnp.asarray(np.stack(v)), *x)
        noise = jnp.zeros((n, common.HORIZON, cfg.model.action_dim))
        out = np.asarray(sample(jax.random.key(0), model_lib.Observation.from_dict(batch), noise=noise), np.float32)
        return np.stack([after(dict(state=np.asarray(x[i]['state']), actions=out[i]))['actions'][:, :common.ACTION_DIM] for i in range(n)]).astype(np.float32)

    return act


serve(load)
