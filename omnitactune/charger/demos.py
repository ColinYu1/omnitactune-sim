"""Reading the demonstrations. No torch, no simulator: also used from the generator's environment."""
import h5py
import numpy as np

T = 32                                                                       # frames of the generated flow
TEXT = 'insert the charger into the power strip'
SEARCH = 2                                                                   # mode of the scripted demonstrator while it searches in contact


def reference_track(demo):
    """(33, 1024, 2) target of the generator, in [0, 1]: the search in contact is cut out, the rest resampled to equal steps in the image."""
    uv, keep = demo['uvd'][()][..., :2], demo['mode'][()] != SEARCH
    keep[0] = keep[-1] = True
    uv = uv[keep]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(uv.mean(1), axis=0), axis=1) + 1e-5)]
    q = np.linspace(0, s[-1], T + 1)
    i = np.clip(np.searchsorted(s, q) - 1, 0, len(s) - 2)
    w = ((q - s[i]) / (s[i + 1] - s[i]))[:, None, None]
    return (uv[i] * (1 - w) + uv[i + 1] * w).astype(np.float32)


def first_images_and_tracks(path):
    with h5py.File(path, 'r') as f:
        return [(f[k]['rgb'][0], reference_track(f[k])) for k in sorted(f)]
