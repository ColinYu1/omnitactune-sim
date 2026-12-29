"""Checks of the flow reward. Needs only PyTorch:  python tests/test_peg_flow.py"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omnitactune.peg.flow import (HOVER, OFF_PATH_WEIGHT, L, N_APPROACH, PATH_NORM, REWARD_SCALE, FlowReward, peg_keypoints,  # noqa: E402
                              reference_trajectory, reward)
from omnitactune.geometry import quat_from_angle_axis, quat_mul, transform_points  # noqa: E402

DEPTH, LENGTH = .028, .05
KEYPOINTS = peg_keypoints(LENGTH, 'cpu')
HOLE = torch.tensor([[.5, 0., .01]])
START = torch.tensor([[.42, .06, .12]])
TILT = quat_from_angle_axis(torch.tensor([.3]), torch.tensor([[1., 0., 0.]]))
UPRIGHT = torch.tensor([[0., 0., 0., 1.]])
TRAJ = reference_trajectory(START, TILT, HOLE, DEPTH, KEYPOINTS)
FLOW = FlowReward(TRAJ)
at = lambda dx, height, quat=UPRIGHT: transform_points(quat, HOLE + torch.tensor([[dx, 0., height]]), KEYPOINTS)
p = lambda *a, **k: FLOW.progress(at(*a, **k)).item()


def test_trajectory():
    assert TRAJ.shape == (1, L, 32, 3)
    assert torch.allclose(TRAJ[:, -1], at(0, 0), atol=1e-5)
    assert torch.allclose(TRAJ[:, N_APPROACH - 1], at(0, DEPTH + HOVER), atol=1e-5)


def test_progress_grows_along_the_trajectory():
    v = torch.stack([FLOW.progress(TRAJ[:, i]) for i in range(L)])[:, 0]
    assert (v[1:] >= v[:-1] - 1e-6).all() and v.min() >= 0 and abs(v[-1] - 1) < 1e-4


def test_value_on_the_insertion_segment():
    # on the axis only the path term is left, and the cheapest way is straight to the last pose: 0.5 * 1.5 * height / 0.35 m
    for h in (.02, .01, .005):
        assert abs(p(0, h) - (1 - .5 * OFF_PATH_WEIGHT * h / PATH_NORM)) < 1e-3


def test_millimetres_matter_at_the_rim():
    rim = DEPTH + .001
    v = [p(dx, rim) for dx in (0, .001, .002, .004)]
    assert v[0] > v[1] > v[2] > v[3]
    assert abs((v[0] - v[2]) - .5 * math.tanh(.5)) < .02              # 2 mm off costs ~0.23 out of 1


def test_spin_about_the_axis_does_not_affect_alignment():
    spin = quat_mul(quat_from_angle_axis(torch.tensor([1.]), torch.tensor([[0., 0., 1.]])), UPRIGHT)
    assert abs(FLOW.align_term(at(.002, .03)) - FLOW.align_term(at(.002, .03, spin))) < 1e-4


def test_reward():
    r = reward(torch.tensor([0., .5, .9]), torch.tensor([False, False, True]))
    assert torch.allclose(r, torch.tensor([-REWARD_SCALE, -.5 * REWARD_SCALE, 0.]))


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok', name)
    for text, args in (('20 cm above the hole', (0, .2)), ('hover pose', (0, DEPTH + HOVER)), ('on the rim, 2 mm off', (.002, DEPTH)), ('on the rim, centred', (0, DEPTH)),
                       ('half way in', (0, DEPTH / 2)), ('at the bottom', (0, 0))):
        k = at(*args)
        print(f'{text:22s} path term {FLOW.path_term(k).item():.3f}  align term {FLOW.align_term(k).item():.3f}  progress {p(*args):.3f}  reward {REWARD_SCALE * (p(*args) - 1):+.4f}')
