# OmniTacTune in simulation: tactile residual RL for insertion

**[Project page](https://colinyu1.github.io/omnitactune-site/) · [Paper](https://arxiv.org/abs/2607.03723) · [Trained policies and demonstrations (download)](https://github.com/ColinYu1/omnitactune-sim/releases)**

[Kelin Yu](https://colinyu1.github.io/)\*, [Haode Zhang](https://haodezhang.github.io/)\*, [Harish Ravichandar](https://harishravichandar.com/), [Yunhai Han](https://y8han.github.io/), [Ruohan Gao](https://ruohangao.github.io/) (\* equal contribution). CoRL 2026.

A visual base policy brings the object to the hole but often fails to get it in. This repository freezes that policy and learns a
small **tactile residual** on top of it with online RL. It is a simulation version of OmniTacTune, not the code of the real-robot
experiments in the paper. Both tasks run in the [HydroShear](https://github.com/MMintLab/hydroshear) tactile simulator (Isaac Gym).

| | [Peg insertion](omnitactune/peg/README.md) | [Charger insertion](omnitactune/charger/README.md) |
|---|---|---|
| | ![peg](assets/peg.gif) | ![charger](assets/charger.gif) |
| Task | 16 mm peg, 17 mm hole | two-prong wall charger, power strip, 0.25 mm of play per side |
| Base policy | diffusion policy, wrist + front image | flow policy, or finetuned pi0.5 |
| Object flow | from the simulated peg and hole pose | from a finetuned Im2Flow2Act generator, 2D points in the image |
| Base policy alone | 19.6% | 40% (flow policy) |
| **With tactile residual** | **91.4%** | **85.2%** (flow policy) |

Success rates are means over training seeds on start poses that were not used in training. Each task has its own README with all
results, the flow and reward, the commands and the checkpoints.

## How it works

```
 images / flow ───────────────────► base policy (frozen) ──► a_base ────────────┐
                                        │ action chunk                          ▼
 object flow, proprioception ───────────┼──► residual actor (SAC) ──► limit · a_res ──►  a = a_base + limit · a_res ──► robot, 20 Hz
 marker displacement ──► MLP ───────────┘
```

1. **Base policy.** Trained on 50 demonstrations, asked for a new action chunk every 4 steps, and frozen from here on.
2. **Tactile encoder** (`networks.py`). The shear marker displacements of both fingers (2 × 9 × 7 arrows), current and previous
   frame, go through a small MLP to a 32-D latent. It is trained by the critic loss plus a reconstruction loss.
3. **Residual actor.** Sees proprioception, object flow, the tactile latent and the base action chunk, and outputs a correction in
   [-1, 1], which is multiplied by the residual limit (0.15 or 0.30 of the action range).
4. **Reward.** The desired motion of the object, its flow, defines progress `p` between 0 and 1. Every step pays `0.2 · (p − 1)`, and the
   step that completes the insertion pays 0. An episode ends with success, so finishing early is worth as much as staying at `p = 1` for
   ever, and hovering next to the hole does not pay. How `p` is computed differs between the tasks and is explained in their READMEs.
5. **Training.** 30 episodes of the base policy alone warm up the critic and the tactile encoder. Then the residual limit is ramped up
   over 10 episodes, and actor, critic and encoder are trained with SAC for 150k environment steps. A penalty keeps the residual small
   where the critic sees no gain.

## Installation

1. Install [HydroShear](https://github.com/MMintLab/hydroshear) with its Isaac Gym environment (Python 3.8) and download its `quickstart_ckpt`. We tested with commit `f815b82`.
2. In the same environment:

```bash
git clone https://github.com/ColinYu1/omnitactune-sim.git && cd omnitactune-sim
pip install -r requirements.txt
export HYDROSHEAR_CKPT=/path/to/quickstart_ckpt        # default: checkpoints/quickstart_ckpt
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
```

One GPU is enough. The first run computes signed distance fields for the tactile model and caches them in `~/.cache/omnitactune_sim`.
The charger task needs its assets, and pi0.5 and the flow generator run in environments of their own; see its
[README](omnitactune/charger/README.md).

Then continue with [peg insertion](omnitactune/peg/README.md) or [charger insertion](omnitactune/charger/README.md).

## Code

```
omnitactune/
  env.py           insertion in HydroShear: episodes, cameras, marker displacements
  networks.py      tactile encoder, residual actor, twin critic
  replay.py  geometry.py  video.py
  peg/             task 1: diffusion policy, flow from the simulator, reward, residual
  charger/         task 2: flow policy, pi0.5, flow generator, reward, residual
scripts/           peg/ and charger/: demonstrations, base policies, train, evaluate, videos
configs/           peg/ and charger/
```

## License and citation

MIT. HydroShear, Isaac Gym, Im2Flow2Act, Stable Diffusion, openpi and Gemma have their own licenses. If you use this code, please cite OmniTacTune and HydroShear:

```bibtex
@misc{yu2026omnitactunepolicyagnosticrealworldrl,
  title         = {OmniTacTune: Policy-Agnostic Real-World RL for Tactile Residual Adaptation of Visual Policies},
  author        = {Kelin Yu and Haode Zhang and Harish Ravichandar and Yunhai Han and Ruohan Gao},
  year          = {2026},
  eprint        = {2607.03723},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2607.03723},
}

@misc{danglee2026hydroshear,
  title         = {HydroShear: Hydroelastic Shear Simulation for Tactile Sim-to-Real Reinforcement Learning},
  author        = {An Dang and Jayjun Lee and Mustafa Mukadam and X. Alice Wu and Bernadette Bucher and Manikantan Nambi and Nima Fazeli},
  year          = {2026},
  eprint        = {2603.00446},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2603.00446},
}
```
