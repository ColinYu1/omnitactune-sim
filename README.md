# OmniTacTune: Policy-Agnostic Real-World RL for Tactile Residual Adaptation of Visual Policies

**[Project page](https://colinyu1.github.io/omnitactune-site/) · [Paper](https://arxiv.org/abs/2607.03723) · [Trained policies and demonstrations](https://github.com/ColinYu1/omnitactune-sim/releases)**

[Kelin Yu](https://colinyu1.github.io/)\*, [Haode Zhang](https://haodezhang.github.io/)\*, [Harish Ravichandar](https://harishravichandar.com/), [Yunhai Han](https://y8han.github.io/), [Ruohan Gao](https://ruohangao.github.io/) (\* equal contribution). CoRL 2026.

## Abstract

Visual policies learned from human videos, teleoperation, and robot demonstrations offer scalable motion priors, but often fail in
contact-rich manipulation, where success significantly depends on local force and contact geometry. Tactile sensing provides these
complementary signals, yet tactile data remain costly to collect and hard to generalize across sensors, robots, and tasks. We introduce
OmniTacTune, a policy-agnostic real-world RL pipeline that adapts tactile feedback to pretrained visual policies through residual
correction. OmniTacTune uses a two-stage design: it first bootstraps tactile-aware learning from autonomous base-policy rollouts, then
learns a lightweight tactile residual policy through online interaction. Extensive experiments show that OmniTacTune generalizes across
diverse contact-rich tasks, visual base policies, and tactile representations. Across four real-world contact-rich tasks, it improves visual
base policies from 5-40% success to 85-100% within 40-80 minutes, demonstrating an efficient path for adapting tactile feedback to scalable
visual robot policies.

## Simulation code

**This repository is the simulation code of OmniTacTune.** It contains two contact-rich insertion tasks in the
[HydroShear](https://github.com/MMintLab/hydroshear) tactile simulator (Isaac Gym), with everything from demonstrations to trained policies.
The real-robot code is not included.

| Peg insertion | Charger insertion |
|---|---|
| ![peg](assets/peg.gif) | ![charger](assets/charger.gif) |

*Left in each video: the object flow to follow (yellow) and the path of the keypoints (blue). Right: the marker displacements of the two
fingers and the terms of the flow reward.*

In short, OmniTacTune keeps a visual policy frozen and learns a small **tactile residual** on top of it:

- **Policy-agnostic.** The residual only needs the actions of the base policy and the flow of the object, no hidden states. Here it runs on a
  diffusion policy, a flow policy and pi0.5.
- **Two stages.** Rollouts of the base policy first warm up the critic and the tactile encoder. Then the residual is trained online.
- **Reward from object flow.** The desired motion of the object defines a dense reward, an idea from
  [GenFlowRL](https://colinyu1.github.io/genflowrl). See [Reward](#reward).

## Results

The tactile residual raises the success rate by **45 to 72 points** over the frozen base policy (limit 0.30):

| Task | Base policy | Base policy alone | + residual, limit 0.15 | + residual, limit 0.30 | Teacher |
|---|---|---|---|---|---|
| [Peg insertion](omnitactune/peg/README.md) | diffusion policy | 19.6% | 80.7% (+61.1) | **91.4% (+71.8)** | 99.6% |
| [Charger insertion](omnitactune/charger/README.md) | flow policy | 40.0% | – | **85.2% (+45.2)** | – |
| [Charger insertion](omnitactune/charger/README.md) | pi0.5 | 29.0% | 76.8% (+47.8) | **83.0% (+54.0)** | – |

In brackets: gain in percentage points over the base policy alone. The teacher is HydroShear's policy that reads the simulator state and gives the
peg demonstrations, an upper reference; the charger demonstrations are scripted, there is no teacher policy.

| Time to success | Base policy alone | + residual, limit 0.15 | + residual, limit 0.30 | Teacher |
|---|---|---|---|---|
| Peg, diffusion policy | 5.7 s | 4.2 s | **3.5 s** | 2.0 s |
| Charger, flow policy | 3.8 s | – | **3.2 s** | – |
| Charger, pi0.5 | 3.1 s | 3.3 s | **2.9 s** | – |

All on start poses that were not used in training, 10 s per episode, last checkpoint after 150k environment steps. With residual: mean over
three training seeds, five for the flow policy; 500 episodes per seed for the peg, 200 for the charger. The time counts successful episodes only.
Results per seed are in the README of each task.

## Tasks

| | Peg insertion | Charger insertion |
|---|---|---|
| Object | 16 mm peg, 17 mm hole | two-prong wall charger, power strip; 0.25 mm of play per side |
| What varies | peg pose, hole position, grasp | hand position (up to 5 cm) and yaw (up to 10°), grasp |
| Actions, 20 Hz | 6D hand motion | x, y, z, yaw |
| Base policy | diffusion policy on wrist + front image | flow policy, or pi0.5 on wrist + front image |
| Demonstrations | 50, from HydroShear's teacher | 50, scripted, searching in contact |
| Object flow | computed from the simulated peg and hole pose | predicted from the first image by a finetuned Im2Flow2Act generator |
| Flow reward uses | 3D keypoints from the simulator | 2D points in the image, with tracking error |
| Details | [peg/README.md](omnitactune/peg/README.md) | [charger/README.md](omnitactune/charger/README.md) |

## Method

```
 images / flow ───────────────────► base policy (frozen) ──► a_base ────────────┐
                                        │ action chunk                          ▼
 object flow, proprioception ───────────┼──► residual actor (SAC) ──► limit · a_res ──►  a = a_base + limit · a_res ──► robot, 20 Hz
 marker displacement ──► MLP ───────────┘
```

**Base policy.** Trained on 50 demonstrations, asked for a new action chunk every 4 steps, and frozen from here on.

**Tactile encoder.** HydroShear simulates the shear marker displacements of both fingers (2 × 9 × 7 arrows). The current and the previous
frame go through a small MLP to a 32-D latent, trained by the critic loss plus a reconstruction loss.

**Residual actor.** It sees proprioception, object flow, the tactile latent and the base action chunk, and outputs a correction in [-1, 1].
The correction is multiplied by the residual limit, 0.15 or 0.30 of the action range; 0.30 is at most 3 mm per step.

### Reward

Rewarding the motion of the *object* along a generated flow comes from [GenFlowRL](https://colinyu1.github.io/genflowrl) (ICCV 2025), which
matches the executed object flow to the generated one. OmniTacTune builds on it and tracks sub-goals along the flow. This repository follows
the same idea: the flow gives a dense progress `p` between 0 and 1, and every step pays

```
r = 0.2 · (p − 1)          and 0 at the step that completes the insertion
```

- `p` combines a coarse term, how far the object has come along the flow, and a fine term, how well it is aligned with the last part of the flow.
  The fine term is our addition: on the surface around the hole the coarse term hardly changes, although only one place lets the object in.
- An episode ends with success, so finishing early is worth as much as staying at `p = 1` for ever, and hovering next to the hole does not pay.

The charger task also pays −5 for a safety stop. The exact terms differ between the tasks: [peg](omnitactune/peg/README.md#the-flow-reward), [charger](omnitactune/charger/README.md#reward).

### Training

1. **Warm-up.** 30 episodes of the base policy alone, failures included, fill the replay buffer and train the critic and the tactile encoder.
2. **Online RL.** The residual limit is ramped up over 10 episodes. Actor, critic and tactile encoder are trained with SAC for 150k environment
   steps. A penalty keeps the residual small where the critic sees no gain.

### What differs from the paper

- Everything is simulated. The success signal comes from the simulator, not from an operator.
- The tactile input is a marker MLP trained from scratch, instead of a pretrained tactile encoder with ControlTac augmentation.
- The residual limit goes up to 0.30 (0.15 in the paper), and the flow reward has the alignment term.
- The peg task computes its flow from the simulator state. The charger task uses a generated flow, as in the paper.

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

## Quick start

Test our trained policies. Downloads are 95 MB for the peg and 23 MB for the charger with the flow policy.

```bash
# peg insertion
URL=https://github.com/ColinYu1/omnitactune-sim/releases/download/v1.0
wget -P checkpoints/peg $URL/base.pt $URL/mlp_30_seed10.pt
python scripts/peg/evaluate.py --policy checkpoints/peg/mlp_30_seed10.pt

# charger insertion, flow policy
URL=https://github.com/ColinYu1/omnitactune-sim/releases/download/v1.1
python scripts/charger/make_assets.py            # writes the charger and the power strip into HydroShear's asset folder
wget -P data/charger $URL/flows.npz
wget -P checkpoints/charger $URL/flow_policy.pt $URL/flow_30_seed1.pt
python scripts/charger/evaluate.py --policy checkpoints/charger/flow_30_seed1.pt
```

Train a residual on the released base policies:

```bash
python scripts/peg/train.py --config configs/peg/mlp_30.yaml --base checkpoints/peg/base.pt --out runs/peg/mlp_30_seed0 --seed 0
python scripts/charger/train.py --config configs/charger/flow_30.yaml --out runs/charger/flow_30_seed0 --seed 0
```

Demonstrations, base policies, the flow generator, pi0.5 and videos are covered step by step in the READMEs of the
[peg](omnitactune/peg/README.md) and the [charger](omnitactune/charger/README.md).

## Downloads

| Release | Content |
|---|---|
| [v1.0](https://github.com/ColinYu1/omnitactune-sim/releases/tag/v1.0) | peg: base policy, six residuals, 50 demonstrations |
| [v1.1](https://github.com/ColinYu1/omnitactune-sim/releases/tag/v1.1) | charger: flow policy with five residuals, pi0.5 with six residuals, flow generator, generated flows, 50 demonstrations |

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

## Acknowledgements

- [HydroShear](https://github.com/MMintLab/hydroshear): the tactile simulation, the peg task and the teacher that gives the peg demonstrations.
- [GenFlowRL](https://colinyu1.github.io/genflowrl): the flow-derived reward that ours builds on.
- [Im2Flow2Act](https://github.com/real-stanford/im2Flow2Act): the flow generator we finetune.
- [openpi](https://github.com/Physical-Intelligence/openpi): pi0.5.

## License

MIT. HydroShear, Isaac Gym, Im2Flow2Act, Stable Diffusion, openpi and Gemma have their own licenses.

## Citation

If you use this code, please cite OmniTacTune, GenFlowRL for the flow reward, and HydroShear for the simulation:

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

@inproceedings{yu2025genflowrl,
  title     = {GenFlowRL: Shaping Rewards with Generative Object-Centric Flow in Visual Reinforcement Learning},
  author    = {Kelin Yu and Sheng Zhang and Harshit Soora and Furong Huang and Heng Huang and Pratap Tokekar and Ruohan Gao},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {13183--13192},
  year      = {2025},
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
