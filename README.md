# OmniTacTune in simulation: tactile residual RL for peg insertion

**[Project page](https://colinyu1.github.io/omnitactune-site/) · [Paper](https://arxiv.org/abs/2607.03723) · [Trained policies and demonstrations (download)](https://github.com/ColinYu1/omnitactune-sim/releases/tag/v1.0)**

[Kelin Yu](https://colinyu1.github.io/)\*, [Haode Zhang](https://haodezhang.github.io/)\*, [Harish Ravichandar](https://harishravichandar.com/), [Yunhai Han](https://y8han.github.io/), [Ruohan Gao](https://ruohangao.github.io/) (\* equal contribution). CoRL 2026.

A visual base policy brings the peg to the hole but rarely gets it in. This repository freezes that policy and learns a
small **tactile residual** on top of it with online RL. It is a simulation version of OmniTacTune, not the code of the
real-robot experiments in the paper; [the differences](#what-differs-from-the-paper) are listed below. The task is peg insertion in the
[HydroShear](https://github.com/MMintLab/hydroshear) tactile simulator (Isaac Gym): a 16 mm peg, a 17 mm hole, random
peg pose, hole position and grasp.

| Policy | Success | Time to success |
|---|---|---|
| Base policy alone (camera images, no touch) | 19.6% | 5.7 s |
| Residual, limit 0.15 (`configs/mlp_15.yaml`) | 80.7% (76.8–84.0) | 4.2 s |
| **Residual, limit 0.30 (`configs/mlp_30.yaml`)** | **91.4%** (89.2–93.0) | 3.5 s |
| HydroShear's teacher (reads the simulator state) | 99.6% | 2.0 s |

Mean of three training seeds (range in brackets), last checkpoint after 150k environment steps, 500 episodes per seed, 10 s per episode.

## How it works

```
 wrist + front image ──► base diffusion policy (frozen) ──► a_base ─────────────┐
                              │ chunk of hand targets                           ▼
 object flow ─────────────────┼──► residual actor (SAC) ──► limit · a_res ──►  a = a_base + limit · a_res ──► robot, 20 Hz
 marker displacement ──► MLP ─┘
```

1. **Base policy** (`base_policy.py`). A diffusion policy trained on 50 demonstrations. It predicts hand *targets*; we ask
   it for a new chunk every 4 steps. It is frozen from here on.
2. **Tactile encoder** (`networks.py`). The shear marker displacements of both fingers (2 × 9 × 7 arrows), current and
   previous frame, go through a small MLP to a 32-D latent. It is trained by the critic loss plus a reconstruction loss.
3. **Residual actor** (`agent.py`). Sees proprioception, object flow, the tactile latent and the base action chunk, and
   outputs a correction in [-1, 1]⁶. It is multiplied by the residual limit: 0.30 means at most 3 mm and 0.015 rad per
   step. The corrections of one chunk add up as an offset of the base targets, otherwise the base policy would undo them
   at the next step; the offset returns to zero with each new chunk.
4. **Training** (`scripts/train.py`). 30 episodes of the base policy alone warm up the critic and the tactile encoder. Then
   the residual limit is ramped up over 10 episodes, and actor, critic and encoder are trained with SAC, one update per
   environment step.

## The flow reward

![reference flow, flow observation and progress](assets/flow_reward.png)

*A successful episode. Top: the reference flow and the real peg. Middle: the flow observation. Bottom: the progress that is rewarded.*

The idea of OmniTacTune's reward is that the desired motion of the *object* defines progress: the further the object has
moved along its reference flow, the higher the reward, smoothly from 0 to 1. All of it is in
[`omnitactune/flow.py`](omnitactune/flow.py).

**Step 1: reference flow** (`reference_trajectory`). On the real robot the flow comes from a video-conditioned generator.
Here it is computed once per episode from the start pose of the peg and the hole position, as 30 peg poses:

- poses 1–18: the peg moves in a straight line to 8 mm above the hole and turns upright;
- poses 19–30: straight down to the bottom of the hole.

32 keypoints on the peg surface (4 rings of 8) are carried along, which gives a trajectory of shape 30 × 32 × 3.

**Step 2: flow observation** (`ObjectFlow.update`). At each step we take the trajectory pose nearest to the peg and use the
one two poses ahead as the sub-goal; it never moves backwards. The policy sees, projected into the front camera as
(u, v, depth), where the 32 keypoints are and the arrow from each of them to its place in the sub-goal, plus a magnified
copy of the arrows for the peg axis. The sub-goal is used for this observation only, not for the reward.

**Step 3: progress** (`FlowReward`). With the current keypoints we compute

```
p = 1 − 0.5 · path − 0.5 · align          p ∈ [0, 1]

path  = min over poses l of ( 1.5 · dist(peg, pose l) + length of the path from l to the end ) / 0.35 m,   at most 1
align = tanh( e / 4 mm ),   e = mean distance of the peg axis to the insertion segment (8 mm above the hole → bottom)
```

`dist` is the mean distance over the 32 keypoints, and the insertion part counts three times in the length of the path.
The two terms do different jobs:

- **`path` is the coarse term.** It says how far the peg still has to go and has a slope almost everywhere, so it leads the
  peg to the hole. Close to the hole the cheapest way is always the last pose itself, so it is simply 1.5 × the
  distance to the final pose. Two millimetres of misalignment hardly change it.
- **`align` is the fine term.** The hole has 0.5 mm of play on each side, so millimetres decide between sliding in and
  standing on the rim. `align` is about 1 far away and drops steeply over the last few millimetres. It uses the peg
  axis (the mean of each ring), because turning the round peg about its own axis does not matter.

| Peg pose | path | align | progress p | reward |
|---|---|---|---|---|
| 20 cm above the bottom of the hole | 0.86 | 1.00 | 0.07 | −0.186 |
| on the rim, 2 mm off centre | 0.12 | 0.46 | 0.71 | −0.058 |
| on the rim, centred | 0.12 | 0.00 | 0.94 | −0.012 |
| half way in | 0.06 | 0.00 | 0.97 | −0.006 |
| at the bottom | 0.00 | 0.00 | 1.00 | 0 |

(`python tests/test_flow.py` prints this table; it needs neither the simulator nor a GPU.)

**Step 4: from progress to reward** (`reward`). Every step is paid

```
r = 0.2 · (p − 1)          and p = 1 at the step that completes the insertion
```

Why `p − 1` and not `p`? An episode ends when the peg is in. If every step paid `p ≥ 0`, ending would throw away all future
reward, and the policy could earn more by hovering next to the hole at p = 0.9. With `p − 1` each step before success costs
something and success stops the cost: the finished episode is worth as much as staying at p = 1 for ever. There is no
separate success bonus. Only success is terminal for the critic; at the time limit it bootstraps as usual. The factor 0.2
just scales the critic's targets.

It is the *level* of p that is paid, not its change from one step to the next. So the policy is rewarded for getting to
the hole fast and for being well aligned at every moment.

### What differs from the paper

- **The flow is privileged.** Reference flow, current keypoints and reward use the simulator's peg and hole pose. The paper
  uses a flow generator and a point tracker, which is what a real robot would need.
- **Tactile input** is a marker MLP trained from scratch instead of a pretrained tactile encoder, without contact gate.
- **Residual.** It accumulates within a chunk, and the limit goes up to 0.30 (0.15 in the paper).

## Installation

1. Install [HydroShear](https://github.com/MMintLab/hydroshear) with its Isaac Gym environment (Python 3.8) and download its `quickstart_ckpt`. We tested with commit `f815b82`.
2. In the same environment:

```bash
git clone https://github.com/ColinYu1/omnitactune-sim.git && cd omnitactune-sim
pip install -r requirements.txt
export HYDROSHEAR_CKPT=/path/to/quickstart_ckpt        # default: checkpoints/quickstart_ckpt
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
```

One GPU is enough. Training the residual uses about 4 GB of GPU memory and took 3 to 3.5 hours on an RTX A4000 or A5000. The
first run computes signed distance fields for the tactile model and caches them in `~/.cache/omnitactune_sim`.

## Trained policies and demonstrations

The [release](https://github.com/ColinYu1/omnitactune-sim/releases/tag/v1.0) has the base policy, all six residual policies of the table above and
the 50 demonstrations the base policy was trained on.

```bash
URL=https://github.com/ColinYu1/omnitactune-sim/releases/download/v1.0
wget -P checkpoints $URL/base.pt $URL/mlp_30_seed{10,11,12}.pt $URL/mlp_15_seed{10,11,12}.pt        # 110 MB
wget -P data $URL/demos.h5                                                                          # 111 MB, only to train the base policy

python scripts/evaluate.py --policy checkpoints/mlp_30_seed10.pt
```

| Success, 500 episodes | seed 10 | seed 11 | seed 12 |
|---|---|---|---|
| `mlp_30` | 93.0% | 89.2% | 92.0% |
| `mlp_15` | 84.0% | 81.4% | 76.8% |

The simulation is not fully deterministic, so expect differences of a few points. With these files you can skip steps 1 and 2 below.

## Usage

```bash
# 1. 50 successful demonstrations from HydroShear's teacher (images, proprioception, actions; no touch)
python scripts/collect_demos.py --out data/demos.h5

# 2. base policy
python scripts/train_base.py --data data/demos.h5 --out checkpoints/base.pt

# 3. tactile residual; writes log.jsonl and policy.pt, and continues where it stopped if interrupted
python scripts/train.py --config configs/mlp_30.yaml --base checkpoints/base.pt --out runs/mlp_30_seed0 --seed 0
python scripts/train.py --config configs/mlp_15.yaml --base checkpoints/base.pt --out runs/mlp_15_seed0 --seed 0

# 4. evaluation, 500 episodes
python scripts/evaluate.py --policy runs/mlp_30_seed0/policy.pt
python scripts/evaluate.py --base_only
python scripts/evaluate.py --teacher

# the figure above
python scripts/visualize_flow.py --policy runs/mlp_30_seed0/policy.pt --out flow.png
```

The two configurations differ only in the residual limit and the matching weight of the penalty on the residual. All other
settings are in [`omnitactune/config.py`](omnitactune/config.py).

```
omnitactune/
  flow.py          reference flow, flow observation, flow reward
  agent.py         residual policy: observation, action, SAC update
  rollout.py       one batch of episodes: base chunk + residual, reward, evaluation
  env.py           peg insertion in HydroShear, cameras, marker displacements, teacher
  base_policy.py   diffusion policy
  networks.py      tactile encoder, actor, critic
  replay.py  config.py  geometry.py
scripts/           collect_demos, train_base, train, evaluate, visualize_flow
configs/           mlp_15.yaml, mlp_30.yaml
```

## Notes on the results

- Success is HydroShear's criterion: mean keypoint error below 4.5 mm for 0.1 s.
- All residual policies share one base policy, and only this one task was tested.
- A new base policy will differ from ours: training it again on new demonstrations gives a different success rate, and the residual depends on it.
- The evaluation uses start poses and a robot physics seed that were not used in training.

## License and citation

MIT. HydroShear and Isaac Gym have their own licenses. If you use this code, please cite OmniTacTune and HydroShear:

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
