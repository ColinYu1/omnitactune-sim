# Peg insertion

A 16 mm peg goes into a 17 mm hole, with random peg pose, hole position and grasp, in the peg task of
[HydroShear](https://github.com/MMintLab/hydroshear). Installation and the method are in the [main README](../../README.md).

![peg insertion with flow and tactile](../../assets/peg.gif)

*Base policy + residual, half speed.*

| Policy | Success | Time to success |
|---|---|---|
| Base policy alone (camera images, no touch) | 19.6% | 5.7 s |
| Residual, limit 0.15 (`configs/peg/mlp_15.yaml`) | 80.7% (76.8–84.0) | 4.2 s |
| **Residual, limit 0.30 (`configs/peg/mlp_30.yaml`)** | **91.4%** (89.2–93.0) | 3.5 s |
| HydroShear's teacher (reads the simulator state) | 99.6% | 2.0 s |

Mean of three training seeds (range in brackets), last checkpoint after 150k environment steps, 500 episodes per seed, 10 s per episode.

## Setup of this task

- **Base policy** (`base_policy.py`): a diffusion policy on wrist and front images, trained on 50 demonstrations of HydroShear's teacher.
  It predicts hand *targets*; we ask for a new chunk every 4 steps and let the critic pick one of 8 samples.
- **Residual** (`agent.py`): 6D. A limit of 0.30 means at most 3 mm and 0.015 rad per step. The corrections of one chunk add up as an
  offset of the base targets, otherwise the base policy would undo them at the next step; the offset returns to zero with each new chunk.
- **Flow**: computed from the simulated peg and hole pose, see below.

## The flow reward

![reference flow, flow observation and progress](../../assets/flow_reward.png)

*A successful episode. Top: the reference flow and the real peg. Middle: the flow observation. Bottom: the progress that is rewarded.*

The idea of OmniTacTune's reward is that the desired motion of the *object* defines progress: the further the object has
moved along its reference flow, the higher the reward, smoothly from 0 to 1. Rewards from object flow were introduced in
[GenFlowRL](https://colinyu1.github.io/genflowrl), which OmniTacTune builds on. All of it is in
[`flow.py`](flow.py).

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

(`python tests/test_peg_flow.py` prints this table; it needs neither the simulator nor a GPU.)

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

## What differs from the paper

- **The flow is privileged.** Reference flow, current keypoints and reward use the simulator's peg and hole pose. The paper
  uses a flow generator and a point tracker, which is what a real robot would need.
- **Tactile input** is a marker MLP trained from scratch instead of a pretrained tactile encoder, without contact gate.
- **Residual.** It accumulates within a chunk, and the limit goes up to 0.30 (0.15 in the paper).

## Trained policies and demonstrations

The [release](https://github.com/ColinYu1/omnitactune-sim/releases/tag/v1.0) has the base policy, all six residual policies of the table above and
the 50 demonstrations the base policy was trained on.

```bash
URL=https://github.com/ColinYu1/omnitactune-sim/releases/download/v1.0
wget -P checkpoints/peg $URL/base.pt $URL/mlp_30_seed{10,11,12}.pt $URL/mlp_15_seed{10,11,12}.pt        # 110 MB
wget -P data/peg $URL/demos.h5                                                                          # 111 MB, only to train the base policy

python scripts/peg/evaluate.py --policy checkpoints/peg/mlp_30_seed10.pt
```

| Success, 500 episodes | seed 10 | seed 11 | seed 12 |
|---|---|---|---|
| `mlp_30` | 93.0% | 89.2% | 92.0% |
| `mlp_15` | 84.0% | 81.4% | 76.8% |

The simulation is not fully deterministic, so expect differences of a few points. With these files you can skip steps 1 and 2 below.

## Usage

```bash
# 1. 50 successful demonstrations from HydroShear's teacher (images, proprioception, actions; no touch)
python scripts/peg/collect_demos.py --out data/peg/demos.h5

# 2. base policy
python scripts/peg/train_base.py --data data/peg/demos.h5 --out checkpoints/peg/base.pt

# 3. tactile residual; writes log.jsonl and policy.pt, and continues where it stopped if interrupted
python scripts/peg/train.py --config configs/peg/mlp_30.yaml --base checkpoints/peg/base.pt --out runs/peg/mlp_30_seed0 --seed 0
python scripts/peg/train.py --config configs/peg/mlp_15.yaml --base checkpoints/peg/base.pt --out runs/peg/mlp_15_seed0 --seed 0

# 4. evaluation, 500 episodes
python scripts/peg/evaluate.py --policy runs/peg/mlp_30_seed0/policy.pt
python scripts/peg/evaluate.py --base_only
python scripts/peg/evaluate.py --teacher

# the figure above
python scripts/peg/visualize_flow.py --policy runs/peg/mlp_30_seed0/policy.pt --out flow.png

# the animation
python scripts/peg/make_video.py --policy runs/peg/mlp_30_seed0/policy.pt --out peg.gif
```

The two configurations differ only in the residual limit and the matching weight of the penalty on the residual. All other
settings are in [`config.py`](config.py).

## Notes on the results

- Success is HydroShear's criterion: mean keypoint error below 4.5 mm for 0.1 s.
- All residual policies share one base policy, and only this one task was tested.
- A new base policy will differ from ours: training it again on new demonstrations gives a different success rate, and the residual depends on it.
- The evaluation uses start poses and a robot physics seed that were not used in training.
