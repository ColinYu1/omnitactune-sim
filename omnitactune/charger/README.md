# Charger insertion

A two-prong wall charger goes into the middle outlet of a power strip. The strip is fixed; the hand starts up to 5 cm and 10° away, and
the charger sits slightly differently in the gripper each time. The prongs have 0.25 mm of play per side left to right and 1.5 mm front to
back, so the base policies usually touch down next to the slots. Installation and the method are in the [main README](../../README.md).

![charger insertion with flow and tactile](../../assets/charger.gif)

*Flow policy + residual, real time. Chosen because it stays in contact for long; typical successes take about 3 s. The generated
flow is a few millimetres off; the charger touches down next to the slots and slides over the strip for 6.6 s until the prongs drop in.*

| Policy | Success | Time to success |
|---|---|---|
| Flow policy alone | 40% | 3.8 s |
| Flow policy + residual, limit 0.15 (`flow_15.yaml`) | 75.8% (74.0–79.0) | 3.2 s |
| Flow policy + residual, limit 0.30 (`flow_30.yaml`) | **85.2%** (80.0–89.5) | 3.2 s |
| pi0.5 alone | 29% | 3.1 s |
| pi0.5 + residual, limit 0.15 (`pi05_15.yaml`) | 76.8% (75.0–80.0) | 3.3 s |
| pi0.5 + residual, limit 0.30 (`pi05_30.yaml`) | 83.0% (81.0–87.0) | 2.9 s |

Mean over training seeds (five for `flow_30`, three for the others; range in brackets), last checkpoint after 150k environment steps, 200
episodes per seed on start poses that were not used in training, 10 s per episode, no exploration noise.

| Success per seed | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| `flow_15` | 74.0% | 74.5% | 79.0% | | |
| `flow_30` | 80.0% | 89.5% | 84.0% | 86.0% | 86.5% |
| `pi05_15` | 80.0% | 75.5% | 75.0% | | |
| `pi05_30` | 81.0% | 87.0% | 81.0% | | |

## Setup of this task

- **Actions** are x, y, z and yaw at 20 Hz; the hand is held upright. An episode ends with success (prong tip within 3 mm of its seated
  position), after 10 s, or with a safety stop when the markers move by more than 4 px on average.
- **Demonstrations** (`demonstrator.py`): 50 scripted episodes with contact. The script aims with an error, touches down, notices from the
  stalled descent that it missed, and slides over the strip in light contact until the prongs drop in. It never lifts.
- **Flow policy** (`flow_policy.py`): MLP from object flow and proprioception to a chunk of 8 actions, as in the paper.
- **pi0.5** (`pi05/`): the official base model, LoRA-finetuned for 1000 steps on the same 50 demonstrations, front and wrist image.
- **Residual** (`agent.py`): 4D, on top of either base policy. It always sees the object flow and touch. A limit of 0.30 means at most 3 mm
  and 0.015 rad per step. Exploration noise fades out over the first 30k steps.

## Flow

Everything here is 2D points in the front camera image, as on a real robot. The camera sees the charger during the whole episode.

1. **Generated flow** (`generator.py`). [Im2Flow2Act](https://github.com/real-stanford/im2Flow2Act)'s released generator, LoRA-finetuned on
   the 50 demonstrations, predicts from the first image how 32 × 32 points on the charger will move over 32 frames. In its training targets the
   search in contact is cut out, so the flow goes straight into the outlet. It is made once per episode.
2. **Sub-goals** (`flow.py`). The charger is rigid, so each frame is replaced by its best affine map, and 30 sub-goals with 32 keypoints are
   taken from it. The next sub-goal becomes active when the keypoints are within 0.03 of the image size.
3. **Tracked points.** The simulator gives the current keypoints. We add the error of a real point tracker, 0.35 px, which is what CoTracker3
   shows on our videos.
4. **Observation**: affine motion of the charger so far, of the current sub-goal, and what is left between them.

## Reward

```
r = 0.2 · ( 0.5 · min(progress, 0.7) + 0.5 · align − 1 )        0 at the step that completes the insertion, −5 at a safety stop
```

- **`progress`** counts the sub-goals reached along the generated flow, as in the paper.
- **`align`** `= 1 − tanh(e / 2 mm)`, where `e` is the distance of the tracked keypoints to the last part of the generated flow, from 8 mm above
  the strip until seated. Without it all positions on the surface of the strip pay almost the same, although only one lets the prongs in.
- The **cap** of 0.7 keeps resting on the strip well below being inserted.

The reward builds on [GenFlowRL](https://colinyu1.github.io/genflowrl), which shapes rewards with generated object flow, and on OmniTacTune's sub-goals along it.
Both terms use the generated flow and the tracked points only, no pose from the simulator.

### What differs from the paper

- The reward has the alignment term and the cap. The residual limit goes up to 0.30 (0.15 in the paper).
- The success signal, the safety stop and the current keypoints come from the simulator (the keypoints with tracking error added).
- Tactile input is a marker MLP trained from scratch instead of a pretrained tactile encoder, without contact gate.

## Extra installation

```bash
python scripts/charger/make_assets.py            # writes the charger and the power strip into HydroShear's asset folder
```

Only for the pi0.5 base: install [openpi](https://github.com/Physical-Intelligence/openpi) (we used commit `215abfb`) and set

```bash
export OPENPI_ROOT=/path/to/openpi OPENPI_PYTHON=/path/to/openpi/.venv/bin/python
```

The official base weights (12 GB) are downloaded on first use. The simulator and pi0.5 share one 24 GB GPU.

Only to generate new flows: install [Im2Flow2Act](https://github.com/real-stanford/im2Flow2Act) with its Stable Diffusion 1.5 weights and its released
checkpoints, add `pip install peft`, and set

```bash
export IM2FLOW2ACT_ROOT=/path/to/im2Flow2Act IM2FLOW2ACT_PYTHON=/path/to/envs/im2flow2act/bin/python
```

The flows of all start poses used below are in the release (`flows.npz`), so training and evaluation do not need the generator.

## Trained policies and data

```bash
URL=https://github.com/ColinYu1/omnitactune-sim/releases/download/v1.1
wget -P data/charger $URL/flows.npz                                                          # 21 MB
wget -P checkpoints/charger $URL/flow_policy.pt $URL/flow_15_seed{0,1,2}.pt $URL/flow_30_seed{0,1,2,3,4}.pt   # 9 MB
python scripts/charger/evaluate.py --policy checkpoints/charger/flow_30_seed1.pt

wget -P checkpoints/charger $URL/pi05.npz $URL/pi05_{15,30}_seed{0,1,2}.pt                   # 1.9 GB
python scripts/charger/evaluate.py --policy checkpoints/charger/pi05_30_seed1.pt
```

`flow_generator.pt`, `demos.h5` and `val.h5` are only needed to repeat steps 1 to 4 below. The simulation is not fully deterministic, so expect
differences of a few points.

`pi05.npz` is a modified version of pi0.5, which builds on Gemma. Gemma is provided under and subject to the Gemma Terms of Use found at
ai.google.dev/gemma/terms; a copy is attached to the release.

## Usage

```bash
# 1. demonstrations, and 32 more to choose the generator checkpoint
python scripts/charger/collect_demos.py --out data/charger/demos.h5 --episodes 50 --seed 1000
python scripts/charger/collect_demos.py --out data/charger/val.h5 --episodes 32 --seed 5000

# 2. flow generator, in a new shell with the Im2Flow2Act environment (conda activate im2flow2act; IM2FLOW2ACT_ROOT set)
python scripts/charger/train_generator.py
# back in the Isaac Gym environment: the flows of all start poses
python scripts/charger/cache_flows.py

# 3. base policies
python scripts/charger/train_flow_policy.py
# in a new shell without the Isaac Gym environment (OPENPI_ROOT, OPENPI_PYTHON set)
$OPENPI_PYTHON omnitactune/charger/pi05/finetune.py

# 4. tactile residual; continues where it stopped if interrupted
python scripts/charger/train.py --config configs/charger/flow_30.yaml --out runs/charger/flow_30_seed0 --seed 0
python scripts/charger/train.py --config configs/charger/pi05_30.yaml --out runs/charger/pi05_30_seed0 --seed 0

# 5. evaluation, 200 episodes
python scripts/charger/evaluate.py --policy runs/charger/flow_30_seed0/policy.pt
python scripts/charger/evaluate.py --base_only flow

# the animation above
python scripts/charger/make_video.py --policy runs/charger/flow_30_seed0/policy.pt --longest --stride 2 --seed 90003 --out charger.gif
```
