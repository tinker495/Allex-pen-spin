# ALLEX pen spinning

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](pyproject.toml)
[![Backends: MuJoCo, mjlab, Isaac Lab](https://img.shields.io/badge/Backends-MuJoCo%20%C2%B7%20mjlab%20%C2%B7%20Isaac%20Lab-555555.svg)](docs/BACKEND_CONTRACT.md)
[![Control: 100% Blind Proprioception](https://img.shields.io/badge/Control-100%25%20Blind%20Proprioception-00856A.svg)](#method)

This repository trains a simulated ALLEX right hand to spin a pen in both directions, hold it, and reverse through a stable grasp. The final policy is blind. It acts on joint sensing, hand kinematics, gravity, its own action history and a requested angular velocity. It receives no camera image, touch signal, pen pose or reference clip. A privileged teacher that sees the pen is used only during training.

![ALLEX 100% blind pen-spinning showcase: 3-way benchmark and -6 to +6 rad/s velocity ramp](docs/figures/allex_pen_spin_showcase.gif)

*Showcase preview (~3× speed): Chapter 1 compares the privileged Mimic teacher, converged Blind DAgger and Blind RLPD on the same 30 s bidirectional sweep; Chapter 2 ramps Blind RLPD continuously from −6.0 to +6.0 rad/s under sensor noise. Full 1080p MP4 is written locally to `docs/videos/allex_pen_spin_showcase.mp4`.*

**Highlights**

- **30-second bidirectional sweep:** the blind policy completes 20 of 20 noisy runs and averages +9.71 of 9.86 commanded net revolutions. Its privileged teacher completes 19 of 20 and averages +8.85.
- **Beyond the training range:** it completes 5 of 5 noisy runs of a continuous −6 to +6 rad/s ramp, 33% past the ±4.5 rad/s training limit. The one noise-free run drops the pen at the start.
- **Backdrivable vs. geared hand:** at the same low gains, the ALLEX hand completes 2.5 times as many net turns as a simulated geared hand and yields 3.9 times as much to a push on the pen.

All results are simulated. Evaluations run in CPU MuJoCo. Trained checkpoints and videos are not included in the repository.

**Contents:** [Results](#results) · [Method](#method) · [Setup](#setup) · [Training](#training) · [Evaluation and tests](#evaluation-rendering-and-tests) · [Documentation](#documentation) · [License](#license-and-attribution)

## Results

Spin is measured about the palm normal. Positive commands are counterclockwise (CCW) and negative commands are clockwise (CW). One control step lasts 20 ms. Noisy runs use the training sensor noise.

### Teacher, Blind DAgger and Blind RLPD

Three converged policies run the same 30-second sweep (1,500 control steps): five synthetic spins alternating CW and CCW, with a hold between them. The full sweep commands 9.86 net revolutions, counted in the commanded direction. Clean is one noise-free run. Noisy is 20 seeds.

| Policy | Command mode | Clean steps | Clean net spin | Noisy completion | Noisy median survival | Noisy mean net spin |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Mimic teacher** (privileged) | Reference | 1500/1500 (30.0 s) | +8.93 rev | 95% (19/20) | 30.0 s | +8.85 rev |
| **Blind DAgger** (60 iterations) | Timed | 1278/1500 (25.6 s) | +7.41 rev | 10% (2/20) | 8.0 s | +3.26 rev |
| | Gated | 439/1500 (8.8 s) | +2.96 rev | 0% (0/20) | 7.9 s | +2.49 rev |
| **Blind RLPD** (FlashSAC + RLPD) | Timed | 1500/1500 (30.0 s) | **+9.73 rev** | **100% (20/20)** | 30.0 s | **+9.71 rev** |
| | Gated | 1500/1500 (30.0 s) | **+9.73 rev** | **100% (20/20)** | 30.0 s | **+9.72 rev** |

*Timed* changes the command exactly on schedule. *Gated* is the live task: a new spin waits until a joint-based check verifies the hold.

![Clean and noisy survival and net spin for the three policies in timed mode](docs/figures/pure_synth_3way_comparison.png)

Blind RLPD completes every run and turns the pen further than the teacher. Blind DAgger follows the first four spins without noise, then drops the pen in the fourth hold. With noise it rarely finishes. In gated mode its clean run ends early because the check does not verify the first hold in time.

<details open>
<summary><b>Video frames:</b> teacher, Blind DAgger and Blind RLPD from 3 s to 29 s (clean run, timed mode)</summary>

![Six moments of the 30-second sweep. Each shows the teacher, Blind DAgger and Blind RLPD side by side. Blind DAgger drops the pen at 25.6 s](docs/figures/pure_synth_3way_filmstrip.png)

</details>

**How to read this comparison**

- **The policies are not one training chain.** The DAgger policy was distilled from the teacher shown here. The RLPD policy is a selected snapshot that started from an earlier DAgger actor and its replay. The gap between them is not a measured gain from RLPD alone.
- **Two policies differ from the supplied recipes.** This teacher trained on 9 clips plus 24 Cradle-Hub chains, and this DAgger policy used 60 iterations (12.3M labels). The recipes use 9 clips and 25 iterations. Cradle-Hub chains are reference motions that link spins through a shared hold.
- **Test conditions are not identical.** The spin order was chosen so that the teacher completes the clean sweep. The teacher also ends when the pen strays from its reference, while the students end only when they lose the pen. Noisy student runs add up to 1 mm and 0.02 rad of initial pen displacement.

The [compact results](docs/results/pure_synth_3way_comparison.json) hold the command timeline, per-seed survival, end reasons and the checkpoints used. To run the same sweep on your own checkpoints:

```bash
MUJOCO_GL=egl python scripts/render_3way_pure_synth.py \
  --mimic runs/synth_mimic --dagger runs/blind_dagger/last --rlpd runs/blind_rlpd \
  --noise-seeds 20 --output-dir docs/videos/sweep_30s
```

This writes the videos and a full metrics JSON to `docs/videos/sweep_30s/`.

### Velocity ramp beyond the training range

The same Blind RLPD policy follows one continuous command from −6.0 to +6.0 rad/s over 30 seconds. Training sampled holds and speeds from 0.5 to 4.5 rad/s, so the first and last 3.75 seconds lie outside that range.

| Noisy runs | Result |
| --- | ---: |
| Completed 30 s (1,500 steps) | **5/5** |
| Lowest measured speed, range over seeds | −6.35 to −6.67 rad/s |
| Highest measured speed, range over seeds | +6.14 to +6.31 rad/s |
| Lowest cumulative spin, range over seeds | −6.71 to −6.78 rev (ideal −7.16) |
| Final cumulative spin, range over seeds | −0.44 to −0.47 rev (ideal 0) |
| Mean motor torque load, range over seeds | 11.5% to 12.2% of joint limits |

Measured speeds are smoothed with an exponential moving average. In the recorded run (seed 0), speed spans −6.67 to +6.31 rad/s, cumulative spin bottoms out at −6.73 revolutions (94% of ideal), the pen travels 13.76 revolutions in total, and mean torque load is 12.0%.

![Commanded and measured pen speed and cumulative spin for five noisy ramp runs](docs/figures/blind_rlpd_ood_ramp_m6_to_p6.png)

The pen passes through the reversal at 15 s without a drop. Tracking is closest inside the training range. Outside it the speed oscillates, most strongly near +6 rad/s, where it briefly changes sign.

<details open>
<summary><b>Video frames:</b> velocity ramp from 2 s to 29 s (noisy run, seed 0)</summary>

![Six moments of the velocity ramp with the hand, command and measured speed, cumulative spin and motor torque](docs/figures/blind_rlpd_ood_ramp_filmstrip.png)

</details>

**Limits of this test**

- **The noise-free run fails.** Without sensor noise or initial pen displacement, the pen drops after 1.26 s (63 of 1,500 steps). The hand launches it from rest to −12.77 rad/s, about twice the commanded speed. All five noisy runs survive the same cold start.
- **Two task rules are off.** Commands bypass the hold check, and the rule that ends an episode after 1.5 s of unfollowed spin is disabled.

```bash
JAX_PLATFORMS=cpu MUJOCO_GL=egl python scripts/render_ood_ramp.py \
  --checkpoint runs/blind_rlpd/best --min-omega -6.0 --max-omega 6.0 --duration 30 --noise-seeds 5 \
  --trace-png runs/ood_ramp/trace.png --filmstrip-png runs/ood_ramp/filmstrip.png
```

The script prints the measurements for each seed and the noise-free run. [Choose a common checkpoint](#reproduce-the-hand-comparison) first to create `runs/blind_rlpd/best`.

### Backdrivable ALLEX hand vs. geared hand

This experiment compares two hands at two gain levels. The low-grip setting uses 10% of the nominal proportional gain and 20% of the nominal derivative gain. The geared setting adds dry friction and passive damping. It models added resistance in simulation and does not represent measurements of a specific commercial gearbox. All four conditions use fixed physics.

| Hand and gains | `env_kwargs.dr_spec` | Kp × | Kv × | Dry friction × | Damping (N·m·s/rad) | Policy |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ALLEX, nominal | `nominal` | 1 | 1 | 1 | 0 | Selected Blind RLPD actor |
| Geared, nominal | `geared_nominal` | 1 | 1 | 8 | 0.08 | [blind_geared_nominal](configs/blind_geared_nominal.yaml) |
| ALLEX, low grip | `allex_low_grip` | 0.10 | 0.20 | 1 | 0 | [blind_allex_low_grip](configs/blind_allex_low_grip.yaml) |
| Geared, low grip | `geared_low_grip` | 0.10 | 0.20 | 8 | 0.08 | [blind_geared_low_grip](configs/blind_geared_low_grip.yaml) |

**Matched test.** Each policy runs on the hand it was trained for, for 20 episodes of 400 control steps (8 s) with noisy commands. Survival means reaching the time limit without a failure. A stall ends the episode when the pen stops following the command.

| Hand and gains | Survival | CCW / CW spin (rad/s) | Net turns | Reversals / episode | Drops / stalls | Contact force, mean / P95 (N) | Motor torque load, mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ALLEX, nominal | 95% (19/20) | 2.35 / 2.75 | 2.69 | 1.00 | 1 / 0 | 56.9 / 113.9 | 11.7% |
| Geared, nominal | 90% (18/20) | 2.09 / 2.29 | 2.29 | 0.85 | 2 / 0 | 61.0 / 129.4 | 13.4% |
| ALLEX, low grip | 45% (9/20) | 0.61 / 2.53 | 1.23 | 0.40 | 3 / 8 | 48.7 / 114.4 | 7.7% |
| Geared, low grip | 20% (4/20) | 0.56 / 0.97 | 0.48 | 0.20 | 1 / 15 | 26.1 / 77.1 | 10.4% |

![Survival, spin rate, contact force, motor demand and transfer for the four hands](docs/figures/backdrivability_head_to_head.png)

At nominal gains, both hands spin reliably and survival differs by one episode. At low gains, ALLEX completes 2.5 times as many net turns as the geared hand. The geared hand has lower contact force, but 15 of its 20 episodes end in a stall. Policies transfer poorly: survival on a hand other than the training hand is at most 20% over 10 episodes.

**Endurance.** Five episodes per hand, 1,000 control steps (20 s) each.

| Hand and gains | Survival | CCW / CW spin (rad/s) | Net turns |
| --- | ---: | ---: | ---: |
| ALLEX, nominal | 5/5 | 2.14 / 2.44 | 5.87 |
| Geared, nominal | 4/5 | 1.83 / 1.82 | 4.26 |
| ALLEX, low grip | 2/5 | 0.65 / 1.83 | 2.04 |
| Geared, low grip | 0/5 | 1.03 / 0.73 | 0.64 |

**Hardware bench, without a policy.** These simulated measurements show how each hand responds to small position errors and a light push on the pen. Deadband is the position error needed to overcome dry friction. Step lag is the time to reach 63.2% of a 0.5 rad step at the index knuckle. Deflection is joint motion 50 ms after a 0.5 N load is applied to the pen.

| Hand and gains | Deadband (°) | Step lag (ms) | Deflection (mrad) |
| --- | ---: | ---: | ---: |
| ALLEX, nominal | 0.06 | 32 | 0.756 |
| Geared, nominal | 0.46 | 36 | 0.211 |
| ALLEX, low grip | 0.57 | 60 | 1.091 |
| Geared, low grip | 4.55 | 98 | 0.280 |

At low gains, ALLEX yields 3.9 times as much as the geared hand under the same pen load. The 8 times larger geared deadband follows directly from the 8 times dry-friction setting.

![Training reward, episode length, spin rate and survival for the four hands](docs/figures/backdrivability_learning_curves.png)

The training curves show that CCW spin stays slow for both low-grip policies throughout their 10M steps.

**Limits of the comparison**

- **Low-grip spinning is uneven.** The low-grip policies trained online only, without demonstration replay. In the 20-episode test, ALLEX low grip turns about four times faster CW than CCW. Geared low grip is slow in both directions, and its faster direction changes in the endurance test. The cause of the asymmetry has not been isolated.
- **Low gain is not a hard force limit.** Low-grip settings reduce the torque produced per unit of position error. They keep the nominal motor torque limits and add no lower torque cap. Mean contact force for ALLEX falls by 15% from nominal, while the 95th percentile stays about the same.
- **Training histories differ.** The nominal ALLEX policy is a selected checkpoint trained with replay. The other three start from that actor and use their final checkpoint after 10M online steps.
- **The sample is small.** Each result uses one training run and a few evaluation episodes. Equal seeds alone do not establish identical command and sensor-noise sequences.

The [full report](docs/results/backdrivability_head_to_head.md) has the force, power, endurance and transfer tables. The [raw data](docs/results/backdrivability_head_to_head.json) has individual episodes.

#### Reproduce the hand comparison

**1. Choose one common checkpoint.** FlashSAC writes `params/` and `run.json` in the run directory. Periodic saves replace `params/`. It does not rank snapshots or create `best/`. For a fresh comparison, use the final Blind RLPD checkpoint for all four conditions. The following command saves that choice and stops if `best/` already exists.

```bash
mkdir runs/blind_rlpd/best && cp -R runs/blind_rlpd/params runs/blind_rlpd/run.json runs/blind_rlpd/best/
```

For a previously selected snapshot, use its `params/` and `run.json` together. The published results use snapshot 04 at about 13.3M steps, with `params/arrays.npy` SHA-256 `65f6af1496d8e9d6ca164fe6d0663a4e49afb7e6553a3b9035d1f51452950afd`. That checkpoint is external. Record the selection rule and digest for each comparison.

**2. Train the three other conditions.** Each loads only the actor from `runs/blind_rlpd/best` and trains for 10M online steps with a fresh critic, 1,000 actor warmup updates and no offline replay. The nominal ALLEX policy receives no additional training.

```bash
python scripts/train_pipeline.py --phase blind_allex_low_grip
python scripts/train_pipeline.py --phase blind_geared_low_grip
python scripts/train_pipeline.py --phase blind_geared_nominal
```

**3. Evaluate.** This runs the matched, endurance, transfer and bench tests. Pass the paths explicitly, especially when using a relocated training root.

```bash
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu python scripts/eval_backdrivability_head_to_head.py \
  --checkpoints allex_nominal=runs/blind_rlpd/best allex_low_grip=runs/blind_allex_low_grip \
    geared_low_grip=runs/blind_geared_low_grip geared_nominal=runs/blind_geared_nominal \
  --episodes 20 --steps 400 --cross-episodes 10 --seed 0 --workers 4
```

The report, JSON, plots and scripted video are written to `runs/backdrivability_head_to_head/`.

## Method

![ALLEX right hand holding the pen, from four camera views](docs/figures/allex_hand_mount_views.png)

The nominal pipeline trains a teacher, distills a blind actor with DAgger, then improves that actor with FlashSAC and replay from demonstrations (RLPD).

```mermaid
flowchart LR
  A["1. Privileged Mimic<br/>15M steps"] -->|full checkpoint| B["2. Synthetic Mimic<br/>2M steps"]
  B -->|teacher labels| C["3. Blind DAgger<br/>5.12M labels"]
  C -->|actor| D["4. Blind RLPD Stage 1<br/>10M steps, 50% replay"]
  C -.->|replay export| D
  D -->|full checkpoint| E["5. Blind RLPD Mastery<br/>20M steps, 15% replay"]
  C -.->|replay export| E
```

Blind training is asymmetric. The critic sees the full simulated state during training, and only the actor is needed to run the policy.

| Blind network | Inputs | Used at deployment |
| --- | --- | --- |
| **Actor**, 801 values | Joint position, velocity, tracking error and motor torque; action history; fingertip positions from hand kinematics; gravity; requested angular velocity | Yes |
| **Critic**, 294 values | Joint state plus pen pose and velocity, contact forces and physics parameters | No |

The policy outputs 15 joint targets at 50 Hz. The actor reads 12 samples from a 32-step joint history plus the current features. The [backend contract](docs/BACKEND_CONTRACT.md) defines the full observation layout.

## Setup

Run commands from the repository root in a Python 3.12 environment. The training code uses the `jaxbl` API from **`jax-baseline` at `exp/allex-pen-spin-features@b1ddb2ff`**. If the dependencies are already installed, verify their revisions before training.

**1. Clone the pinned dependencies.**

```bash
git clone -b exp/allex-pen-spin-features https://github.com/tinker495/jax-baseline.git ../jax-baseline
git -C ../jax-baseline checkout b1ddb2ff63c006434d24bd24837c8cb19c021380
git clone https://github.com/wirobotics-rih/allex_model.git third_party/allex_model
git -C third_party/allex_model checkout 5e120529b106902898382fbd3eb9cec3188deaa2
git clone https://github.com/unitreerobotics/unitree_dex5s_pen_spin.git third_party/unitree_dex5s_pen_spin
git -C third_party/unitree_dex5s_pen_spin checkout 3f11f6ecd60caf33df4acaa15f22f1a0933143ef
```

**2. Install the packages and build the hand model.**

```bash
python -m pip install -e ../jax-baseline -e .
python -m pip install flax optax flashbax torch tensorboard tqdm    # training
python -m pip install pillow imageio imageio-ffmpeg matplotlib      # rendering and plots
python -m pip install pytest                                        # tests
python scripts/build_assets.py
```

**3. Install the GPU simulator.** The default recipes train in mjlab. Use a JAX build matching your CUDA environment. For example, with CUDA 13:

```bash
python -m pip install 'mjlab==1.6.0' 'jax[cuda13]==0.12.2'
```

The reference environment used MuJoCo and MuJoCo Warp 3.11.0, Warp 1.15.0, Flax 0.12.12, Optax 0.2.9 and Flashbax 0.1.3. Rendering needs EGL, FFmpeg and system fonts. The [backend contract](docs/BACKEND_CONTRACT.md) covers Gymnasium, mjlab and the separate Isaac Lab environment.

> [!NOTE]
> The ALLEX meshes come from the upstream model under its own `MESHES-LICENSE`, which limits use and redistribution. Build the MJCF, URDF and optional USD locally, and keep generated assets and upstream clones out of any release.

## Training

Preview the entire chain without opening a simulator or writing outputs. A dry run validates recipe options and shows paths. It does not load checkpoints or simulate episodes.

```bash
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu python scripts/train_pipeline.py --phase all --dry-run
```

Then train all five phases:

```bash
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
python scripts/train_pipeline.py --phase all
```

| Phase and recipe | Budget | Input | Output |
| --- | ---: | --- | --- |
| 1. [mimic](configs/mimic.yaml) | 15M steps | 12 multi-axis clips and recorded starts | `runs/mimic` |
| 2. [synth_mimic](configs/synth_mimic.yaml) | 2M steps | Full `runs/mimic` checkpoint and 9 synthetic palm-normal clips | `runs/synth_mimic` |
| 3. [blind_dagger](configs/blind_dagger.yaml) | 5.12M labels | `runs/synth_mimic` teacher and 24 synthetic Cradle-Hub chains | `runs/blind_dagger`, `runs/blind_dagger/last` and `data/rlpd/blind_dagger.npz` |
| 4. [blind_rlpd](configs/blind_rlpd.yaml) | 10M steps | Actor from `runs/blind_dagger/last`, 50% offline replay | `runs/blind_rlpd_stage1` |
| 5. [blind_rlpd_mastery](configs/blind_rlpd_mastery.yaml) | 20M steps | Full `runs/blind_rlpd_stage1` checkpoint, 15% offline replay | `runs/blind_rlpd` |

- **Run one stage** with its phase name or YAML path, for example `--phase synth_mimic` or `--recipe configs/synth_mimic.yaml`. Each stage expects the previous outputs to exist.
- **Move the outputs** with `--phase all --out runs/trial`. Checkpoints then go under `runs/trial/`, and both RLPD stages read `runs/trial/rlpd/blind_dagger.npz`. Use a fresh root for repeated runs.
- **Plan for disk space.** The DAgger recipe enables overwrite and retains up to 500,000 transitions across teacher-mixing strata. Allow several GiB for the replay alone.

### Inputs and reproducibility

The repository includes the [10 original retargeted clips](data/allex_pen_spin/index.json), the [55-clip augmented library](data/allex_pen_spin_augmented/index.json), both Cradle-Hub libraries, and two archives of starting states recorded with the teachers under `data/allex_pen_spin_augmented/`. Keep `start_states.npz` and `start_states_palm_synth.npz` with their matching motion files. The loader reads the full index before selecting clips. The synthetic teacher and DAgger both use the supplied palm archive.

[Recording starts](scripts/record_start_states.py) and [building bridges](scripts/build_cradle_hub.py) are optional data-generation steps. Use `--profile palm_synth --checkpoint runs/synth_mimic` for the synthetic hub.

**Fresh training need not reproduce the published weights or scores.** The historical teacher used a different clip selection, and the synthetic teacher came from the 2M snapshot of an 8M schedule. Its recipe retains the 62,496-update learning-rate schedule. The supplied archives let training start without those original teachers. Rebuilding them or exporting new replay can also change the outcome. The current Cradle-Hub reward already omits failure and stall penalties, so use the new replay directly.

## Evaluation, rendering and tests

```bash
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu MUJOCO_GL=egl

# Blind policy: noisy episodes, speed sweep and endurance
python scripts/eval_cradle_hub.py --checkpoint runs/blind_rlpd --episodes 20 --steps 400 \
  --sweep-speeds 0.5 1.5 2.5 3.5 --endurance-steps 1000 --endurance-seeds 5 \
  --json runs/blind_rlpd/cradle_hub_eval.json

# Mimic teacher: review on the multi-axis library, then videos of the ten base clips
python scripts/review_mimic.py --checkpoint runs/mimic --title "Mimic" --out docs/videos/mimic_review
python scripts/watch_training_videos.py --run-dir runs/mimic --out-dir docs/videos/mimic --once
```

- **Use unscreened evaluation episodes for performance claims.** [Timed demonstration videos](scripts/render_3way_pure_synth.py) bypass the hold check to synchronize panels and can continue through a stall. The [hold-gate video](scripts/render_blind_hold_gate_video.py) screens seeds for survival.
- **For general 3D command grids,** [eval_multi_axis_3d.py](scripts/eval_multi_axis_3d.py) accepts `--hardware` and canonical, unseen or switching command presets.
- **For reward fractions,** see [reward ceilings](docs/REWARD_CEILINGS.md) for the difference between tracking quality and episode coverage.

Run the default CPU tests (70 tests, about 11 s on the reference machine):

```bash
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu python -m pytest -q
```

Run the full suite on CPU, with software rendering through Mesa `llvmpipe` (89 tests, about 1 min). It includes the mjlab tests. One further test is skipped unless Isaac Lab is installed.

```bash
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  python -m pytest -q -m ""
```

## Documentation

| Document | Contents |
| --- | --- |
| [Hand model measurements](docs/ALLEX_DISSECTION.md) | Friction, inertia, drive limits and joint coupling of the ALLEX hand |
| [Backend contract](docs/BACKEND_CONTRACT.md) | Task names, observations, actions, timing and frames for each simulator |
| [Reward ceilings](docs/REWARD_CEILINGS.md) | Maximum rewards and how to read reward fractions |
| [30-second sweep data](docs/results/pure_synth_3way_comparison.json) | Timeline, per-seed survival and end reasons for the three policies |
| [Hand comparison report](docs/results/backdrivability_head_to_head.md) and [raw data](docs/results/backdrivability_head_to_head.json) | All tables and individual episodes for the four hands |

## License and attribution

The code in this repository is released under the [MIT License](LICENSE). Two upstream projects keep their own terms:

- **ALLEX model** (WIRobotics): the mesh geometry is covered by the upstream `MESHES-LICENSE`, not by this repository's license. The meshes are not included here.
- **Unitree Dex5s Pen Spin:** the retargeted motions derive from this project. Its BSD 3-Clause notice is retained below.

<details>
<summary>Unitree Dex5s Pen Spin license</summary>

```text
BSD 3-Clause License

Copyright (c) 2026, Unitree Dex5s Pen Spin contributors
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

```

</details>
