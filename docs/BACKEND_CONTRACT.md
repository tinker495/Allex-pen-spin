# ALLEX backend contract

[Training and comparison recipes](../README.md) share one task definition across Gymnasium (CPU MuJoCo), mjlab (MuJoCo Warp) and Isaac Lab (Newton or PhysX). Use the [task map](../src/allex_pen_spin/training/tasks.py) to resolve logical names and [AllexEnvAdapter](../src/allex_pen_spin/training/env_adapter.py) to construct the selected backend.

## Registration and options

The `jaxbl.env_plugins` entry point in [pyproject.toml](../pyproject.toml) calls [register_all](../src/allex_pen_spin/registration.py). The adapter can register tasks directly. Registration is idempotent and imports only the selected backend. Isaac registration installs factories without starting Kit.

| Logical task | ID with `{backend}` substituted | Motion or command |
| --- | --- | --- |
| `mimic` | `AllexPenSpin-MultiAxis-{backend}-v0` | 12 curated clips, or the synthetic teacher selection |
| `mimic_base` | `AllexPenSpin-{backend}-v0` | 10 original retargeted clips |
| `blind` | `AllexPenSpin-Blind-{backend}-v0` | One tilted 3D command per episode |
| `blind_cradle_hub` | `AllexPenSpin-BlindCradleHub-{backend}-v0` | Palm-normal spins, reversals and holds |

Substitute `Gym`, `Mjlab`, `IsaacLab-Newton` or `IsaacLab-PhysX`. Each task also has a `-Play-v0` form in place of `-v0`. Gym and mjlab each add a base `-Linear-v0` task for coupling comparisons. That gives nine IDs in each MuJoCo registry and eight per Isaac engine. The recipe backend `gym` aliases `gymnasium`. Logical `isaaclab` tasks select Newton. Use an explicit `env` ID for PhysX.

```python
from allex_pen_spin.training import AllexEnvAdapter, resolve_task_env_id
from allex_pen_spin.training.tasks import with_env_kwargs

task = resolve_task_env_id("blind_cradle_hub", "gym")
env_id = with_env_kwargs(task, {"dr_spec": "geared_low_grip"})
adapter = AllexEnvAdapter(env_id, backend="gym", device="cpu", jax_arrays=False)
```

The resolved ID carries JSON options after `?` for logging and reconstruction. The adapter splits the ID before registry lookup. Pass options directly as keywords when using `gym.make` without the adapter.

- Mimic accepts `clip_names`, `clip_dir`, `start_states`, `fixed_clip` and `fixed_start_frame`. The [motion loader](../src/allex_pen_spin/backends/gym_env/resources.py) validates the library before selecting clips. Match each recorded start to its source motion.
- Blind recipes use `env_kwargs.dr_spec` to select `nominal`, `allex_low_grip`, `geared_low_grip` or `geared_nominal`. [The physics specification](../src/allex_pen_spin/core/dr_spec.py) gives exact bounds. All four conditions have zero encoder bias, no disturbance pulses and no pen disappearance. Training still samples grasps, commands and observation noise.
- The [reactive task table](../src/allex_pen_spin/backends/gym_env/reactive_tasks.py) preserves each task's grasp pool and commands during a hardware change. Cradle-Hub samples the ready pose with probability 0.15 and synthetic hold with probability 0.10. Eight synthetic spin clips share the rest. Play starts ready without sensor noise or pose jitter. Blind Play fixes the command. Cradle-Hub Play retains the switching schedule.

## Observation and action layout

| Task | Actor | Critic | Action |
| --- | ---: | ---: | ---: |
| [Mimic](../src/allex_pen_spin/core/task_spec.py) | 187 | 340 | 15 |
| [Blind](../src/allex_pen_spin/core/blind_spec.py) | 801 | 294 | 15 |

Gym and mjlab use `actor` and `critic` groups. Isaac uses `policy` and `critic`. The adapter maps these to `actor_obs` and `critic_obs`. Recipes keep `share_actor_obs: false`. A batch adds the worker dimension first. The 96 hardware values and six external-wrench slots remain in the privileged layout. The Blind vanished flag stays zero under the four fixed conditions.

Blind uses 12 taps from a 32-step joint history, each with 60 features, plus 81 current features. DAgger's auxiliary head predicts 23 training targets from pen position, pen axis, 16 link contacts and a grasp score. Export discards that head. A change in feature order, scaling or history breaks checkpoint and replay compatibility even when the widths match.

Use the 15 active targets in [ACTIVE_JOINT_NAMES](../src/allex_pen_spin/core/allex_hand.py) order. Map all 20 joint states by name. The five passive followers have no action channels. MJCF defaults to quartic coupling. The URDF and USD use linear followers. For cross-engine comparisons use linear coupling and verify follower signs and joint order.

## Timing, frames and resets

One control step lasts 20 ms and contains ten 2 ms physics steps. Mimic presents frames `k` and `k+1`, commands the next frame with a residual, and scores the resulting state against `k+1`. A failure takes precedence over clip completion or timeout. See [reward ceilings](REWARD_CEILINGS.md).

Positions and angular velocities use the `R_Palm_Link` frame. Positive X is the palm normal, negative Z points along the fingers, and negative Y points toward the thumb. The core uses `wxyz` quaternions. Convert Isaac's `xyzw` at the interface. The uniform pen has interchangeable ends. Match the nearest axis sign for tracking error and count turns from the raw axis.

Keep termination and truncation separate. Store the terminal successor for replay before resetting a finished row. A partial reset must preserve the other rows' motion phases, motor state, observation histories, commands and model parameters. Filter pen contacts separately from hand self-contact. Check the order and frame of the sensor data before aggregating forces. Net force per body and a sum of contact magnitudes are different measurements.

## Backend-specific behavior

**Gymnasium.** The single environment and vector wrapper use the same observation mapping. The adapter forwards options into `gym.make`. The reset path applies the chosen hand parameters, updates MuJoCo's derived quantities and restores the relevant model state. Only the single-worker path supports shared evaluation with state restoration.

**mjlab.** The adapter loads the registered config, then rebuilds a reactive config when hardware options change. Fixed non-nominal values still require [ModelRandomizer](../src/allex_pen_spin/backends/mjlab_env/reactive_randomization.py) to write the selected rows at reset. The model reset remains active with pen events disabled. Training captures terminal observations before resetting done rows. Shared evaluation restores simulator state, commands, model fields and random generators. Torch and JAX must use the same device for DLPack exchange.

**Isaac Lab.** Use an Isaac Lab 3.0-compatible environment with Isaac Sim, the desired Newton or PhysX packages and the editable project dependencies. Build the local assets first. In the configured Isaac interpreter run the following from the project root.

```bash
python -m allex_pen_spin.backends.isaaclab_env.usd_builder
python scripts/eval_isaaclab_zeroshot.py --engine both --no-video \
  --task AllexPenSpin-MultiAxis-IsaacLab-Newton-v0 --checkpoint runs/mimic
```

The evaluator launches one process per engine. Mimic evaluation uses the chosen variant in Play mode. The training adapter expects a running Isaac application, at least two workers and independent evaluation environments. It applies the hardware override to the spin command after parsing the config. [Isaac model writes](../src/allex_pen_spin/backends/isaaclab_env/spin_dr.py) differ by engine. PhysX cannot resize a cooked cylinder or change its torsional patch at runtime. The hand comparison leaves the pen geometry fixed.

Isaac captures the terminal state through `_reset_idx`. Keep observation functions stateless because terminal capture can read them twice. Maintain histories in the command term. Before reporting live parity, verify drives and filtered contacts, trigger a timeout in one row and compare the others with uninterrupted rollouts. CPU registration and option checks alone do not exercise Isaac dynamics.
