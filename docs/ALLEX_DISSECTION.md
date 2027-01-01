# ALLEX right hand: what the model says about pen spinning

Measured on `third_party/allex_model/mjcf/ALLEX.xml` with MuJoCo 3.11.0 by `scripts/probe_allex.py`.
All values are in [`allex_dissection.json`](allex_dissection.json).

## Findings

1. **Friction is low.** A finger joint slips at 0.014 to 0.059 N·m, which is
   0.4 to 2.6% of its peak torque. The identified Dex5s static friction is
   0.064 to 0.255 N·m.
2. **Reflected inertia is not low.** The thumb and flexion joints reflect 1.55 to 8.08 g·m²,
   against a Dex5s median armature of 0.34 g·m². Only the ABAD joints are light
   (0.23 g·m²). High torque makes up for it.
3. **The nominal PD gains hide the backdrivability.** Pushing a joint 5 degrees off its target takes
   1.8 to 3.5 N·m. The stiffness is 20 to 40 N·m/rad, while Dex5s uses about
   1.9 N·m/rad.
4. **The simulated speed is sufficient, but the rated speed is tight.** In a 0.5 rad step the joints peak at
   8.8 to 17.2 rad/s. MuJoCo does not enforce the rated limits in the URDF, which are only
   5 to 10 rad/s. Dex5s peaks at 7.02 rad/s, which exceeds the limit of: Thumb Yaw. Our retargeted clips stay within 98% of every rated limit.
5. **The linear coupling is a good approximation.** It deviates from the quartic by at most
   7.6 degrees and 1.77 mm at a fingertip, both at full PIP flexion.
6. **The upstream coupling is far too soft in MuJoCo.** One newton on a fingertip pad bends the distal joint
   15.9 to 16.1 degrees away from its polynomial, which a mechanical linkage would not allow. MuJoCo scales the default
   constraint with the inertia of the distal link, which is about 1e-6 kg·m². The generated assets use `solref="0.004 1"`
   and `solimp="0.99 0.999 0.001"`, which reduces the error to 0.04 degrees.
7. **Gravity compensation is declared but inactive.** 14 arm joints set `actuatorgravcomp`, but
   0 bodies set `gravcomp`. The finger joints set neither.

## Consequences for the environments

- Enforce or at least log the rated joint speeds. A policy trained in plain MuJoCo can exceed them severalfold.
- Randomize joint friction and armature. Friction is small, so contact forces and inertia dominate the dynamics.
- Lower PD gains are worth testing before hardware transfer. At 20 to 40 N·m/rad, 0.01 rad of target offset already
  presses with several newtons.
- MuJoCo's dry friction creeps below the slip torque. The ABAD joints exceed 0.01 rad/s at
  0.0024 N·m although they slip at 0.0138 N·m. PhysX does not creep like this.

## Breakaway torque (N·m)

*Slip* is the torque at which the joint keeps accelerating. *Breakaway* is the smallest torque that exceeds
0.01 rad/s within 0.4 s, which includes creep. Without gravity unless noted, worse direction of the two.

| Joint | Slip | Slip / peak torque | Breakaway, actuator off | Breakaway, nominal PD | Breakaway, 0.1x PD | Breakaway, off, palm-up gravity (+ / -) | Torque for 5° at nominal PD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Thumb Yaw | 0.0389 | 2.6% | 0.0389 | 0.0532 | 0.0414 | 0.0373 / 0.0405 | 3.53 |
| Thumb CMC | 0.0589 | 1.3% | 0.0329 | 0.0520 | 0.0354 | 0.0199 / 0.0460 | 3.55 |
| Thumb MCP | 0.0185 | 0.6% | 0.0147 | 0.0236 | 0.0159 | 0.0124 / 0.0170 | 1.76 |
| Index ABAD | 0.0138 | 0.4% | 0.0024 | 0.0112 | 0.0033 | 0.0013 / 0.0034 | 1.76 |
| Index MCP | 0.0457 | 0.9% | 0.0375 | 0.0560 | 0.0400 | 0.0495 / 0.0255 | 3.54 |
| Index PIP | 0.0211 | 0.7% | 0.0147 | 0.0241 | 0.0159 | 0.0146 / 0.0147 | 1.77 |
| Middle ABAD | 0.0138 | 0.4% | 0.0024 | 0.0112 | 0.0033 | 0.0024 / 0.0024 | 1.76 |
| Middle MCP | 0.0457 | 0.9% | 0.0375 | 0.0560 | 0.0400 | 0.0495 / 0.0255 | 3.54 |
| Middle PIP | 0.0211 | 0.7% | 0.0147 | 0.0241 | 0.0159 | 0.0146 / 0.0147 | 1.77 |
| Ring ABAD | 0.0138 | 0.4% | 0.0024 | 0.0112 | 0.0033 | 0.0034 / 0.0013 | 1.76 |
| Ring MCP | 0.0457 | 0.9% | 0.0375 | 0.0560 | 0.0400 | 0.0495 / 0.0255 | 3.54 |
| Ring PIP | 0.0211 | 0.7% | 0.0147 | 0.0241 | 0.0159 | 0.0146 / 0.0147 | 1.77 |
| Little ABAD | 0.0138 | 0.4% | 0.0024 | 0.0112 | 0.0033 | 0.0044 / 0.0003 | 1.76 |
| Little MCP | 0.0457 | 0.9% | 0.0375 | 0.0560 | 0.0400 | 0.0489 / 0.0260 | 3.54 |
| Little PIP | 0.0211 | 0.7% | 0.0147 | 0.0241 | 0.0159 | 0.0146 / 0.0148 | 1.77 |

## Inertia and speed (rad/s)

Step commands at nominal gains from mid-range poses. The slower direction is listed. Inertia includes the coupled distal link.

| Joint | Inertia measured / analytic (kg m²) | Peak speed, full range | Peak speed, 0.5 rad step | Time to 7.02 rad/s (ms) | Rise 10-90%, 0.5 rad (ms) | Rated limit (URDF) | Rated / 7.02 | Peak in our clips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Thumb Yaw | 8.08e-03 / 8.08e-03 | 24.1 | 8.8 | 50 | 60 | 5 | 0.71 | 4.5 |
| Thumb CMC | 3.48e-03 / 3.48e-03 | 33.6 | 13.9 | 10 | 48 | 8 | 1.14 | 7.4 |
| Thumb MCP | 1.56e-03 / 1.56e-03 | 37.2 | 14.8 | 8 | 46 | 8 | 1.14 | 6.0 |
| Index ABAD | 2.31e-04 / 2.31e-04 | 33.8 | 17.2 | 4 | 52 | 8 | 1.14 | 2.6 |
| Index MCP | 3.97e-03 / 3.97e-03 | 36.3 | 13.9 | 10 | 46 | 8 | 1.14 | 5.7 |
| Index PIP | 1.55e-03 / 1.55e-03 | 43.1 | 14.8 | 8 | 46 | 10 | 1.42 | 2.5 |
| Middle ABAD | 2.31e-04 / 2.31e-04 | 33.8 | 17.2 | 4 | 52 | 8 | 1.14 | 2.9 |
| Middle MCP | 3.97e-03 / 3.97e-03 | 36.3 | 13.9 | 10 | 46 | 8 | 1.14 | 3.9 |
| Middle PIP | 1.55e-03 / 1.55e-03 | 43.1 | 14.8 | 8 | 46 | 10 | 1.42 | 2.0 |
| Ring ABAD | 2.31e-04 / 2.31e-04 | 33.8 | 17.2 | 4 | 52 | 8 | 1.14 | 3.9 |
| Ring MCP | 3.97e-03 / 3.97e-03 | 36.3 | 13.9 | 10 | 46 | 8 | 1.14 | 7.8 |
| Ring PIP | 1.55e-03 / 1.55e-03 | 43.1 | 14.8 | 8 | 46 | 10 | 1.42 | 5.7 |
| Little ABAD | 2.29e-04 / 2.29e-04 | 33.8 | 17.2 | 4 | 52 | 8 | 1.14 | 7.2 |
| Little MCP | 3.97e-03 / 3.97e-03 | 36.3 | 13.9 | 10 | 46 | 8 | 1.14 | 7.8 |
| Little PIP | 1.55e-03 / 1.55e-03 | 43.1 | 14.8 | 8 | 46 | 10 | 1.42 | 4.6 |

## Distal coupling

- `R_Thumb_IP_Joint` = -0.0015 q^0 + 0.6651 q^1 + 0.0186 q^2 + 0.1224 q^3 - 0.0696 q^4, with q = `R_Thumb_MCP_Joint`
- `R_Index_DIP_Joint` = -0.003849 q^0 + 0.4269 q^1 + 0.06589 q^2 + 0.136 q^3 - 0.04621 q^4, with q = `R_Index_PIP_Joint`
- The other three fingers use the index polynomial. URDF and USD use slopes of 0.7319 (thumb) and 0.6563 (fingers).

| Finger | Max linear - quartic (deg) | RMS (deg) | Max fingertip error (mm) | RMS (mm) | Violation at 1 N, upstream (deg) | Violation at 1 N, generated (deg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thumb | 1.12 at 0.46 rad | 0.71 | 0.24 | 0.15 | 16.1 | 0.04 |
| Index | 7.63 at 1.92 rad | 4.13 | 1.77 | 0.96 | 15.9 | 0.04 |
| Middle | 7.63 at 1.92 rad | 4.13 | 1.77 | 0.96 | 15.9 | 0.04 |
| Ring | 7.63 at 1.92 rad | 4.13 | 1.77 | 0.96 | 15.9 | 0.04 |
| Little | 7.63 at 1.92 rad | 4.13 | 1.77 | 0.96 | 15.9 | 0.04 |

## Joint and actuator parameters

| Joint | Range (rad) | Armature (kg m²) | Friction loss (N·m) | Damping | Torque limit (N·m) | kp / kv | Rated speed (rad/s) | actuatorgravcomp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shoulder Pitch | -3.32 to 1.75 | 5.11e-02 | 1.0000 | 0 | 120 | 5000 / 8.22 | 10 | yes |
| Shoulder Roll | -3.75 to 0.09 | 5.11e-02 | 1.0000 | 0 | 120 | 5000 / 8.22 | 10 | yes |
| Shoulder Yaw | -1.75 to 3.32 | 5.11e-02 | 1.0000 | 0 | 120 | 5000 / 8.22 | 10 | yes |
| Elbow | -2.79 to 0.09 | 2.18e-02 | 1.0000 | 0 | 100 | 2000 / 3.71 | 20 | yes |
| Wrist Yaw | -0.61 to 4.80 | 7.60e-03 | 1.0000 | 0 | 60 | 750 / 1.28 | 30 | yes |
| Wrist Roll | -0.87 to 0.87 | 1.69e-03 | 0.3000 | 0 | 20 | 600 / 2.04 | 30 | yes |
| Wrist Pitch | -1.40 to 1.40 | 1.37e-03 | 0.3000 | 0 | 18 | 500 / 1.63 | 30 | yes |
| Thumb Yaw | -2.62 to 0.00 | 8.01e-03 | 0.0387 | 0 | 1.5 | 40 / 1 | 5 | no |
| Thumb CMC | 0.00 to 1.57 | 3.40e-03 | 0.0588 | 0 | 4.5 | 40 / 1 | 8 | no |
| Thumb MCP | 0.00 to 1.57 | 1.54e-03 | 0.0185 | 0 | 3 | 20 / 0.5 | 8 | no |
| Thumb IP | none | 0.00e+00 | 0.0000 | 0 | none | passive | 8 | no |
| Index ABAD | -0.52 to 0.52 | 1.53e-04 | 0.0138 | 0 | 3.5 | 20 / 0.5 | 8 | no |
| Index MCP | -0.17 to 1.57 | 3.89e-03 | 0.0456 | 0 | 5 | 40 / 1 | 8 | no |
| Index PIP | 0.00 to 1.92 | 1.54e-03 | 0.0210 | 0 | 3 | 20 / 0.5 | 10 | no |
| Index DIP | none | 0.00e+00 | 0.0000 | 0 | none | passive | 10 | no |
| Middle ABAD | -0.52 to 0.52 | 1.53e-04 | 0.0138 | 0 | 3.5 | 20 / 0.5 | 8 | no |
| Middle MCP | -0.17 to 1.57 | 3.89e-03 | 0.0456 | 0 | 5 | 40 / 1 | 8 | no |
| Middle PIP | 0.00 to 1.92 | 1.54e-03 | 0.0210 | 0 | 3 | 20 / 0.5 | 10 | no |
| Middle DIP | none | 0.00e+00 | 0.0000 | 0 | none | passive | 10 | no |
| Ring ABAD | -0.52 to 0.52 | 1.53e-04 | 0.0138 | 0 | 3.5 | 20 / 0.5 | 8 | no |
| Ring MCP | -0.17 to 1.57 | 3.89e-03 | 0.0456 | 0 | 5 | 40 / 1 | 8 | no |
| Ring PIP | 0.00 to 1.92 | 1.54e-03 | 0.0210 | 0 | 3 | 20 / 0.5 | 10 | no |
| Ring DIP | none | 0.00e+00 | 0.0000 | 0 | none | passive | 10 | no |
| Little ABAD | -0.52 to 0.52 | 1.53e-04 | 0.0138 | 0 | 3.5 | 20 / 0.5 | 8 | no |
| Little MCP | -0.17 to 1.57 | 3.89e-03 | 0.0456 | 0 | 5 | 40 / 1 | 8 | no |
| Little PIP | 0.00 to 1.92 | 1.54e-03 | 0.0210 | 0 | 3 | 20 / 0.5 | 10 | no |
| Little DIP | none | 0.00e+00 | 0.0000 | 0 | none | passive | 10 | no |

## Link masses

The five fingers weigh 262 g together. Links of the middle, ring and little fingers that are not listed equal those of the index finger.
The palm link has no mass upstream. The wrist pitch link appears to include it, because its centre of mass lies at the palm.

| Link | Mass (g) | Principal inertia (kg m²) |
| --- | ---: | ---: |
| Elbow Link | 784.43 | 7.92e-04, 1.53e-03, 1.83e-03 |
| Forearm Link | 3100.00 | 3.92e-03, 1.59e-02, 1.69e-02 |
| Wrist Roll Link | 172.00 | 4.66e-05, 3.37e-05, 1.77e-05 |
| Wrist Pitch Link | 973.83 | 1.75e-03, 1.38e-03, 5.70e-04 |
| Palm Link | 0.00 | 1.00e-03, 1.00e-03, 1.00e-03 |
| Thumb Yaw Link | 32.79 | 1.05e-05, 1.04e-05, 1.50e-06 |
| Thumb Proximal Link | 27.23 | 8.19e-06, 7.03e-06, 1.95e-06 |
| Thumb Middle Link | 9.93 | 8.85e-07, 8.11e-07, 3.27e-07 |
| Thumb Distal Link | 5.04 | 3.65e-07, 3.44e-07, 1.05e-07 |
| Index Roll Link | 6.11 | 1.98e-07, 1.36e-07, 1.02e-07 |
| Index Proximal Link | 23.87 | 6.64e-06, 6.52e-06, 8.85e-07 |
| Index Middle Link | 9.77 | 7.40e-07, 6.71e-07, 3.19e-07 |
| Index Distal Link | 5.04 | 3.49e-07, 3.28e-07, 1.04e-07 |
| Little Proximal Link | 21.75 | 6.05e-06, 5.94e-06, 8.07e-07 |
