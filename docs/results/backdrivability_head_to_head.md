# Backdrivability and grip force

Noisy switching with a sampled grasp. Survival requires reaching the horizon without failure.
Spin is signed along the active command. Net revolutions integrate that rate outside Hold. Noisy commands vary from 0.5 to 4.5 rad/s. The scripted video requests 2.5 rad/s.
Force is the sum of pen contact magnitudes over hand links or over the five distal links. Fingertips are a subset of the total. Means and percentiles pool live control steps.
Torque load averages the absolute fraction of each motor limit. Power sums absolute joint powers.
Deadband is friction loss divided by proportional gain. Lag measures time to 63.2% of a 0.5 rad index MCP step without gravity or contact over 250 ms. Deflection is the norm of active joint displacement relative to an unforced copy after a 0.5 N downward pen load for 50 ms following 100 ms of settling in the ready grasp.

## Matched hardware

20 episodes × 400 steps per hand

| Hand | Survival | Steps | CCW / CW (rad/s) | Rev | Reversals | Reward / max | Drops |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALLEX Low-Grip (Backdrivable) | 45.0% | 267.1 | 0.61 / 2.53 | 1.23 | 0.40 | 23.7% | 3 |
| Geared Hand Low-Grip | 20.0% | 223.1 | 0.56 / 0.97 | 0.48 | 0.20 | 12.4% | 1 |
| ALLEX Nominal PD | 95.0% | 383.9 | 2.35 / 2.75 | 2.69 | 1.00 | 57.4% | 1 |
| Geared Hand Stiff PD | 90.0% | 376.2 | 2.09 / 2.29 | 2.29 | 0.85 | 43.1% | 2 |

| Hand | Total mean / P95 (N) | Tips mean / P95 (N) | Torque mean / P95 | Power (W) |
|---|---:|---:|---:|---:|
| ALLEX Low-Grip (Backdrivable) | 48.67 / 114.35 | 19.39 / 53.08 | 7.7% / 15.2% | 3.63 |
| Geared Hand Low-Grip | 26.09 / 77.12 | 7.23 / 28.82 | 10.4% / 15.8% | 3.08 |
| ALLEX Nominal PD | 56.94 / 113.94 | 27.59 / 53.34 | 11.7% / 21.9% | 8.72 |
| Geared Hand Stiff PD | 61.01 / 129.38 | 30.10 / 66.97 | 13.4% / 26.5% | 8.73 |

## Endurance

5 episodes × 1000 steps per hand

| Hand | Survival | Steps | CCW / CW (rad/s) | Rev | Reversals | Reward / max | Drops |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALLEX Low-Grip (Backdrivable) | 40.0% | 600.2 | 0.65 / 1.83 | 2.04 | 0.80 | 21.0% | 0 |
| Geared Hand Low-Grip | 0.0% | 295.6 | 1.03 / 0.73 | 0.64 | 0.20 | 7.8% | 1 |
| ALLEX Nominal PD | 100.0% | 1000.0 | 2.14 / 2.44 | 5.87 | 1.60 | 58.1% | 0 |
| Geared Hand Stiff PD | 80.0% | 892.4 | 1.83 / 1.82 | 4.26 | 2.20 | 41.6% | 1 |

| Hand | Total mean / P95 (N) | Tips mean / P95 (N) | Torque mean / P95 | Power (W) |
|---|---:|---:|---:|---:|
| ALLEX Low-Grip (Backdrivable) | 54.26 / 114.65 | 22.45 / 55.44 | 8.0% / 14.1% | 3.35 |
| Geared Hand Low-Grip | 20.70 / 73.67 | 6.57 / 27.25 | 10.3% / 15.3% | 2.71 |
| ALLEX Nominal PD | 61.36 / 122.30 | 29.00 / 54.02 | 11.7% / 21.9% | 7.22 |
| Geared Hand Stiff PD | 65.38 / 134.24 | 30.89 / 64.84 | 13.6% / 27.1% | 7.24 |

## Transfer

Cells show survival / spin (rad/s) / mean total force (N).

| Trained on ↓  Tested on → | ALLEX Low-Grip | Geared Low-Grip | ALLEX Nominal PD | Geared Stiff PD |
|---|---:|---:|---:|---:|
| ALLEX Low-Grip | 30.0% / 1.59 / 48.24 | 0.0% / 0.66 / 30.91 | 0.0% / 1.13 / 57.41 | 0.0% / 0.82 / 46.96 |
| Geared Low-Grip | 0.0% / 0.89 / 31.91 | 20.0% / 0.78 / 27.00 | 0.0% / 0.60 / 51.17 | 0.0% / 2.28 / 15.94 |
| ALLEX Nominal PD | 10.0% / 0.47 / 15.17 | 10.0% / 0.15 / 9.79 | 100.0% / 2.43 / 58.80 | 0.0% / 0.94 / 42.77 |
| Geared Stiff PD | 10.0% / 0.95 / 17.37 | 0.0% / 0.27 / 17.17 | 20.0% / 1.79 / 65.79 | 90.0% / 2.06 / 62.71 |

## Hardware bench

| Hand | Mean deadband (°) | Lag (ms) | Peak speed (rad/s) | Deflection (mrad) |
|---|---:|---:|---:|---:|
| ALLEX Low-Grip (Backdrivable) | 0.569 | 60.00 | 6.54 | 1.091 |
| Geared Hand Low-Grip | 4.551 | 98.00 | 4.40 | 0.280 |
| ALLEX Nominal PD | 0.057 | 32.00 | 13.92 | 0.756 |
| Geared Hand Stiff PD | 0.455 | 36.00 | 12.66 | 0.211 |
