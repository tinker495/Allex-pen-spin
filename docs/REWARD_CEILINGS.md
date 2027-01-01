# Reward ceilings

A high average step reward can come from a short episode. Report the return, number of steps and end reason together. The [nominal pipeline](../README.md) uses different reward functions for its two teachers and its blind student.

## Mimic tracking

The [tracking reward](../src/allex_pen_spin/core/task_spec.py) has four positive terms. At 50 Hz their sum gives an upper bound of **0.250 per control step**. Contact, effort, power and action penalties reduce the attainable reward.

| Tracking term | Weight per second | Maximum per step |
| --- | ---: | ---: |
| Pen axis | 8.0 | 0.160 |
| Pen position | 2.5 | 0.050 |
| Fingertip position | 1.2 | 0.024 |
| Joint position | 0.8 | 0.016 |
| Total | 12.5 | 0.250 |

For a clip with `L` frames, the first frame supplies the start pose. From frame zero there are `L − 1` transitions. Let `R` be the return over `n` executed steps.

| Metric | Definition | Interpretation |
| --- | --- | --- |
| `reward_frac_of_max` | `R / (0.250 × n)` | Quality over the steps taken |
| `clip_return_frac_of_max` | `R / (0.250 × (L − 1))` | Quality and coverage of the full clip |
| `max_possible_return` | `0.250 × (L − 1)` | Full-clip ceiling |

For example, `clip_001` has 471 frames and a ceiling of 117.50. A return of 77 over all 470 steps gives 65.5% for both fractions. The same return over 350 steps gives 88.0% step quality but still only 65.5% full-clip coverage.

Compare full-clip fractions from frame zero with no opening hold. A mid-clip start reduces the available steps. A rewarded initial hold of 0.4–2.5 seconds can add up to 125 steps and push the full-clip fraction above one. Gym and mjlab expose the episode metrics under `Episode_Metrics/`.

Tracking terminates on position error above 55 mm, axis error of at least 65°, a drop more than 70 mm below the palm, or an unstable state. Clip completion and the time limit truncate an otherwise valid episode. The [backend contract](BACKEND_CONTRACT.md) defines the reference clock and frame convention.

## Blind Cradle-Hub

The [blind reward](../src/allex_pen_spin/core/blind_spec.py) has a default ceiling of **13.0 per second**, or **0.260 per step**. Use `R / (0.260 × n)` for step quality. For `episode_return_frac_of_max` divide by `0.260 × H`, where `H` is the configured episode horizon. A 400-step horizon has a ceiling of 104. A shorter evaluation cutoff does not change an environment's configured horizon.

Cradle-Hub keeps a drift weight of 2.0 and zero stall and failure penalty weights. A commanded spin that goes unfollowed for 75 consecutive steps triggers `spin_stuck`. A bridge that fails to release within 125 steps triggers `bridge_stuck`. Drops, excessive distance from the palm and instability also end episodes. The DAgger replay already carries the training rewards. Score the live gate and record end reasons separately from a timed illustration.

## Original ten-clip reference

These lengths come from the [untrimmed base library](../data/allex_pen_spin/index.json). They describe `mimic_base`. The 12-clip multi-axis and 9-clip synthetic teacher selections use the same step formula with their own lengths.

| Clip | Steps | Seconds | Max step reward | Max full-clip return | Expected RSI steps | Expected RSI max return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `clip_001` | 470 | 9.40 | 0.250 | 117.50 | 280 | 69.9 |
| `clip_002` | 879 | 17.58 | 0.250 | 219.75 | 508 | 127.0 |
| `clip_004` | 674 | 13.48 | 0.250 | 168.50 | 398 | 99.6 |
| `clip_005` | 644 | 12.88 | 0.250 | 161.00 | 379 | 94.8 |
| `clip_006` | 702 | 14.04 | 0.250 | 175.50 | 406 | 101.4 |
| `clip_007` | 642 | 12.84 | 0.250 | 160.50 | 377 | 94.3 |
| `clip_008` | 665 | 13.30 | 0.250 | 166.25 | 390 | 97.4 |
| `clip_009` | 672 | 13.44 | 0.250 | 168.00 | 396 | 99.1 |
| `clip_010` | 665 | 13.30 | 0.250 | 166.25 | 390 | 97.4 |
| `clip_011` | 679 | 13.58 | 0.250 | 169.75 | 393 | 98.3 |
| All clips | 6692 | 133.84 | 0.250 | 1673.00 | 399 | **99.8** |

The final columns estimate reference state initialization (RSI) under uniform start windows, with 85% interior sampling and 15% initial holds. The aggregate weights clips by their number of windows. Adaptive sampling and recorded starts change that distribution, so 99.8 is specific to this estimate.

## Opening diagnostics for clip_010 and clip_011

An earlier 3M-step baseline on the untrimmed library lost the pen at steps 11 and 13. Zero actions lasted 10 and 12 steps. The table records contacts at frame zero, vertical fall under zero actions and the baseline policy's survival. These historical diagnostics explain the optional trim. They do not measure the current teachers.

| Clip | Links touching the pen | Nearest link besides the thumb | Fall after 40 ms | Policy survives |
| --- | --- | ---: | ---: | ---: |
| `clip_001` | thumb | ring, 8.0 mm | 1.3 mm | 470 steps |
| `clip_005` | thumb | ring, 2.0 mm | 0.9 mm | 340 |
| `clip_008` | thumb, ring | ring, 0.0 mm | 8.2 mm | 359 |
| `clip_009` | thumb, ring | ring, 0.0 mm | 8.3 mm | 354 |
| **`clip_010`** | thumb | palm, 9.8 mm | 8.2 mm | **11** |
| **`clip_011`** | thumb | palm, 11.0 mm | 8.1 mm | **13** |

Free fall is 7.8 to 8.2 mm in 40 ms. In `clip_001` and `clip_005` the thumb carries the pen. In `clip_008` and `clip_009` the pen falls too, but the ring finger already touches it, and the policy has learned to close the grip. Only `clip_010` and `clip_011` have neither.

A replay with the same baseline tested cuts in memory. Entries are failure frames in the original clip coordinates. The longest opening hold lasts 2.5 seconds.

| Cut | `clip_010`, no hold | `clip_010`, longest hold | `clip_011`, no hold | `clip_011`, longest hold |
| ---: | ---: | ---: | ---: | ---: |
| none | 11 | during the hold | 13 | during the hold |
| 68 | 336 | 336 | 381 | **during the hold** |
| 72 | 296 | 336 | 381 | 379 |
| **76** | 336 | 336 | 379 | 379 |
| 80 | 336 | 336 | 379 | 380 |

A 68-frame cut still failed during the hold for `clip_011`. Removing 76 frames (1.52 s) leaves a margin for both clips and gives 589 and 603 transitions, with ceilings of 147.25 and 150.75. Neither opening is in the nominal teacher selections. To experiment with the trim, write a separate library and rebuild any dependent recordings before using it.

```bash
python scripts/retarget_clips.py --trim-only --recommended-trims --out-dir runs/trimmed_clips
```
