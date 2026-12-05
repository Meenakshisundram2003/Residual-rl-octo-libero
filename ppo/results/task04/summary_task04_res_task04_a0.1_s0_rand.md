# Task 4: residual RL on frozen Octo, results

Run: `res_task04_a0.1_s0_rand`

| Comparison | Trials | Baseline | Residual | Gain (pts) | 95% CI (bootstrap over scenes) |
|---|---|---|---|---|---|
| All 50 benchmark scenes, final checkpoint | 500 (50 scenes) | 231/500 = 46.2% | 283/500 = 56.6% | +10.4 | [-1.4, +22.4] |

## Per scene (all 50 benchmark scenes, final checkpoint), successes out of trials

| Scene | Baseline | Residual | Change |
|---|---|---|---|
| 0 | 2/10 | 10/10 | +8 |
| 1 | 3/10 | 0/10 | -3 |
| 2 | 3/10 | 3/10 | +0 |
| 3 | 0/10 | 6/10 | +6 |
| 4 | 1/10 | 3/10 | +2 |
| 5 | 3/10 | 9/10 | +6 |
| 6 | 7/10 | 10/10 | +3 |
| 7 | 9/10 | 5/10 | -4 |
| 8 | 9/10 | 4/10 | -5 |
| 9 | 4/10 | 10/10 | +6 |
| 10 | 1/10 | 1/10 | +0 |
| 11 | 3/10 | 2/10 | -1 |
| 12 | 7/10 | 3/10 | -4 |
| 13 | 0/10 | 0/10 | +0 |
| 14 | 9/10 | 9/10 | +0 |
| 15 | 10/10 | 6/10 | -4 |
| 16 | 4/10 | 3/10 | -1 |
| 17 | 6/10 | 10/10 | +4 |
| 18 | 0/10 | 9/10 | +9 |
| 19 | 2/10 | 5/10 | +3 |
| 20 | 4/10 | 7/10 | +3 |
| 21 | 7/10 | 8/10 | +1 |
| 22 | 7/10 | 8/10 | +1 |
| 23 | 1/10 | 8/10 | +7 |
| 24 | 10/10 | 7/10 | -3 |
| 25 | 8/10 | 10/10 | +2 |
| 26 | 0/10 | 10/10 | +10 |
| 27 | 2/10 | 7/10 | +5 |
| 28 | 5/10 | 3/10 | -2 |
| 29 | 0/10 | 9/10 | +9 |
| 30 | 2/10 | 3/10 | +1 |
| 31 | 9/10 | 2/10 | -7 |
| 32 | 6/10 | 5/10 | -1 |
| 33 | 6/10 | 5/10 | -1 |
| 34 | 0/10 | 5/10 | +5 |
| 35 | 0/10 | 7/10 | +7 |
| 36 | 10/10 | 2/10 | -8 |
| 37 | 10/10 | 9/10 | -1 |
| 38 | 0/10 | 0/10 | +0 |
| 39 | 10/10 | 10/10 | +0 |
| 40 | 0/10 | 0/10 | +0 |
| 41 | 10/10 | 4/10 | -6 |
| 42 | 8/10 | 10/10 | +2 |
| 43 | 10/10 | 7/10 | -3 |
| 44 | 8/10 | 5/10 | -3 |
| 45 | 0/10 | 7/10 | +7 |
| 46 | 0/10 | 2/10 | +2 |
| 47 | 5/10 | 6/10 | +1 |
| 48 | 7/10 | 2/10 | -5 |
| 49 | 3/10 | 7/10 | +4 |

Improved in 25 scenes, worse in 18, unchanged in 7.

## Figures
- `fig1_learning_curve.png`
- `fig2_heldout_summary.png`
- `fig3_per_scene.png`

## Before/after video pairs (baseline failed, residual succeeded; same scene and seed): 0


Side-by-side clips (first 0): `side_by_side/`

Side-by-side clips from `videos/pairs_task04_res_task04_a0.1_s0_rand` copied to `side_by_side_pairs_task04_res_task04_a0.1_s0_rand/`
