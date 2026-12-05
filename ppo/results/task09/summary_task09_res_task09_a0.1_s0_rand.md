# Task 9: residual RL on frozen Octo, results

Run: `res_task09_a0.1_s0_rand`

| Comparison | Trials | Baseline | Residual | Gain (pts) | 95% CI (bootstrap over scenes) |
|---|---|---|---|---|---|
| All 50 benchmark scenes, final checkpoint | 500 (50 scenes) | 308/500 = 61.6% | 361/500 = 72.2% | +10.6 | [+2.8, +18.6] |

## Per scene (all 50 benchmark scenes, final checkpoint), successes out of trials

| Scene | Baseline | Residual | Change |
|---|---|---|---|
| 0 | 8/10 | 10/10 | +2 |
| 1 | 6/10 | 9/10 | +3 |
| 2 | 9/10 | 8/10 | -1 |
| 3 | 10/10 | 10/10 | +0 |
| 4 | 7/10 | 10/10 | +3 |
| 5 | 5/10 | 4/10 | -1 |
| 6 | 0/10 | 0/10 | +0 |
| 7 | 1/10 | 5/10 | +4 |
| 8 | 2/10 | 4/10 | +2 |
| 9 | 4/10 | 9/10 | +5 |
| 10 | 7/10 | 9/10 | +2 |
| 11 | 6/10 | 10/10 | +4 |
| 12 | 5/10 | 0/10 | -5 |
| 13 | 5/10 | 1/10 | -4 |
| 14 | 0/10 | 4/10 | +4 |
| 15 | 10/10 | 8/10 | -2 |
| 16 | 4/10 | 5/10 | +1 |
| 17 | 8/10 | 4/10 | -4 |
| 18 | 7/10 | 6/10 | -1 |
| 19 | 6/10 | 10/10 | +4 |
| 20 | 5/10 | 9/10 | +4 |
| 21 | 9/10 | 10/10 | +1 |
| 22 | 7/10 | 10/10 | +3 |
| 23 | 10/10 | 9/10 | -1 |
| 24 | 0/10 | 1/10 | +1 |
| 25 | 0/10 | 1/10 | +1 |
| 26 | 10/10 | 9/10 | -1 |
| 27 | 4/10 | 10/10 | +6 |
| 28 | 3/10 | 5/10 | +2 |
| 29 | 5/10 | 9/10 | +4 |
| 30 | 9/10 | 10/10 | +1 |
| 31 | 7/10 | 9/10 | +2 |
| 32 | 5/10 | 7/10 | +2 |
| 33 | 10/10 | 9/10 | -1 |
| 34 | 10/10 | 10/10 | +0 |
| 35 | 5/10 | 9/10 | +4 |
| 36 | 8/10 | 10/10 | +2 |
| 37 | 7/10 | 5/10 | -2 |
| 38 | 9/10 | 10/10 | +1 |
| 39 | 4/10 | 8/10 | +4 |
| 40 | 8/10 | 3/10 | -5 |
| 41 | 8/10 | 8/10 | +0 |
| 42 | 9/10 | 5/10 | -4 |
| 43 | 8/10 | 8/10 | +0 |
| 44 | 3/10 | 10/10 | +7 |
| 45 | 9/10 | 9/10 | +0 |
| 46 | 8/10 | 8/10 | +0 |
| 47 | 8/10 | 10/10 | +2 |
| 48 | 9/10 | 7/10 | -2 |
| 49 | 1/10 | 7/10 | +6 |

Improved in 29 scenes, worse in 14, unchanged in 7.

## Figures
- `fig1_learning_curve.png`
- `fig2_heldout_summary.png`
- `fig3_per_scene.png`

## Before/after video pairs (baseline failed, residual succeeded; same scene and seed): 0


Side-by-side clips (first 0): `side_by_side/`

Side-by-side clips from `videos/pairs_task09_res_task09_a0.1_s0_rand` copied to `side_by_side_pairs_task09_res_task09_a0.1_s0_rand/`
