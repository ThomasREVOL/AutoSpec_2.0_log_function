# Step 1, night of 5 to 6 November: the linear arm with the log input, and the penalty at weight 0.3

Written by Code on 6 November. Tables from `phase1_logm/tools/step1/night_runs.py`: Part D's per-matrix CSV from
`robustness.py` is `job_summary/2026-11-06/step1_robustness_night.csv`, ignored by git. Part A's draw comes from
`condition_number.part_a_draw`, which reseeds the generator's two random sources, so it is the same draw wherever it is
called. The log input on the quadratic arm (B) is in `step1_composition_start.md`. The hypotheses below are the head's
(CONTEXT.md, 5 November), stated before the runs.

## The linear arm with the log input

Runs: `job_summary/2026-11-06/l1300_inlog/`, seeds 6000 and 7000, rms, `log_ratio_exp`, 1300 epochs (jobs 1091318
and 1091319). Twins: `job_summary/2026-11-03/l1300_nocond/`.

**Hypothesis (head).** If the raw-eigenvalue input limits the coefficients' precision, the linear arm moves from 69 to
93% of Chebyshev 12 below κ = 1e2 to above 95%, unchanged above 1e2. If not, the input is not the limit, even at
degree 12.

**Reliability.**
- 2 of 2 usable, with no collapse in the plateau.
- Held-out 14.03 and 13.96, against 14.13 and 14.04.
- Collapses in training: 3 (none after start-up) and 4 (3 after start-up).

**Quality.** Share of Chebyshev of degree 12: the score's normalized residual 2ε/(1 + ε), the mean of each matrix's
ratio. Log input / twin, per seed:

| Set | Seed | below 30 | 30 to 1e2 | 1e2 to 1e3 | above 1e3 |
|---|---|---|---|---|---|
| Part D, dimension 1000 (29, 78, 942, 9191 matrices) | 6000 | 76.5 / 71.7% | 94.2 / 92.1% | 98.2 / 98.8% | 98.7 / 99.5% |
| | 7000 | 63.3 / 65.0% | 89.1 / 85.9% | 96.8 / 97.5% | 98.4 / 99.0% |
| Part D, training sizes (132, 316, 2920, 6872) | 6000 | 77.0 / 73.9% | 94.3 / 92.3% | 98.0 / 98.1% | 98.5 / 99.4% |
| | 7000 | 68.4 / 69.6% | 88.5 / 87.3% | 96.5 / 96.7% | 97.5 / 99.0% |
| Part A's draw (0, 6, 64, 570) | 6000 | - | 93.2 / 91.2% | 98.3 / 98.9% | 98.8 / 99.5% |
| | 7000 | - | 87.4 / 84.5% | 96.9 / 97.7% | 98.5 / 99.1% |

**Effective interval** (Part D's dimension-1000 set): λmin / l_eff is the same as the twins' and as Chebyshev 12's
own (1.00 to 1.04 below 1e3, about 1.16 from 1e3 to 1e4). The Chebyshev-equivalent degree is 10 or 11 below 1e3 for
all four models, as for Chebyshev 12 (11). The linear arm does not hedge.

**Verdict: the input is not the limit of the linear arm.**
- Below κ = 1e2 the change is within ±5 points, in both directions, and nowhere above 95% below 30.
- Above 1e3 the log input costs 0.3 to 1.5 points.
- The linear arm's shortfall at small κ is not a matter of input resolution. It is also not hedging: its polynomial
  is aimed at the right interval.

## The per-matrix penalty at weight 0.3

Runs: `job_summary/2026-11-06/q1300_neu03/`, seeds 8000 and 8100, quadratic, exact, `log_ratio_exp_neu_0.3`, 1300
epochs (jobs 1091320 and 1091321). Twins: `q1300_exact` (no penalty) and `q1300_neu1` (weight 1), same seeds.

**Hypothesis (head, T82).** Most of w = 1's gain from κ = 1e2 to 1e3, with less loss at large κ (w = 1 lost 15 to 31%
from 3e4 to 1e5 on 3 of 4 seeds). Below 1e2 still 100% failures.

**Reliability.** 2 of 2 usable, no collapse in the plateau, none after start-up. Held-out 865.6 and 1114.7 (exact
832.4 and 1249.5). Part A's mean: 856 and 1042, against exact's 825 and 1153 and w = 1's 961 and 711.

**Quality, Part D, dimension 1000**, seeds 8000 / 8100. Exact is no penalty; w = 1 and w = 0.3 are the penalty's
weights.

| | exact | w = 1 | w = 0.3 |
|---|---|---|---|
| Below the floored series, all | 3.27 / 2.79% | 3.21 / 2.37% | **2.21 / 2.24%** |
| below κ = 1e2 | 100 / 100% | 100 / 100% | 100 / 100% |
| 1e2 to 3e2 | 100 / 86.1% | 95.2 / 65.4% | **57.2 / 58.2%** |
| 3e2 to 1e3 | 2.7 / 0% | 3.3 / 0% | 0 / 0% |
| Mean score, 30 to 1e2 | 26.3 / 28.5 | 42.6 / 40.9 | 40.6 / 38.6 |
| 1e2 to 3e2 | 65.9 / 75.3 | 87.6 / 93.1 | 99.4 / 98.1 |
| 3e2 to 1e3 | 172.5 / 223.8 | 143.5 / 140.1 | 209.3 / 171.3 |
| 1e3 to 1e4 | 322.3 / 713.2 | 383.7 / 298.5 | 349.1 / 479.7 |
| 3e4 to 1e5 | 2858 / 3642 | 3192 / 2508 | 3021 / 3732 |

- The failure counts are the same at 2^-16 and 2^-24, and there is no residual above 1.
- On the training sizes, below the series: 8.68 / 9.06% (exact 14.22 / 12.62%, w = 1 11.05 / 9.30%).
- Part A's draw, 3e4 to 1e5: 3020 / 3698 (exact 2873 / 3641, w = 1 3190 / 2501).

**Verdict: the hypothesis holds, and w = 0.3 does better than w = 1 on failures.**
- From 1e2 to 3e2, w = 0.3 has fewer failures than w = 1 on both seeds, and from 3e2 to 1e3 none.
- At large κ nothing is lost: 3e4 to 1e5 is +6% and +2% against exact, where w = 1 had +12% and -31%.
- Below κ = 1e2, still 100% failures.
- The cost is in the middle: from 3e2 to 1e3 seed 8100 scores 171 against exact's 224, and from 1e3 to 1e4 480 against
  713. Seed 8000 is above exact in both bands. Two seeds cannot say whether this is a cost or seed spread.
