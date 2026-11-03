# Task for Code, 3 November: step 1 against matrix-product methods, by condition number, robustness

**From:** the head session, after the meeting of 3 November (`CONTEXT.md`, "Meeting of 3 November";
transcript `Meeting transcript - 2026-11-03.md` in the repository root). Thomas has approved the plan.
Order: Part 0 now, Part A, then Parts C and D, and Part E whenever convenient. Report back after each part (a
HANDOFF entry, a message to the head and to Records).

**Why.** Oleg: step 1 is not closed until the quadratic arm is compared with methods that use matrix
products for the inverse ("we absolutely have to": there might be an error or a non-optimality, and
we do not know what speedup to expect). Chebyshev stays, for the analysis. Shenghao: compare optimum
with optimum in the same search space, at comparable degree.

**Rules.** New files only (tools in `phase1_logm/tools/step1/`, results in `phase1_logm/results/`); no
change to code a queued or running job uses; Thomas runs every git, sbatch and scp command (give them
fully formed, PowerShell 5.1 locally); state each part's hypothesis before running it.

## Part 0, now: quadratic runs at 1300 epochs (for Thomas to launch)

Oleg asked for 1300 epochs for these experiments (CONTEXT, meeting point 5). The only 1300-epoch
quadratic models are seeds 6000 (not usable) and 7000. Launch quadratic seeds 8000, 8100, 8200 and 8300
at `BACKBONE_EPOCHS=1300`, otherwise exactly as T68's 400-epoch runs, so that each pairs with its
400-epoch run (same spectra and starting network). One wave under the four-job limit, about 2 h 50
each. Use `phase1_logm/slurm/backbone.sbatch` (one spectra folder per job). Before giving the commands,
check with Thomas that nothing is queued. Then give the scp command for the logs and `plateau_model.pth`
files, and run `phase1_logm/tools/report_backbones.py` on them (usable or not, median model).

Linear arm at 1300 epochs: seeds 6000 and 7000 exist (`final_model.pth`, local copies in
`job_summary/2026-11-02/inference_ckpts/`). Add linear seeds only if Part A needs them.

## Part A: step 1 against matrix-product methods

A new tool, for example `phase1_logm/tools/step1/matrix_product_baselines.py`. At the eigenvalue level,
on a fresh draw of the trainer's test spectra (dimension 1000, 1280 spectra, the trainer's selection and
held-out halves; as `chebyshev_ps.py` does), with the trainer's two measures: the score
log(residual) / (T log(1 − λmin/λmax)), T = 10, and the residual max|1 − λP| with λP scaled to a maximum of 1.
Per method: matrix products, degree of P, score and residual (mean, median, worst), by condition-number
band too (Part C reuses this), and every matrix's numbers in a CSV.

Methods:
1. Chebyshev by the three-term recurrence, degree 10 (the trainer's reference, `chebyshev_iteration`).
2. Chebyshev by Paterson-Stockmeyer: degree 36 for 10 products (F23), and the degree that matches the
   quadratic arm (about 40 on a first check).
3. Newton-Schulz for the inverse, X ← X(2I − AX), X₀ = I/λmax: on eigenvalues the residual is
   (1 − λ/λmax)^(2^k), the Neumann series with 2^k terms, at 2 products per step. k = 5 (10 products) and
   k = 10 (20 products).
4. The Neumann series of degree 1024 (Oleg's comparison: what a quadratic recurrence classically gives),
   which is Newton-Schulz with k = 10.
5. Chebyshev of degree 1024: the optimum among all polynomials of that degree, out of reach for a
   composition (Oleg's "factor 100" bound), as an upper reference.
6. A Polar Express-style composition (Shenghao): at each step, the best low-degree update on the
   current interval of λP, chosen greedily by minimax, as Polar Express does for the polar factor. For
   the inverse with degree 2 per step: X ← X(a I + b AX), with a and b minimax on the current interval
   (a scaled Newton-Schulz), 2 products per step; run at 10 and 20 products. Thomas is asking Shenghao
   whether this is the construction he meant; implement it so that the per-step degree can change.
7. The trained models: the local checkpoints (`inference_ckpts`, loaded as in
   `phase1_logm/tools/inference/dense_precision.py`), then the Part 0 models when they arrive. If more of
   the 26 400-epoch plateau models are wanted, give Thomas the scp command.

Also report, per matrix, the matrix products needed to reach a residual of 1e-16 when each method is
finished by Newton-Schulz (which squares the residual at each step, 2 products per step). A first check
by the head (scratch `ns_finish.py`, 640 held-out spectra, medians): Newton-Schulz alone 36;
Chebyshev degree 10 then Newton-Schulz 32; linear arm 32 to 34; quadratic arm 26 (worst 32);
Chebyshev degree 36 by Paterson-Stockmeyer 26 (worst 34).

Hypothesis, stated before: at 10 products the quadratic arm beats Newton-Schulz (score 3.2), Chebyshev
degree 10 (12) and the Neumann series of degree 1024 (102, at 20 products), and is about 1.2 times
Chebyshev by Paterson-Stockmeyer (127); the Polar Express-style baseline at 10 products is unknown;
Chebyshev of degree 1024 is far above every composition.

## Part C, after A: the speedup by condition number

Oleg: is the speedup uniform over matrices? It should depend on the condition number κ. Then: should the
training matrices be weighted by κ?
1. Part A's table by κ band, for the trained models and the references.
2. Harder test sets: spectra of the generator's kinds with prescribed κ (about 1e4, 1e5, 1e6; propose how
   to generate them). The models were trained on κ up to about 1.2e6 (dimension 2000), so above that is
   out of distribution; say which bands are.
3. The weighting: on training-like spectra, the share of the training loss L_obj (= 1 / score per
   matrix) carried by each κ band. Oleg suspects the well-conditioned matrices weigh too much; Thomas
   wants it measured before any change.
The head writes the theory note for Oleg (part B: the guarantee of Newton's iteration against the best
polynomial of the same degree, and how the speedup should depend on κ) using these numbers.

## Part D, after A (or with C): robustness, fewer than 0.1% failures

Oleg's target: fewer than 0.1% of matrices on which the algorithm does worse than the truncated series.
With 640 held-out matrices one failure is already 0.16%, so:
- a large test set: 10,240 spectra at dimension 1000 (the test set's kind), and 2,048 at each training
  size (100, 200, 500, 1000, 2000);
- per model (the Part 0 models first, then quadratic seed 7000 at 1300, the linear models, and the
  400-epoch models for comparison): the fraction of matrices with a score below 1 (worse than the
  Neumann series at the same 10 steps, the step 1 reference; L_obj above 1), with a residual above 1, and
  with a score below Chebyshev's (12), each with its 95% upper bound (zero failures in 10,240 gives
  3/10,240, about 0.03%);
- where failures concentrate: by κ band and by size.
Hypothesis, stated before: no model fails the series on more than 0.1%; failures, if any, sit at the
largest κ.

## Part E, any time: the coefficients, for the block-matrix slide

Oleg asked for the quadratic transition in block-matrix form, to see which coefficients could be
removed. For each step and each of the 13 coefficients (α, β, γ, η, ρ, c₄; a₀, a₁, a₂, a₃, b₀, b₂, b₃), the
median and spread of its value over the held-out spectra and over the available quadratic models. A
short results file for Records, who builds the slide.
