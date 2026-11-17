# Step 1 at fixed accuracy: products Chebyshev with the true extremes (PS) needs to reach the learned residual

Tool: `phase1_logm/tools/step1/cheb_fixed_accuracy.py`. Part D's dimension-1000 set (10240 spectra). Models: 10 step 1 models, log input, exact (seeds 8000 to 8900). The learned models cost 10 products. Closed form against the recurrence, where the residual is above 1e-10 (below, the recurrence sits at float64 rounding): largest relative difference 8.5e-05.

| kappa band | matrices | Chebyshev products, median over seeds (range over seeds) | ratio to the learned 10 |
|---|---|---|---|
| below 1e2 | 107 | 8 (8 to 9) | 0.8 |
| 1e2 to 3e2 | 208 | 11 (10 to 12) | 1.1 |
| 3e2 to 1e3 | 734 | 15 (13 to 15) | 1.5 |
| 1e3 to 1e4 | 5399 | 20 (16 to 21) | 1.9 |
| 1e4 to 3e4 | 2563 | 24 (20 to 26) | 2.5 |
| 3e4 to 1e5 | 1223 | 28 (25 to 30) | 2.9 |
| above 1e5 | 6 | 32 (28 to 34) | 3.2 |

## Reading (Code, autospec-2-0-log-function-43, 11 November)

- For the inverse, Chebyshev given the same information (the true λmin and λmax) needs 8 to 32 products to reach the
  learned 10-product residual, a ratio that grows with κ:
  - 0.8 below κ = 1e2, where Chebyshev is cheaper;
  - 1.1 to 1.5 from 1e2 to 1e3;
  - 1.9 to 2.9 from 1e3 to 1e5;
  - 3.2 above 1e5 (6 matrices).
  The seeds agree within about 15%.
- This is a larger lead than step 2's against the same baseline: for the logarithm, Chebyshev needs 7 to 18 products to
  match the 10-product models, 0.7 to 1.8 times (`step2_fixed_accuracy.md`, part 1).
- So the step 1 slide can say: at the learned accuracy, the 10 learned products replace about 20 to 30 Chebyshev products
  given the true extremes, from κ = 1e3 up; below κ = 1e2 Chebyshev is cheaper.
