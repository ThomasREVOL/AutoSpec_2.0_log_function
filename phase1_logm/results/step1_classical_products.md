# The inverse at fixed accuracy: Newton-Schulz and the Neumann series (Records, 11 November)

Tool: `phase1_logm/tools/step1/classical_products_at_learned_accuracy.py`. Part D's dimension-1000 set (10240 spectra); 10 standard models (log input, exact, seeds 8000 to 8900). The learned models cost 10 products. Terms m = log r / log(1 - 1/kappa) of the Neumann series with the learned residual r. Newton-Schulz: 2^k terms for 2k - 2 products. Neumann series by Paterson-Stockmeyer: ps_count(m - 1) products. Median over seeds of the band median.

| kappa band | matrices | Neumann terms for the learned accuracy | Newton-Schulz products | Neumann series products (PS) |
|---|---|---|---|---|
| below 1e2 | 107 | 279 | 16 | 32 |
| 1e2 to 3e2 | 208 | 837 | 18 | 56 |
| 3e2 to 1e3 | 734 | 2414 | 22 | 97 |
| 1e3 to 1e4 | 5399 | 8625 | 26 | 184 |
| 1e4 to 3e4 | 2563 | 21951 | 28 | 295 |
| 3e4 to 1e5 | 1223 | 42622 | 30 | 411 |
| above 1e5 | 6 | 73783 | 32 | 542 |
