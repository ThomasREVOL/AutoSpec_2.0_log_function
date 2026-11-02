# Precision of the recurrence on dense matrices (T71, Part B)

Written by `phase1_logm/tools/inference/dense_precision.py` on 2026-11-02 10:54: 20 matrices per model (4 at each of the sizes 100, 200, 500, 1000, 2000), the same for every model. Relative error: ||P - P_eig||_F / ||P_eig||_F. Residual: the step 1 residual max |1 - mu / max |mu||, from the dense P (r_dense) and from the eigenvalues (r_eig).

| model | precision | relative error, median | worst (size) | \|r_dense - r_eig\|, median | worst | r_eig, median |
|---|---|---|---|---|---|---|
| linear_e1300_seed_6000_final_model | float64 | 8.0e-15 | 1.0e-14 (2000) | 1.1e-15 | 5.4e-15 | 0.959 |
| linear_e1300_seed_6000_final_model | float32 | 3.0e-06 | 4.2e-06 (2000) | 1.1e-08 | 4.2e-06 | 0.959 |
| linear_e1300_seed_7000_final_model | float64 | 5.7e-15 | 7.1e-15 (2000) | 5.6e-16 | 6.0e-15 | 0.965 |
| linear_e1300_seed_7000_final_model | float32 | 1.5e-06 | 2.2e-06 (2000) | 2.8e-09 | 1.1e-07 | 0.965 |
| quadratic_e1300_seed_7000_final_model | float64 | 3.2e-14 | 2.8e-13 (2000) | 3.2e-15 | 6.8e-14 | 0.745 |
| quadratic_e1300_seed_7000_final_model | float32 | 5.5e-06 | 4.4e-05 (2000) | 2.6e-07 | 9.0e-07 | 0.745 |
| quadratic_e400_seed_8000_plateau_model | float64 | 4.3e-14 | 1.8e-13 (2000) | 4.3e-15 | 8.2e-14 | 0.743 |
| quadratic_e400_seed_8000_plateau_model | float32 | 1.0e-05 | 4.6e-05 (2000) | 1.9e-07 | 8.7e-07 | 0.743 |
| quadratic_e400_seed_8300_plateau_model | float64 | 3.5e-14 | 2.3e-13 (2000) | 6.8e-15 | 6.5e-14 | 0.749 |
| quadratic_e400_seed_8300_plateau_model | float32 | 7.2e-06 | 5.3e-05 (2000) | 1.9e-06 | 5.9e-05 | 0.749 |
| quadratic_e400_seed_9900_plateau_model | float64 | 5.2e-14 | 1.2e-13 (2000) | 3.4e-15 | 5.5e-14 | 0.729 |
| quadratic_e400_seed_9900_plateau_model | float32 | 1.0e-05 | 2.7e-05 (2000) | 2.9e-06 | 2.1e-05 | 0.729 |
