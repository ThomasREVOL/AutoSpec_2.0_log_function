# Does step 1's loss reward the most accurate polynomial?

Written by `phase1_logm/tools/step1/loss_balance.py` on 2026-11-03 23:09. Part A's held-out draw (640 spectra of dimension 1000, seed 0), float64. See the tool's docstring for the loss terms and the prediction r* = 1 + ln(kappa / 120000) / 15, written before this run.

## 1. The trainer's loss, per method (held-out means)

| Method | Score | Loss | L_obj | L_reg | L_struct (cond penalty) | L_obj + L_reg |
|---|---|---|---|---|---|---|
| quadratic_e1300_seed_7000_final_model | 156.6 | 0.285 | 0.0094 | 0.0971 | 0.178 | 0.1066 |
| quadratic_e1300_seed_8000_plateau_model | 151.7 | 0.286 | 0.0094 | 0.1043 | 0.172 | 0.1138 |
| quadratic_e1300_seed_8100_plateau_model | 153.8 | 0.285 | 0.0098 | 0.1001 | 0.175 | 0.1099 |
| quadratic_e1300_seed_8200_plateau_model | 153.5 | 0.285 | 0.0097 | 0.1009 | 0.175 | 0.1106 |
| quadratic_e1300_seed_8300_plateau_model | 152.3 | 0.286 | 0.0097 | 0.1031 | 0.173 | 0.1128 |
| quadratic_e400_seed_8000_plateau_model | 152.9 | 0.286 | 0.0092 | 0.1038 | 0.173 | 0.1130 |
| quadratic_e400_seed_8300_plateau_model | 144.9 | 0.288 | 0.0100 | 0.1126 | 0.165 | 0.1226 |
| quadratic_e400_seed_9900_plateau_model | 141.0 | 0.288 | 0.0105 | 0.1164 | 0.162 | 0.1269 |
| Chebyshev degree 63 (the composition at 10 products, score 349) | 349.1 | 1.566 | 0.0030 | 0.0467 | 1.516 | 0.0497 |
| Chebyshev degree 124 (the composition with degree-5 steps, 10 products) | 1094.1 | 1.390 | 0.0011 | 0.0024 | 1.387 | 0.0035 |

## 2. By condition number: residual, the balance point r*, and cond(P) against its bound

Medians per band. On the bound, cond(P) / kappa equals 1 - r.

**quadratic_e1300_seed_7000_final_model**

| kappa | matrices | r | r* | 1 - r | cond(P) / kappa | L_obj / L_struct |
|---|---|---|---|---|---|---|
| 0e+00 to 1e+03 | 70 | 0.429 | 0.637 | 0.569 | 0.569 | 0.594 |
| 1e+03 to 3e+03 | 118 | 0.690 | 0.726 | 0.310 | 0.310 | 0.186 |
| 3e+03 to 1e+04 | 225 | 0.781 | 0.793 | 0.219 | 0.219 | 0.0517 |
| 1e+04 to 3e+04 | 153 | 0.872 | 0.871 | 0.128 | 0.128 | 0.0148 |
| 3e+04 to 1e+05 | 74 | 0.931 | 0.932 | 0.069 | 0.069 | 0.00933 |

**quadratic_e1300_seed_8000_plateau_model**

| kappa | matrices | r | r* | 1 - r | cond(P) / kappa | L_obj / L_struct |
|---|---|---|---|---|---|---|
| 0e+00 to 1e+03 | 70 | 0.360 | 0.637 | 0.627 | 0.627 | 0.483 |
| 1e+03 to 3e+03 | 118 | 0.683 | 0.726 | 0.317 | 0.317 | 0.176 |
| 3e+03 to 1e+04 | 225 | 0.784 | 0.793 | 0.216 | 0.216 | 0.0534 |
| 1e+04 to 3e+04 | 153 | 0.877 | 0.871 | 0.123 | 0.123 | 0.0155 |
| 3e+04 to 1e+05 | 74 | 0.940 | 0.932 | 0.060 | 0.060 | 0.0116 |

**quadratic_e1300_seed_8100_plateau_model**

| kappa | matrices | r | r* | 1 - r | cond(P) / kappa | L_obj / L_struct |
|---|---|---|---|---|---|---|
| 0e+00 to 1e+03 | 70 | 0.431 | 0.637 | 0.564 | 0.564 | 0.605 |
| 1e+03 to 3e+03 | 118 | 0.701 | 0.726 | 0.299 | 0.299 | 0.199 |
| 3e+03 to 1e+04 | 225 | 0.790 | 0.793 | 0.210 | 0.210 | 0.0583 |
| 1e+04 to 3e+04 | 153 | 0.868 | 0.871 | 0.132 | 0.132 | 0.0136 |
| 3e+04 to 1e+05 | 74 | 0.937 | 0.932 | 0.062 | 0.062 | 0.00976 |

**quadratic_e1300_seed_8200_plateau_model**

| kappa | matrices | r | r* | 1 - r | cond(P) / kappa | L_obj / L_struct |
|---|---|---|---|---|---|---|
| 0e+00 to 1e+03 | 70 | 0.425 | 0.637 | 0.567 | 0.567 | 0.566 |
| 1e+03 to 3e+03 | 118 | 0.703 | 0.726 | 0.297 | 0.297 | 0.196 |
| 3e+03 to 1e+04 | 225 | 0.795 | 0.793 | 0.205 | 0.205 | 0.0605 |
| 1e+04 to 3e+04 | 153 | 0.864 | 0.871 | 0.136 | 0.136 | 0.0122 |
| 3e+04 to 1e+05 | 74 | 0.941 | 0.932 | 0.058 | 0.058 | 0.0109 |

**quadratic_e1300_seed_8300_plateau_model**

| kappa | matrices | r | r* | 1 - r | cond(P) / kappa | L_obj / L_struct |
|---|---|---|---|---|---|---|
| 0e+00 to 1e+03 | 70 | 0.404 | 0.637 | 0.596 | 0.596 | 0.515 |
| 1e+03 to 3e+03 | 118 | 0.688 | 0.726 | 0.310 | 0.310 | 0.185 |
| 3e+03 to 1e+04 | 225 | 0.783 | 0.793 | 0.217 | 0.218 | 0.0519 |
| 1e+04 to 3e+04 | 153 | 0.877 | 0.871 | 0.123 | 0.123 | 0.0155 |
| 3e+04 to 1e+05 | 74 | 0.935 | 0.932 | 0.064 | 0.064 | 0.0105 |

**quadratic_e400_seed_8000_plateau_model**

| kappa | matrices | r | r* | 1 - r | cond(P) / kappa | L_obj / L_struct |
|---|---|---|---|---|---|---|
| 0e+00 to 1e+03 | 70 | 0.361 | 0.637 | 0.635 | 0.635 | 0.461 |
| 1e+03 to 3e+03 | 118 | 0.681 | 0.726 | 0.318 | 0.318 | 0.166 |
| 3e+03 to 1e+04 | 225 | 0.784 | 0.793 | 0.216 | 0.216 | 0.0539 |
| 1e+04 to 3e+04 | 153 | 0.872 | 0.871 | 0.128 | 0.128 | 0.0143 |
| 3e+04 to 1e+05 | 74 | 0.940 | 0.932 | 0.058 | 0.059 | 0.0115 |

**quadratic_e400_seed_8300_plateau_model**

| kappa | matrices | r | r* | 1 - r | cond(P) / kappa | L_obj / L_struct |
|---|---|---|---|---|---|---|
| 0e+00 to 1e+03 | 70 | 0.433 | 0.637 | 0.565 | 0.565 | 0.621 |
| 1e+03 to 3e+03 | 118 | 0.694 | 0.726 | 0.304 | 0.304 | 0.189 |
| 3e+03 to 1e+04 | 225 | 0.790 | 0.793 | 0.210 | 0.210 | 0.0587 |
| 1e+04 to 3e+04 | 153 | 0.868 | 0.871 | 0.132 | 0.132 | 0.0145 |
| 3e+04 to 1e+05 | 74 | 0.952 | 0.932 | 0.048 | 0.048 | 0.0173 |

**quadratic_e400_seed_9900_plateau_model**

| kappa | matrices | r | r* | 1 - r | cond(P) / kappa | L_obj / L_struct |
|---|---|---|---|---|---|---|
| 0e+00 to 1e+03 | 70 | 0.514 | 0.637 | 0.485 | 0.485 | 0.911 |
| 1e+03 to 3e+03 | 118 | 0.688 | 0.726 | 0.312 | 0.313 | 0.175 |
| 3e+03 to 1e+04 | 225 | 0.792 | 0.793 | 0.208 | 0.208 | 0.0576 |
| 1e+04 to 3e+04 | 153 | 0.879 | 0.871 | 0.121 | 0.121 | 0.0165 |
| 3e+04 to 1e+05 | 74 | 0.951 | 0.932 | 0.048 | 0.048 | 0.0174 |

**Chebyshev degree 63 (the composition at 10 products, score 349)**

| kappa | matrices | r | r* | 1 - r | cond(P) / kappa | L_obj / L_struct |
|---|---|---|---|---|---|---|
| 0e+00 to 1e+03 | 70 | 0.014 | 0.637 | 0.985 | 1.000 | 0.0694 |
| 1e+03 to 3e+03 | 118 | 0.202 | 0.726 | 0.794 | 1.000 | 0.0125 |
| 3e+03 to 1e+04 | 225 | 0.508 | 0.793 | 0.492 | 1.000 | 0.00403 |
| 1e+04 to 3e+04 | 153 | 0.797 | 0.871 | 0.203 | 1.000 | 0.00116 |
| 3e+04 to 1e+05 | 74 | 0.911 | 0.932 | 0.087 | 1.000 | 0.000449 |

**Chebyshev degree 124 (the composition with degree-5 steps, 10 products)**

| kappa | matrices | r | r* | 1 - r | cond(P) / kappa | L_obj / L_struct |
|---|---|---|---|---|---|---|
| 0e+00 to 1e+03 | 70 | 0.000 | 0.637 | 1.000 | 1.000 | 0.0307 |
| 1e+03 to 3e+03 | 118 | 0.014 | 0.726 | 0.985 | 0.990 | 0.00479 |
| 3e+03 to 1e+04 | 225 | 0.125 | 0.793 | 0.875 | 0.957 | 0.00139 |
| 1e+04 to 3e+04 | 153 | 0.455 | 0.871 | 0.545 | 0.932 | 0.000373 |
| 3e+04 to 1e+05 | 74 | 0.711 | 0.932 | 0.285 | 0.912 | 0.000133 |

