# AutoSpec Evaluation

This directory keeps evaluation implementations separated from the training code under
`src/`.

## MATLAB Evaluation

The primary evaluation path is the MATLAB transfer package:

```text
evaluation/matlab/AutoSpec_experiments_transfer
```

It is the hardware-efficient evaluation setup. Its original package layout is preserved:

- `main.m` runs the packaged MATLAB experiments.
- `experiments/` contains solver comparison and spectrum diagnostic runners.
- `matlab_helpers/` contains MATLAB helper routines.
- `pytorch_model/` contains the Python model bridge and packaged checkpoint used by MATLAB.
- `test_matrices/` contains the packaged matrix inputs.

Run from MATLAB:

```matlab
cd evaluation/matlab/AutoSpec_experiments_transfer
experimentDirs = main();
```

The MATLAB package calls a small PyTorch inference script for AutoSpec coefficients.
Set `AUTOSPEC_PYTHON` to a Python executable with `torch` and `numpy` installed, or
leave it unset and let `autospec_transfer_paths.m` try `python3` and then `python`.

## Python Evaluation

The Python evaluation implementation is kept as an auxiliary implementation:

```text
src/autospec_eval
src/scripts/eval_autospec.sh
```

Use it when a pure-Python SuiteSparse workflow is more convenient, or when comparing
against the Python evaluation pipeline used during development. The top-level README
contains the command-line invocation.
