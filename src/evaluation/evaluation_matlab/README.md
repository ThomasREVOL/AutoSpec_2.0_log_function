# AutoSpec MATLAB Experiments

This folder is a self-contained transfer package for basic AutoSpec experiments

## Contents

- `main.m` -  runs two experiments.
- `build_polynomial_accelerator.m` - user-facing builder for Neumann,
  Chebyshev, or AutoSpec polynomial accelerators. It returns the accelerator as
  a MATLAB operator.
- `experiments/run_solver_comparison.m` - linear-solve comparison for the AutoSpec model.
- `experiments/run_laplacian_spectrum_diagnostics.m` - Laplacian-focused spectrum diagnostics; 
- `autospec_transfer_paths.m` - central path configuration for all package directories and the Python executable.
- `matlab_helpers/infer_autospec_coefficients_from_probe.m` - local MATLAB/Python bridge for coefficient inference from spectral probe data.
- `matlab_helpers/lanczos_extremal_ritz.m` - Lanczos spectral probe generator.
- `pytorch_model/autospec_model.py` - model definition needed by the model checkpoint.
- `pytorch_model/infer_autospec_coefficients.py` - Python inference entrypoint called by MATLAB.
- `pytorch_model/linsolve_model_10_layer.pth` - AutoSpec model checkpoint.
- `test_matrices/*.mat` - matrix files used by the default experiment.

## Build a Polynomial Accelerator

Use `build_polynomial_accelerator.m` when you want to construct one accelerator
directly for your own matrix or matrix-vector operator.

For an explicit matrix:

```matlab
cd src/evaluation/evaluation_matlab

A = Problem.A;
[P, info] = build_polynomial_accelerator(A, Method="chebyshev", Degree=11);

r = randn(size(A, 1), 1);
z = P(r);
```

For a matrix-vector operator:

```matlab
Afun = @(x) A*x;
[P, info] = build_polynomial_accelerator(Afun, MatrixSize=size(A, 1), ...
    Method="neumann", Degree=11);
```

For a matrix-vector operator with a first-level inverse preconditioner `P1`:

```matlab
Afun = @(x) A*x;
P1 = @(x) Dinv*x;   % or use a matrix containing the inverse preconditioner

[P, info] = build_polynomial_accelerator(Afun, MatrixSize=size(A, 1), ...
    Method="chebyshev", Degree=11, M=P1);
```

For AutoSpec, provide the checkpoint name with `ModelName`:

```matlab
[P, info] = build_polynomial_accelerator(A, Method="autospec", ...
    Degree=11, ModelName="linsolve_model_10_layer");
```

`Degree` is shared across methods for fair matvec accounting: Neumann and
Chebyshev use `Degree` operator applications, while AutoSpec uses `Degree - 1`
network iterations plus its initial operator application. 
```

The returned `info` struct includes spectral probe data, eigenvalue estimates,
the selected degrees, and runtime breakdowns such as
`probeRuntimeSeconds`, `coefficientInferenceRuntimeSeconds`, and
`totalBuildRuntimeSeconds`.

## Run

From MATLAB:

```matlab
cd src/evaluation/evaluation_matlab
experimentDirs = main();
```

To run only the solver comparison:

```matlab
cd src/evaluation/evaluation_matlab
addpath experiments
expDir = run_solver_comparison();
```

To write solver-comparison results somewhere else:

```matlab
expDir = run_solver_comparison("/path/to/output_data");
```

To also use matrices from another folder:

```matlab
expDir = run_solver_comparison("/path/to/output_data", "/path/to/test_matrices");
```

For the Laplacian spectrum diagnostic:

```matlab
cd src/evaluation/evaluation_matlab
addpath experiments
expDir = run_laplacian_spectrum_diagnostics();
```

This function expects `laplacian.mat` to already exist in `paths.matricesDir`. 
It computes the full eigenspectrum
of the Jacobi-normalized Laplacian and replaces the original matrix by a
diagonal matrix containing those eigenvalues before computing spectrum
diagnostics. It also computes condition numbers for the preconditioner `P` and
preconditioned operator `AP` for Neumann, Chebyshev, and AutoSpec. 

The solver-comparison configuration is fixed inside `experiments/run_solver_comparison.m`:

- `baseNames = {'laplacian'}`
- `seeds = 50`
- `maxTotalIter = 5000`
- `tol = 1e-12`
- `preconditionerType = "jacobi"`

This transfer runner is scoped to spd matrix problems and uses pcg solver with restarting

A preprocessing (i.e. first-level preconditioning) is applied to every matrix. Set
`config.preconditionerType` in `experiments/run_solver_comparison.m` to `"jacobi"` or
`"ichol"` or `"none"` 

The Python executable is configured or detected at runtime. Detection order:

1. `AUTOSPEC_PYTHON` environment variable
2. `paths.pythonExe` in `autospec_transfer_paths.m`
3. `python3` on `PATH`, if it can import Torch
4. `python` on `PATH`, if it can import Torch

## Python Packages

The Python environment used by `paths.pythonExe` must have: `torch`,  `numpy` 


## Conda Setup Example

One way to create a Python environment for this transfer package is:

```bash
conda create -n autospec_test python=3.11 -y
conda activate autospec_test
python -m pip install numpy torch
python -c "import numpy, torch; print('numpy', numpy.__version__); print('torch', torch.__version__)"
```

Then set `paths.pythonExe` in `autospec_transfer_paths.m` to the Python inside
that environment. On macOS/Linux this is usually:

```matlab
paths.pythonExe = "/path/to/miniconda3/envs/autospec_test/bin/python";
```

You can find the exact path after activating the environment with:

```bash
which python
```

By default, matrices are read from `test_matrices`, and outputs are written to
`output_data/experiment_<timestamp>_linsolve_model_10_layer`.

All default directories are configured in `autospec_transfer_paths.m`:

```matlab
paths.modelDir = fullfile(paths.rootDir, "pytorch_model");
paths.matlabHelpersDir = fullfile(paths.rootDir, "matlab_helpers");
paths.spectralProbeDir = paths.matlabHelpersDir;
paths.matricesDir = fullfile(paths.rootDir, "test_matrices");
paths.outputRootDir = fullfile(paths.rootDir, "output_data");
paths.pythonExe = "/path/to/env/bin/python";
```

Edit that file after transfer if the package folders or Torch-enabled Python
are in different locations.

## Test Matrices

The test matrices used by this package come from the
[SuiteSparse Matrix Collection](https://sparse.tamu.edu/) and one light transferable matrix representing discretized laplacian. 
The runner expects MATLAB files in `paths.matricesDir` named:

```text
<baseName>.mat
```

Each file must contain a SuiteSparse-style `Problem` struct with the sparse
matrix in `Problem.A`.

The matrices currently packaged or used by this example are:

| baseName | SuiteSparse matrix | Matrix ID |
| --- | --- | --- |
| `parabolic_fem` | `Wissgott/parabolic_fem` | `1853` |
| `FEM_3D_thermal2` | `Botonakis/FEM_3D_thermal2` | `1852` |
| `shipsec5` | `DNVS/shipsec5` | `1280` |
| `Fault_639` | `Janna/Fault_639` | `2543` |
| `Emilia_923` | `Janna/Emilia_923` | `2542` |

You can download them in a browser from:

```text
https://sparse.tamu.edu/Wissgott/parabolic_fem
https://sparse.tamu.edu/Botonakis/FEM_3D_thermal2
https://sparse.tamu.edu/DNVS/shipsec5
https://sparse.tamu.edu/Janna/Fault_639
https://sparse.tamu.edu/Janna/Emilia_923
```

Download the MATLAB format for each matrix and save or rename each file in
`paths.matricesDir` as `<baseName>.mat`.

If you have the SuiteSparse `ssget` MATLAB helper on your MATLAB path, you can
download and save the files directly:

```matlab
cd src/evaluation/evaluation_matlab
paths = autospec_transfer_paths();
if ~isfolder(paths.matricesDir)
    mkdir(paths.matricesDir);
end

matrices = {
    "parabolic_fem",    1853
    "FEM_3D_thermal2",  1852
    "shipsec5",         1280
    "Fault_639",        2543
    "Emilia_923",       2542
};

for i = 1:size(matrices, 1)
    baseName = matrices{i, 1};
    matrixId = matrices{i, 2};
    Problem = ssget(matrixId);
    save(fullfile(paths.matricesDir, baseName + ".mat"), "Problem", "-v7.3");
end
```
