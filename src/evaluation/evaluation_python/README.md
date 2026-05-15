# AutoSpec Auxiliary Python Evaluation

This package contains the auxiliary Python evaluation pipeline used by
`src/scripts/eval_autospec.sh`.

The code was adapted from the [GNP](https://github.com/jiechenjiechen/GNP) repository, but the package namespace and
directory have been renamed so the evaluation code sits under the AutoSpec
project structure:

```text
src/evaluation/evaluation_python/
```

The evaluation shell script adds the repository `src/` directory to
`PYTHONPATH` and runs `run_suitesparse_evaluation.py` from this package.
From the repository root, the same entry point is:

```bash
python src/evaluation/evaluation_python/run_suitesparse_evaluation.py
```

The package import path is:

```python
import evaluation.evaluation_python.problems
from evaluation.evaluation_python.solver import GMRES, CG
from evaluation.evaluation_python.precond import *
```

## File Structure

```text
evaluation_python/
├── README.md
├── problems.py
├── run_suitesparse_evaluation.py
├── utils.py
├── autospec/
│   ├── compute_spectral_probe.py
│   └── inference.py
├── precond/
│   └── ...
└── solver/
    └── ...
```

- `README.md`: package overview and usage notes for the auxiliary evaluation code.
- `problems.py`: synthetic matrix/problem generators used by the evaluation runner.
- `run_suitesparse_evaluation.py`: main SuiteSparse evaluation entry point; loads matrices, builds solvers/preconditioners, runs experiments, and writes summaries/plots.
- `utils.py`: shared matrix loading, scaling, sparse conversion, and helper utilities.
- `autospec/`: AutoSpec-specific spectral probing and coefficient inference.
- `autospec/compute_spectral_probe.py`: Lanczos-based spectral probe construction for model inputs.
- `autospec/inference.py`: loads the unified AutoSpec model from `src/model/model.py` and infers polynomial coefficients from probes or matrices.
- `precond/`: preconditioner implementations used by the evaluation runner. Includes first-level preconditioners such as Jacobi, Block Jacobi, AMG, Incomplete Cholesky/ILU, and second-level polynomial preconditioners, including Chebyshev polynomial and **AutoSpec** classes.
- `solver/`: iterative linear solver implementations, including CG and GMRES, used by the evaluation runner.
