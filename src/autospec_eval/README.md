# AutoSpec Auxiliary Python Evaluation

This package contains the auxiliary Python evaluation pipeline used by
`src/scripts/eval_autospec.sh`.

The code was adapted from the GNP repository, but the package namespace and
directory have been renamed to `autospec_eval` so the evaluation code sits
under the AutoSpec project structure:

```text
src/autospec_eval/
```

The evaluation shell script adds the repository `src/` directory to
`PYTHONPATH`, then runs:

```bash
python src/autospec_eval/run_suitesparse_evaluation.py
```

That preserves the previous import relationship from the old nested package
layout while using the AutoSpec-specific package name:

```python
import autospec_eval.problems
from autospec_eval.solver import GMRES, CG
from autospec_eval.precond import *
```
