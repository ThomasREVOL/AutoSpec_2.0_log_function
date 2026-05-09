# AutoSpec: A Neural Network Framework for Discovering Iterative Spectral Algorithms

## Installation
To start using AutoSpec training and the auxiliary Python evaluation pipeline,
first create conda environment and install packages from `requirements.txt`:
```bash
conda create -n autospec python=3.10
conda activate autospec
pip install -r requirements.txt
```

## Repository Layout

- `src/` contains the Python AutoSpec training code.
- `src/autospec_eval/` contains the auxiliary Python evaluation implementation
  adapted from the GNP codebase.
- `checkpoints/` contains the packaged Python training/evaluation checkpoint.
- `evaluation/matlab/AutoSpec_experiments_transfer/` contains the primary MATLAB
  evaluation package. This MATLAB workflow is the preferred hardware-efficient
  evaluation setup.
- `evaluation/README.md` summarizes both evaluation implementations.

## Training Neural Network Engine for Linear Systems

### Step 1: Training Backbone Model (Pre-training)
To run the training script for the backbone model, simply run the following command:
```bash
CUDA_VISIBLE_DEVICES=0 bash ./src/scripts/train_linsolve_backbone.sh
```
You can also specify hyperparameters in `train_linsolve_backbone.sh`, such as `lr`, 'epochs', `loss`, `input_dim`, `num_coeffs`, etc. The current configurations are set to the hyperparameters for training a good backbone model, which can be further tuned for better performance. 

### Step 2: Training Embedding Layer (Post-training)
To run the training script for the embedding layer, simply run the following command:
```bash
CUDA_VISIBLE_DEVICES=0 bash ./src/scripts/train_linsolve_decision_head.sh
```
Same as the backbone training script, you can also specify hyperparameters in `train_linsolve_decision_head.sh`. The current configurations are set to the hyperparameters for training a good embedding layer, which can be further tuned for better performance.

## Evaluation

### Primary MATLAB Evaluation

The primary hardware-efficient evaluation setup is the MATLAB transfer package:

```matlab
cd evaluation/matlab/AutoSpec_experiments_transfer
experimentDirs = main();
```

The MATLAB package is self-contained and preserves its original structure:
`experiments/`, `matlab_helpers/`, `pytorch_model/`, and `test_matrices/`.
It uses MATLAB for the solver experiments and calls a small PyTorch inference
script for AutoSpec coefficients.

The Python executable used by MATLAB is detected in this order:

1. `AUTOSPEC_PYTHON` environment variable
2. `paths.pythonExe` in `evaluation/matlab/AutoSpec_experiments_transfer/autospec_transfer_paths.m`
3. `python3` on `PATH`, if it can import Torch
4. `python` on `PATH`, if it can import Torch

For details, see `evaluation/matlab/AutoSpec_experiments_transfer/README.md`.

### Auxiliary Python Evaluation

The Python evaluation setup is kept as an auxiliary implementation for users who
want a pure-Python SuiteSparse workflow. To apply the model from AutoSpec for PCG
on real-world systems, run the evaluation script as follows:  

**First**, use the packaged checkpoint or override it with the desired checkpoint:
```bash
export AUTOSPEC_INFERENCE_CHECKPOINT_PATH=/path/to/trained/model.pth
```
An already-trained checkpoint is available at `./checkpoints/linsolve_model_10_layer.pth`.  

**Second**, run the evaluation script as follows:
```bash
bash ./src/scripts/eval_autospec.sh <matrix_name> <first_level_preconditioner> <autospec_probe_iters> <max_iters> <seed>
```
where
- `<matrix_name>` is the name of the matrix in the matrix name from SuiteSparse (e.g., `Schmid/thermal2`).
- `<first_level_preconditioner>` is the first level preconditioner used for PCG, e.g., `jacobi`, `amg`, or simply `identity` if no preconditioning is desired.
- `<autospec_probe_iters>` is the number of iterations for the AutoSpec spectral probe (50 or 200).
- `<max_iters>` is the maximum number of iterations for the CG solver (e.g., 500).

As an example, 
```bash
bash ./src/scripts/eval_autospec.sh Schmid/thermal2 jacobi 200 2000 42
```

## Acknowledgement
We'd like to thank the creators of the [GNP](https://github.com/jiechenjiechen/GNP) codebase, which we followed for our python implementation of the evaluation pipeline on SuiteSparse matrix collection.
