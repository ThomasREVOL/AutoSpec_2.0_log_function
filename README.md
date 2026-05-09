# AutoSpec: A Neural Network Framework for Discovering Iterative Spectral Algorithms

## Installation
To start using AutoSpec, first create conda environment and install packages from `requirements.txt`:
```bash
conda create -n autospec python=3.10
conda activate autospec
pip install -r requirements.txt
```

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

### Step 3: Evaluation on Real-world Matrices
To apply the model from AutoSpec for PCG on real-world systems, we can run the evaluation script as follows:  

**First**, set the model checkpoint path inside line 15 of `eval_autospec.sh` to the desired checkpoint
```bash
export AUTOSPEC_INFERENCE_CHECKPOINT_PATH=<enter/the/checkpoints/path/for/trained/model>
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
