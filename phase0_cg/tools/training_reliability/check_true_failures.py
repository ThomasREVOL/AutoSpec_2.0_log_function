#!/usr/bin/env python3
"""
What is the TRUE failure rate of the trained embedding checkpoint, using the
corrected failure-counting formula (M1), on a fresh batch of synthetic
evaluation spectra?

Loads the existing model.pth once and runs a single forward pass, mirroring
train_linsolve_embedding.py's own per-epoch evaluation logic exactly, except
for the M1 fix. No training happens here.
"""
import sys
import torch

sys.path.insert(0, "src")

from model.model import aq_norm
from utils.generate_eigenspectrum import generate_linsolve
from utils.train_utils import compute_spectral_probe_input, set_seed
from evaluation.evaluation_python.autospec.inference import load_autospec_model

CHECKPOINT_PATH = (
    "checkpoints/randnla/preconditioned_richardson_iteration/"
    "recurr_model_normalize_max/dtype_single/linear_norm/ori_svals/"
    "sketch_dim_10/dataset_size_10000_train_dim_mixed/shift_0.0/"
    "iter_10_coeffs_5_norm_aq_2_randperm_nlayers_10/input_coeffs_False/"
    "optim_adamw/bs_500_epochs_1300/loss_log_ratio_exp_cond_8/"
    "cond_eps_1e-08_relative_True/"
    "lr_0.0005_schedule_cosine_warmup_0.1_wd_0.01/"
    "input_dim_5/hid_dim_16/seed_6000/embedding/"
    "loss_log_ratio_exp_cond_8/cond_relative_head_True/dtype_single/"
    "actual_iters_10/input_dim_20/head_optim_adamw/head_epochs_500/"
    "head_shift_0.0/lr_0.001/seed_42/model.pth"
)

# Fixed by the training configuration -- see the launcher scripts
EVAL_DIM = 500
SKETCH_DIM = 10
HEAD_INPUT_DIM = 20
L_IDX_1 = HEAD_INPUT_DIM + 10   # 30 -- large-end subspace width
L_IDX_2 = HEAD_INPUT_DIM + 20   # 40 -- small-end subspace width
ACTUAL_ITERS = 10               # T, matches BACKBONE_LAYERS
APPROX_TOL = 1e-4
NUM_BATCHES, BATCH_SIZE = 40, 32   # 1280 spectra, matches the original eval set size

# A DIFFERENT seed from training's 42 -- this is a genuinely independent
# batch, not a replay of what checkpoint selection already saw.
CHECK_SEED = 20260901

device = torch.device("cpu")

print(f"Loading checkpoint:\n  {CHECKPOINT_PATH}\n")
model = load_autospec_model(
    checkpoint_path=CHECKPOINT_PATH,
    degree=None, backbone_input_dim=None, num_coeffs=None,
    device=device,
)
model.eval()

print(f"Generating {NUM_BATCHES * BATCH_SIZE} fresh synthetic spectra (dim={EVAL_DIM}, seed={CHECK_SEED})...")
set_seed(CHECK_SEED)
test_dataset = generate_linsolve(
    num_batches=NUM_BATCHES, batch_size=BATCH_SIZE, dim=EVAL_DIM, device=device, shift_ratio=0.0
)
test_s_normalized = test_dataset.view(-1, EVAL_DIM).to(torch.float32)
n = test_s_normalized.shape[0]

print("Normalizing with aq_norm (mirrors the training-time evaluation setup)...")
base_rand_proj = torch.randn(EVAL_DIM, SKETCH_DIM) / (SKETCH_DIM ** 0.5)
base_theta = torch.randn(EVAL_DIM, SKETCH_DIM * 4) / ((SKETCH_DIM * 4) ** 0.5)
rand_proj = base_rand_proj.unsqueeze(0).expand(n, -1, -1)
theta = base_theta.unsqueeze(0).expand(n, -1, -1)
tmp_norm = aq_norm(test_s_normalized, rand_proj, theta)
test_s_normalized = test_s_normalized / tmp_norm.unsqueeze(1)

print("Building 80-value probes via subspace iteration (max_iters=50)...")
approx_eigs_test = compute_spectral_probe_input(
    test_s_normalized, HEAD_INPUT_DIM, max_iters=50,
    l_idx_1=L_IDX_1, l_idx_2=L_IDX_2, approx_tol=APPROX_TOL,
).to(torch.float32)

print("Running the trained model (approx_inference=True -- the real, learned combinator)...")
with torch.no_grad():
    X_final, coeffs_list, all_X, all_input_values = model(
        approx_eigs_test, test_s_normalized,
        approx_inference=True, actual_iters=ACTUAL_ITERS, normalize=True,
    )

autospec_pa = X_final * test_s_normalized
autospec_pa = autospec_pa / torch.max(torch.abs(autospec_pa), dim=1).values.unsqueeze(1)
autospec_residual_errors = torch.max(torch.abs(1 - autospec_pa), dim=1).values

# --- this is M1's fix: the correct comparison ---
num_failures = torch.sum(autospec_residual_errors > 1).item()

print()
print("=" * 60)
print(f"Samples evaluated:        {n}")
print(f"Mean residual error:      {autospec_residual_errors.mean().item():.6f}")
print(f"Median residual error:    {autospec_residual_errors.median().item():.6f}")
print(f"Max residual error:       {autospec_residual_errors.max().item():.6f}")
print(f"TRUE failure count (>1):  {num_failures}/{n}  ({100*num_failures/n:.2f}%)")
print("=" * 60)
