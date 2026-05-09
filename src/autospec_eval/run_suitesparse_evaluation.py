# Run AutoSpec auxiliary SuiteSparse solver/preconditioner evaluation.
#
# Example usage (on a GPU machine):
#
#   python run_suitesparse_evaluation.py --location ~/data/SuiteSparse/ssget/mat --problem VanVelzen/std1_Jac3 --preconditioners gnp gmres ilu amg jacobi --epochs 2000 --num_workers 4
#
# The code currently supports the following scenarios:
#
#   1. GMRES or CG without preconditioner
#   2. FGMRES (GMRES preconditioned by GMRES)
#   3. GMRES/CG preconditioned by ILU/AMG/AMG_AIR/Jacobi/BlockJacobi/Neumann/GNP
#
# By default, only scenario 1 is computed. To compute other scenarios,
# use the --precondtioners option. Type
#
#   python run_suitesparse_evaluation.py -h
#
# for detailed use of the code.
#
# TODO:
#
#   - Support mps
#   - Support float16 and bfloat16
#   - Support RHS from Suitesparse problem

import os
import sys

EVAL_RUNNER_DIR = os.path.dirname(os.path.abspath(__file__))
AUTOSPEC_SRC_DIR = os.path.abspath(os.path.join(EVAL_RUNNER_DIR, '..'))
if AUTOSPEC_SRC_DIR not in sys.path:
    sys.path.insert(0, AUTOSPEC_SRC_DIR)

os.chdir(EVAL_RUNNER_DIR)

import json
import time
import random
from types import SimpleNamespace
import numpy as np
import torch
import inspect
import argparse
import warnings
from pathlib import Path
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Times New Roman'
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter

import matplotlib as mpl
mpl.rcParams['mathtext.fontset'] = 'stix'   # 'dejavusans', 'dejavuserif', 'cm', 'stix', 'stixsans'
mpl.rcParams['mathtext.rm'] = 'STIXGeneral' # roman
mpl.rcParams['mathtext.it'] = 'STIXGeneral:italic'
mpl.rcParams['mathtext.bf'] = 'STIXGeneral:bold'

FIGURE_DPI = 400
FIGURE_SIZE = (4, 3)
AXIS_LABEL_FONTSIZE = 20
TICK_FONTSIZE = 20
LEGEND_FONTSIZE = 12
METHOD_COLORS = {
    'baseline': [0.0, 0.447, 0.741],
    'scipy_cg': [0.494, 0.184, 0.556],
    'gmres': [0.466, 0.674, 0.188],
    'ilu': [0.301, 0.745, 0.933],
    'amg': [0.635, 0.078, 0.184],
    'amg_air': [0.75, 0.4, 0.4],
    'jacobi': [0.6, 0.6, 0.6],
    'bjacobi': [0.3, 0.3, 0.3],
    'neumann': [0.1, 0.5, 0.85],
    'chebyshev': [0.929, 0.694, 0.125],
    'autospec': [0.85, 0.325, 0.098],
    'gnp': [0.2, 0.6, 0.5],
}

from scipy import sparse, linalg as sla
from scipy.sparse import linalg as spla

import autospec_eval.problems as syn_problems
from autospec_eval.problems import *
from autospec_eval.solver import GMRES, CG
from autospec_eval.precond import *
from autospec_eval.autospec import (
    DEFAULT_CHECKPOINT_PATH, compute_spectral_probe,
    build_model_input_from_probe, infer_coefficients_from_model_input,
    infer_coefficients_from_matrix, infer_coefficients_from_probe_file,
    load_model_input_from_probe_file,
)
from autospec_eval.nn import ResGCN
from autospec_eval.utils import scale_A_by_spectral_radius, load_suitesparse, extract_diagonal


#-----------------------------------------------------------------------------
def load_autospec_coeffs(coeffs_file):
    loaded = np.load(coeffs_file, allow_pickle=True)

    # Backward compatibility: older files store the coefficient array directly.
    if isinstance(loaded, np.ndarray) and loaded.dtype != object:
        return loaded, 1.0

    if isinstance(loaded, np.ndarray) and loaded.shape == ():
        loaded = loaded.item()

    if not isinstance(loaded, dict):
        raise ValueError(
            f'Unsupported AutoSpec coefficient file format in {coeffs_file}.')

    if 'coeffs' not in loaded:
        raise KeyError(
            f'AutoSpec coefficient file {coeffs_file} is missing "coeffs".')

    scaling_factor = loaded.get('scaling_factor', 1.0)
    return loaded['coeffs'], float(scaling_factor)


#-----------------------------------------------------------------------------
def find_existing_autospec_probe_file(probe_dir, file_name):
    for suffix in ['.npy', '.pt', '.mat']:
        probe_file = os.path.join(probe_dir, f'{file_name}{suffix}')
        if os.path.exists(probe_file):
            return probe_file
    raise FileNotFoundError(
        f'AutoSpec spectral probe file not found for base name {file_name} '
        f'in {probe_dir}. Expected one of .npy, .pt, or .mat.')


#-----------------------------------------------------------------------------
def output_directory_has_existing_artifacts(out_dir, out_file_prefix):
    artifact_suffixes = ('.json', '.png')
    prefix = out_file_prefix or ''
    for artifact_path in Path(out_dir).iterdir():
        if not artifact_path.is_file():
            continue
        if artifact_path.suffix.lower() not in artifact_suffixes:
            continue
        if prefix and not artifact_path.name.startswith(prefix):
            continue
        return True
    return False


#-----------------------------------------------------------------------------
def load_existing_output_artifacts(out_file_prefix_with_path):
    summary = {}
    stats_arrays = {}

    summary_path = out_file_prefix_with_path + 'summary.json'
    if os.path.exists(summary_path):
        with open(summary_path, 'r') as f:
            summary = json.load(f)
        print(f'Loaded existing summary from {summary_path}')

    stats_path = out_file_prefix_with_path + 'stats.npz'
    if os.path.exists(stats_path):
        with np.load(stats_path, allow_pickle=False) as loaded:
            stats_arrays = {key: loaded[key] for key in loaded.files}
        print(f'Loaded existing statistics from {stats_path}')

    return summary, stats_arrays


#-----------------------------------------------------------------------------
def merge_output_artifacts(existing_summary, existing_stats_arrays,
                           summary, stats_arrays):
    merged_summary = dict(existing_summary)
    merged_summary.update(summary)

    merged_stats_arrays = dict(existing_stats_arrays)
    merged_stats_arrays.update(stats_arrays)

    preconditioners = []
    for source in (existing_summary.get('preconditioners'),
                   summary.get('preconditioners')):
        if source is None:
            continue
        for preconditioner in source:
            if preconditioner not in preconditioners:
                preconditioners.append(preconditioner)
    if preconditioners:
        merged_summary['preconditioners'] = preconditioners

    return merged_summary, merged_stats_arrays


#-----------------------------------------------------------------------------
def preconditioner_result_key(preconditioner):
    result_keys = {
        'gmres': 'hist_rel_res_fgmres',
        'ilu': 'hist_rel_res_ilu',
        'amg': 'hist_rel_res_amg',
        'amg_air': 'hist_rel_res_amg_air',
        'jacobi': 'hist_rel_res_jacobi',
        'bjacobi': 'hist_rel_res_bjacobi',
        'neumann': 'hist_rel_res_neumann',
        'chebyshev': 'hist_rel_res_chebyshev',
        'autospec': 'hist_rel_res_autospec',
        'gnp': 'hist_rel_res_gnp',
    }
    return result_keys[preconditioner]


#-----------------------------------------------------------------------------
def existing_run_has_requested_records(preconditioners, existing_stats_arrays):
    if preconditioners is None:
        return 'hist_rel_res' in existing_stats_arrays

    return all(
        preconditioner_result_key(preconditioner) in existing_stats_arrays
        for preconditioner in preconditioners)


#-----------------------------------------------------------------------------
def missing_preconditioner_records(preconditioners, existing_stats_arrays):
    if preconditioners is None:
        return None

    return [
        preconditioner for preconditioner in preconditioners
        if preconditioner_result_key(preconditioner) not in existing_stats_arrays
    ]


#-----------------------------------------------------------------------------
def save_convergence_plots_from_stats(stats_arrays, summary,
                                      out_file_prefix_with_path):
    baseline_label = (
        f"baseline ({summary.get('autospec_B', 'identity')})"
        if summary.get('baseline_uses_autospec_B') else 'no precond')
    method_specs = [
        ('hist_rel_res', 'hist_time', 'hist_iters',
         METHOD_COLORS['baseline'], '-', baseline_label),
        ('hist_rel_res_scipy_cg', 'hist_time_scipy_cg',
         'hist_iters_scipy_cg', METHOD_COLORS['scipy_cg'], '--',
         'SciPy CG + baseline B'
         if summary.get('baseline_uses_autospec_B') else 'SciPy CG'),
        ('hist_rel_res_fgmres', 'hist_time_fgmres', 'hist_iters_fgmres',
         METHOD_COLORS['gmres'], '-', "precond'ed by GMRES"),
        ('hist_rel_res_ilu', 'hist_time_ilu', 'hist_iters_ilu',
         METHOD_COLORS['ilu'], '-', 'ILU'),
        ('hist_rel_res_amg', 'hist_time_amg', 'hist_iters_amg',
         METHOD_COLORS['amg'], '-', 'AMG'),
        ('hist_rel_res_amg_air', 'hist_time_amg_air', 'hist_iters_amg_air',
         METHOD_COLORS['amg_air'], '-', 'AMG_AIR'),
        ('hist_rel_res_jacobi', 'hist_time_jacobi', 'hist_iters_jacobi',
         METHOD_COLORS['jacobi'], '-', 'Jacobi'),
        ('hist_rel_res_bjacobi', 'hist_time_bjacobi', 'hist_iters_bjacobi',
         METHOD_COLORS['bjacobi'], '-', 'Block Jacobi'),
        ('hist_rel_res_neumann', 'hist_time_neumann', 'hist_iters_neumann',
         METHOD_COLORS['neumann'], '-', 'Neumann'),
        ('hist_rel_res_chebyshev', 'hist_time_chebyshev',
         'hist_iters_chebyshev', METHOD_COLORS['chebyshev'], '-',
         'Chebyshev'),
        ('hist_rel_res_autospec', 'hist_time_autospec',
         'hist_iters_autospec', METHOD_COLORS['autospec'], '-', 'AutoSpec'),
        ('hist_rel_res_scipy_cg_autospec',
         'hist_time_scipy_cg_autospec',
         'hist_iters_scipy_cg_autospec', METHOD_COLORS['autospec'], '--',
         'SciPy CG + AutoSpec'),
        ('hist_rel_res_gnp', 'hist_time_gnp', 'hist_iters_gnp',
         METHOD_COLORS['gnp'], '-', 'GNP'),
    ]

    for use_time, xlabel, suffix in [
        (False, 'Solver Iteration', 'solver.png'),
        (True, 'Time (seconds)', 'time.png'),
    ]:
        plt.figure()
        for rel_key, time_key, iter_key, color, linestyle, label in method_specs:
            if rel_key not in stats_arrays:
                continue
            y = stats_arrays[rel_key]
            if use_time and time_key in stats_arrays:
                x = stats_arrays[time_key]
            elif iter_key in stats_arrays:
                x = stats_arrays[iter_key]
            else:
                x = np.arange(len(y), dtype=np.int64)
            plt.plot(x, y, color=color, linestyle=linestyle, label=label)
        style_convergence_axis(xlabel)
        plt.legend(fontsize=LEGEND_FONTSIZE)
        plt.tight_layout()
        full_path = out_file_prefix_with_path + suffix
        plt.savefig(full_path, dpi=FIGURE_DPI)
        print(f'Merged figure saved in {full_path}')


#-----------------------------------------------------------------------------
def save_autospec_inference_artifacts(model_input, coeffs, scaling_factor,
                                      out_file_prefix_with_path):
    probe_array = torch.as_tensor(model_input).detach().cpu().numpy()
    coeffs_array = np.asarray(coeffs)

    probe_path = out_file_prefix_with_path + 'autospec_input_spectral_probe.npy'
    coeffs_path = out_file_prefix_with_path + 'autospec_inferred_coeffs.npy'

    np.save(probe_path, probe_array)
    np.save(coeffs_path, {
        'coeffs': coeffs_array,
        'scaling_factor': scaling_factor,
    })

    print(f'AutoSpec input spectral probe saved in {probe_path}')
    print(f'AutoSpec inferred coefficients saved in {coeffs_path}')


#-----------------------------------------------------------------------------
def apply_symmetric_diagonal_scaling(A, b):
    diag = extract_diagonal(A)
    if torch.any(diag <= 0):
        raise ValueError('Symmetric diagonal scaling requires all diagonal '
                         'entries of A to be positive.')

    inv_sqrt_diag = torch.rsqrt(diag)

    if A.layout == torch.sparse_csc:
        A_coo = A.to_sparse_coo().coalesce()
        indices = A_coo.indices()
        values = A_coo.values()
        scaled_values = (
            inv_sqrt_diag[indices[0]] * values * inv_sqrt_diag[indices[1]])
        A_scaled = torch.sparse_coo_tensor(
            indices, scaled_values, A.shape,
            dtype=A.dtype, device=A.device).coalesce().to_sparse_csc()
    elif A.layout == torch.strided:
        A_scaled = inv_sqrt_diag[:, None] * A * inv_sqrt_diag[None, :]
    else:
        raise NotImplementedError(
            'A must be either torch.sparse_csc_tensor or torch.tensor')

    b_scaled = inv_sqrt_diag * b
    return A_scaled, b_scaled


#-----------------------------------------------------------------------------
def incomplete_cholesky_zero_fill(spA):
    spA = sparse.csr_array(spA)
    n = spA.shape[0]
    lower = sparse.tril(spA, format='csr')

    row_data = []
    for i in range(n):
        start, end = lower.indptr[i], lower.indptr[i + 1]
        cols = lower.indices[start:end]
        vals = lower.data[start:end]
        row_data.append({int(j): float(v) for j, v in zip(cols, vals)})

    L_rows = [dict() for _ in range(n)]
    for i in range(n):
        lower_cols = sorted(j for j in row_data[i] if j < i)
        for j in lower_cols:
            value = row_data[i][j]
            left_row = L_rows[i]
            right_row = L_rows[j]
            if len(left_row) <= len(right_row):
                keys = [k for k in left_row if k < j and k in right_row]
            else:
                keys = [k for k in right_row if k < j and k in left_row]
            for k in keys:
                value -= left_row[k] * right_row[k]

            diag = L_rows[j].get(j)
            if diag is None or diag <= 0:
                raise ValueError(
                    'IChol preprocessing failed because the intermediate '
                    'factor is not positive definite.')
            L_rows[i][j] = value / diag

        diag_value = row_data[i].get(i, 0.0)
        for k, value in L_rows[i].items():
            if k < i:
                diag_value -= value * value
        if diag_value <= 0:
            raise ValueError(
                'IChol preprocessing requires an SPD matrix; encountered a '
                f'non-positive pivot at row {i}.')
        L_rows[i][i] = np.sqrt(diag_value)

    indptr = [0]
    indices = []
    data = []
    for i, row in enumerate(L_rows):
        cols = sorted(row)
        indices.extend(cols)
        data.extend(row[j] for j in cols)
        indptr.append(len(indices))

    return sparse.csr_array(
        (np.asarray(data, dtype=np.float64),
         np.asarray(indices, dtype=np.int32),
         np.asarray(indptr, dtype=np.int32)),
        shape=spA.shape)


#-----------------------------------------------------------------------------
def apply_ichol_preprocessing(A, b):
    A_cpu = A.to('cpu')
    b_cpu = b.detach().to('cpu').numpy()

    if A_cpu.layout == torch.sparse_csc:
        n = A_cpu.shape[0]
        spA = sparse.csc_array(
            (A_cpu.values().numpy(),
             A_cpu.row_indices().numpy(),
             A_cpu.ccol_indices().numpy()),
            shape=(n, n))
        L = incomplete_cholesky_zero_fill(spA).toarray()
        A_dense = spA.toarray()
    elif A_cpu.layout == torch.strided:
        A_dense = A_cpu.numpy()
        L = np.linalg.cholesky(A_dense)
    else:
        raise NotImplementedError(
            'A must be either torch.sparse_csc_tensor or torch.tensor')

    transformed_A = sla.solve_triangular(
        L, A_dense, lower=True, check_finite=False)
    transformed_A = sla.solve_triangular(
        L, transformed_A.T, lower=True, check_finite=False).T
    transformed_b = sla.solve_triangular(
        L, b_cpu, lower=True, check_finite=False)

    A_out = torch.from_numpy(transformed_A).to(A.device).to(A.dtype)
    b_out = torch.from_numpy(transformed_b).to(b.device).to(b.dtype)
    return A_out, b_out


#-----------------------------------------------------------------------------
def parse_optional_float(value):
    if value is None:
        return None

    if isinstance(value, (float, int)):
        return float(value)

    value = str(value).strip().lower()
    if value in ['none', 'null', 'off', 'false']:
        return None

    return float(value)


#-----------------------------------------------------------------------------
def style_convergence_axis(xlabel):
    plt.yscale('log')
    plt.xlabel(xlabel, fontsize=AXIS_LABEL_FONTSIZE)
    plt.ylabel('Relative Residual', fontsize=AXIS_LABEL_FONTSIZE)
    plt.ylim([1.e-10, 1.e+02])
    plt.xticks(fontsize=TICK_FONTSIZE)
    plt.yticks([1e0, 1e-5, 1e-10], fontsize=TICK_FONTSIZE)
    plt.gca().yaxis.set_minor_locator(
        LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    plt.gca().yaxis.set_minor_formatter(NullFormatter())
    plt.grid(True, which='minor', linestyle=':', linewidth=0.5, alpha=0.3)
    plt.grid(True, which='major', linestyle='--', linewidth=0.5, alpha=0.5)
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)


#-----------------------------------------------------------------------------
def format_float_tag(value):
    if value is None:
        return 'none'

    return np.format_float_positional(
        float(value), trim='-', fractional=False).replace('.', 'p')


#-----------------------------------------------------------------------------
def first_iters_below_rel_res(hist_rel_res, threshold=1e-10):
    hist_rel_res = np.asarray(hist_rel_res, dtype=np.float64)
    below = np.nonzero(hist_rel_res <= threshold)[0]
    if below.size == 0:
        return None
    return int(below[0])


#-----------------------------------------------------------------------------
def torch_matrix_to_scipy(A):
    A_cpu = A.to('cpu')

    if A_cpu.layout == torch.sparse_csc:
        n = A_cpu.shape[0]
        return sparse.csc_array(
            (A_cpu.values().numpy(),
             A_cpu.row_indices().numpy(),
             A_cpu.ccol_indices().numpy()),
            shape=(n, n))

    if A_cpu.layout == torch.strided:
        return A_cpu.numpy()

    raise NotImplementedError(
        'A must be either torch.sparse_csc_tensor or torch.tensor')


#-----------------------------------------------------------------------------
def run_scipy_cg(A, b, max_iters, timeout, rtol, M=None, cg_restart=1e-8):
    spA = torch_matrix_to_scipy(A)
    b_np = b.detach().to('cpu').numpy()
    x0 = np.zeros_like(b_np)
    last_x = x0.copy()
    norm_b = np.linalg.norm(b_np)
    has_restarted = False

    hist_abs_res = []
    hist_rel_res = []
    hist_time = []
    tic = time.time()

    class RestartCG(Exception):
        pass

    def append_residual(xk):
        residual = b_np - spA @ xk
        abs_res = np.linalg.norm(residual)
        rel_res = 0.0 if norm_b == 0 else abs_res / norm_b
        hist_abs_res.append(float(abs_res))
        hist_rel_res.append(float(rel_res))
        hist_time.append(time.time() - tic)
        return float(rel_res)

    initial_rel_res = append_residual(x0)
    if initial_rel_res < rtol:
        return x0, 0, hist_abs_res, hist_rel_res, hist_time

    def run_phase(x_start, maxiter_phase, record_initial):
        nonlocal last_x, has_restarted
        last_x = np.array(x_start, copy=True)
        if record_initial:
            rel_res0 = append_residual(last_x)
            if rel_res0 < rtol:
                return last_x, 0

        def callback(xk):
            nonlocal last_x, has_restarted
            last_x = np.array(xk, copy=True)
            rel_res = append_residual(xk)
            if timeout is not None and hist_time[-1] >= timeout:
                raise TimeoutError
            if cg_restart is not None and (not has_restarted) and \
               rel_res < cg_restart and rel_res >= rtol:
                has_restarted = True
                raise RestartCG

        cg_kwargs = {
            'A': spA,
            'b': b_np,
            'x0': x_start,
            'M': M,
            'maxiter': maxiter_phase,
            'callback': callback,
        }
        if 'rtol' in inspect.signature(spla.cg).parameters:
            cg_kwargs['rtol'] = rtol
            cg_kwargs['atol'] = 0.0
        else:
            cg_kwargs['tol'] = rtol

        x, info = spla.cg(**cg_kwargs)
        final_abs_res = np.linalg.norm(b_np - spA @ x)
        if np.isclose(hist_abs_res[-1], final_abs_res) is False:
            append_residual(x)
        return x, info

    try:
        x, info = run_phase(x0, max_iters, record_initial=False)
    except RestartCG:
        remaining_iters = None if max_iters is None else max_iters - (len(hist_rel_res) - 1)
        if remaining_iters is not None and remaining_iters <= 0:
            x = last_x
            info = max_iters
        else:
            try:
                x, info = run_phase(last_x, remaining_iters, record_initial=False)
            except TimeoutError:
                x = last_x
                info = 'timeout'
    except TimeoutError:
        x = last_x
        info = 'timeout'
    else:
        if x is None:
            x = np.zeros_like(b_np)
        return x, info, hist_abs_res, hist_rel_res, hist_time

    if x is None:
        x = np.zeros_like(b_np)

    return x, info, hist_abs_res, hist_rel_res, hist_time


#-----------------------------------------------------------------------------
def run_scipy_cg_no_precond(A, b, max_iters, timeout, rtol, cg_restart=1e-8):
    return run_scipy_cg(
        A, b, max_iters=max_iters, timeout=timeout, rtol=rtol, M=None,
        cg_restart=cg_restart)


#-----------------------------------------------------------------------------
def preconditioner_to_linear_operator(M, A, vec_dtype):
    if M is None:
        return None
    if hasattr(M, 'as_linear_operator'):
        return M.as_linear_operator()

    if vec_dtype == torch.float32:
        np_dtype = np.float32
    elif vec_dtype == torch.float64:
        np_dtype = np.float64
    else:
        raise TypeError(f'Unsupported vector dtype {vec_dtype}.')

    n = A.shape[0]

    def matvec(x):
        x = np.asarray(x, dtype=np_dtype).reshape(-1)
        x_t = torch.from_numpy(x).to(A.device).to(vec_dtype)
        z_t = M.apply(x_t)
        return z_t.detach().cpu().numpy().astype(np_dtype, copy=False)

    return spla.LinearOperator((n, n), matvec=matvec, dtype=np_dtype)


#-----------------------------------------------------------------------------
def load_torch_state_dict(checkpoint_path, device):
    try:
        loaded = torch.load(
            checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        loaded = torch.load(checkpoint_path, map_location=device)

    if isinstance(loaded, dict) and 'state_dict' in loaded:
        loaded = loaded['state_dict']
    if not isinstance(loaded, dict):
        raise ValueError(
            f'Checkpoint {checkpoint_path} does not contain a state dict.')
    return loaded


#-----------------------------------------------------------------------------
def infer_resgcn_config_from_state_dict(state_dict):
    skip_indices = []
    for key in state_dict:
        if key.startswith('skip.') and key.endswith('.weight'):
            parts = key.split('.')
            if len(parts) >= 3 and parts[1].isdigit():
                skip_indices.append(int(parts[1]))

    if not skip_indices:
        raise ValueError('Could not infer ResGCN depth from checkpoint.')

    first_weight = next(
        value for value in state_dict.values() if torch.is_tensor(value))
    hidden = int(state_dict['mlp_initial.lin.0.weight'].shape[0])
    embed = int(state_dict['skip.0.weight'].shape[0])
    num_layers = max(skip_indices) + 1

    return SimpleNamespace(
        num_layers=num_layers,
        embed=embed,
        hidden=hidden,
        dtype=first_weight.dtype,
    )


#-----------------------------------------------------------------------------
def find_summary_for_checkpoint(checkpoint_path):
    checkpoint_dir = Path(checkpoint_path).resolve().parent
    for summary_path in sorted(checkpoint_dir.glob('*summary.json')):
        try:
            with open(summary_path, 'r') as f:
                summary = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        recorded_model = summary.get('gnp_model_file')
        if recorded_model is None:
            continue
        recorded_model_path = Path(os.path.expanduser(recorded_model))
        if not recorded_model_path.is_absolute():
            recorded_model_path = (summary_path.parent /
                                   recorded_model_path).resolve()
        if os.path.abspath(recorded_model_path) == os.path.abspath(checkpoint_path):
            return summary
    return None


#-----------------------------------------------------------------------------
def find_local_gnp_checkpoint(problem, rhs, search_dir, seed=None):
    search_root = Path(search_dir).expanduser().resolve()
    if not search_root.exists():
        raise FileNotFoundError(
            f'Local GNP checkpoint search directory does not exist: '
            f'{search_root}')

    summaries = []
    for summary_path in search_root.rglob('*summary.json'):
        try:
            with open(summary_path, 'r') as f:
                summary = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        if summary.get('problem') != problem or summary.get('rhs') != rhs:
            continue

        model_file = summary.get('gnp_model_file')
        if model_file is None:
            continue

        model_path = Path(os.path.expanduser(model_file))
        if not model_path.is_absolute():
            model_path = (summary_path.parent / model_path).resolve()
        if not model_path.exists():
            continue

        path_text = str(summary_path.parent)
        seed_score = 1 if seed is not None and f'seed_{seed}' in path_text else 0
        summaries.append((
            seed_score,
            model_path.stat().st_mtime,
            str(model_path),
            summary,
        ))

    if summaries:
        _, _, model_path, summary = max(summaries)
        return model_path, summary

    file_prefix = f'{problem.replace("/", "_")}_{rhs}_'
    checkpoints = []
    for checkpoint_path in search_root.rglob('*.pt'):
        if checkpoint_path.name.startswith(file_prefix):
            path_text = str(checkpoint_path.parent)
            seed_score = 1 if seed is not None and f'seed_{seed}' in path_text else 0
            checkpoints.append((
                seed_score,
                checkpoint_path.stat().st_mtime,
                str(checkpoint_path.resolve()),
            ))

    if checkpoints:
        _, _, checkpoint_path = max(checkpoints)
        return checkpoint_path, None

    raise FileNotFoundError(
        f'Could not find a local GNP checkpoint for problem={problem}, '
        f'rhs={rhs} under {search_root}')


#-----------------------------------------------------------------------------
def build_gnp_from_checkpoint(A, args, device, checkpoint_path=None,
                              role='GNP'):
    if checkpoint_path is None:
        checkpoint_path = args.autospec_B_gnp_model_file
    if checkpoint_path is None:
        checkpoint_path = args.model_file

    summary = None
    if checkpoint_path is None:
        checkpoint_path, summary = find_local_gnp_checkpoint(
            args.problem, args.rhs, args.autospec_B_gnp_search_dir,
            seed=args.seed)
        print(f'Using local checkpoint for {role}: {checkpoint_path}')
    else:
        checkpoint_path = os.path.abspath(os.path.expanduser(checkpoint_path))

    state_dict = load_torch_state_dict(checkpoint_path, device)
    if summary is None:
        summary = find_summary_for_checkpoint(checkpoint_path)

    inferred = infer_resgcn_config_from_state_dict(state_dict)
    scale_input = not args.disable_scale_input
    if summary is not None and 'gnp_training_scale_input' in summary:
        scale_input = bool(summary['gnp_training_scale_input'])

    net = ResGCN(
        A, inferred.num_layers, inferred.embed, inferred.hidden,
        args.drop_rate, scale_input=scale_input,
        dtype=inferred.dtype).to(device)
    net.load_state_dict(state_dict)

    training_data = args.training_data
    m = args.m
    if summary is not None:
        training_data = summary.get('gnp_training_data', training_data)
        m = int(summary.get('gnp_training_krylov_dim', m))

    return GNP(A, training_data, m, net, device), checkpoint_path


#-----------------------------------------------------------------------------
def estimate_gnp_psd_diagnostic(M, A, num_probes=16, seed=42):
    n = A.shape[0]
    probe_dim = min(num_probes, n)
    fork_devices = [A.device] if A.device.type == 'cuda' else []

    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        Q = torch.randn(
            n, probe_dim, dtype=A.dtype, device=A.device)
        Q, _ = torch.linalg.qr(Q, mode='reduced')

    Z = torch.empty_like(Q)
    for j in range(probe_dim):
        Z[:, j] = M.apply(Q[:, j])

    H = Q.T @ Z
    H_sym = 0.5 * (H + H.T)
    eigvals = torch.linalg.eigvalsh(H_sym)
    quadratic_forms = torch.sum(Q * Z, dim=0)
    symmetry_defect = torch.linalg.norm(H - H.T)
    relative_symmetry_defect = symmetry_defect / max(
        torch.linalg.norm(H).item(), torch.finfo(H.dtype).eps)

    return SimpleNamespace(
        projected_matrix=H.detach().cpu(),
        projected_matrix_sym=H_sym.detach().cpu(),
        eigvals=eigvals.detach().cpu(),
        min_eig_estimate=float(eigvals[0].item()),
        min_quadratic_form=float(torch.min(quadratic_forms).item()),
        max_quadratic_form=float(torch.max(quadratic_forms).item()),
        symmetry_defect=float(symmetry_defect.item()),
        relative_symmetry_defect=float(relative_symmetry_defect),
        num_probes=int(probe_dim),
        seed=int(seed),
    )


#-----------------------------------------------------------------------------
def solve_with_selected_solver(A, b, M, args, solver=None, progress_bar=True,
                               use_autospec=False):
    if args.solver == 'cg' and not args.use_custom_cg:
        M_scipy = preconditioner_to_linear_operator(M, A, b.dtype)
        return run_scipy_cg(
            A, b, max_iters=args.max_iters, timeout=args.timeout,
            rtol=args.rtol, M=M_scipy, cg_restart=args.cg_restart)

    if args.solver == 'cg':
        return solver.solve(
            A, b, M=M, restart=args.restart, max_iters=args.max_iters,
            timeout=args.timeout, rtol=args.rtol, progress_bar=progress_bar,
            use_autospec=use_autospec, cg_restart=args.cg_restart)

    return solver.solve(
        A, b, M=M, restart=args.restart, max_iters=args.max_iters,
        timeout=args.timeout, rtol=args.rtol, progress_bar=progress_bar,
        cg_restart=args.cg_restart)


def build_autospec_B(A, args, out_file_prefix_with_path, device):
    if args.autospec_B == 'identity':
        return None
    if args.autospec_B == 'diag_inv' or args.autospec_B == 'jacobi':
        return Jacobi(A)
    if args.autospec_B == 'ilu':
        if args.ilu_factors_file is not None:
            return ILU(A, args.ilu_factors_file, False,
                       fill_factor=args.fill_factor)
        full_path = out_file_prefix_with_path + 'autospec_B_ilu.pkl'
        return ILU(A, full_path if args.save_ilu_factors else None,
                   args.save_ilu_factors, fill_factor=args.fill_factor)
    if args.autospec_B == 'ichol':
        try:
            M = IChol(A, problem_name=args.problem)
        except ValueError as exc:
            print(f'iChol failed: {exc}')
            print('Falling back to ILU for autospec_B.')
            if args.ilu_factors_file is not None:
                return ILU(A, args.ilu_factors_file, False,
                           fill_factor=args.fill_factor)
            full_path = out_file_prefix_with_path + 'autospec_B_ilu.pkl'
            return ILU(A, full_path if args.save_ilu_factors else None,
                       args.save_ilu_factors, fill_factor=args.fill_factor)

        if M.loaded_from_file is not None:
            print(f'Loaded iChol factors from {M.loaded_from_file}')
        else:
            print('No precomputed iChol factor found; computing online.')
            if getattr(M, 'diagonal_shift', 0.0) != 0.0:
                print(f'iChol succeeded with diagonal shift '
                      f'{M.diagonal_shift:.6e}')
        return M
    if args.autospec_B == 'bjacobi':
        if args.bjac_lu_factors_file is not None:
            return BlockJacobi(A, args.bjac_lu_factors_file, False)
        full_path = out_file_prefix_with_path + 'autospec_B_bjacobi.pkl'
        return BlockJacobi(
            A, full_path if args.save_bjac_lu_factors else None,
            args.save_bjac_lu_factors, block_size=args.block_size)
    if args.autospec_B == 'amg':
        return AMGPreconditioner(A)
    if args.autospec_B == 'gnp':
        M, checkpoint_path = build_gnp_from_checkpoint(
            A, args, device, checkpoint_path=args.autospec_B_gnp_model_file,
            role='AutoSpec B')
        args.autospec_B_gnp_model_file = checkpoint_path
        print(f'Loaded GNP checkpoint for AutoSpec B from {checkpoint_path}')
        return M
    raise ValueError(f'Unsupported AutoSpec B option: {args.autospec_B}')


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


#-----------------------------------------------------------------------------
def main():

    # List of synthetic problems
    problems = [problem for problem in dir(syn_problems)
                if inspect.isfunction(getattr(syn_problems, problem))]
    problems.remove('gen_b_all_ones')
    problems.remove('gen_x_all_ones')    
    problems.remove('gen_b_randn')
    problems.remove('gen_x_randn')    
    problems = [problem[4:] for problem in problems]
    
    # Input arguments
    parser = argparse.ArgumentParser(
        description='Solving linear system Ax = b',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='available synthetic problems:\n  ' + '\n  '.join(problems))

    # Problem and right-hand side
    parser.add_argument(
        '--problem', type=str, default='1d_laplacian',
        help='name of synthetic problem (see below) or group/name from '
        'SuiteSparse (see https://sparse.tamu.edu) (default: 1d_laplacian)')
    parser.add_argument(
        '-n', type=int, default=1024,
        help='size of synthetic problem (default: 1024)')
    parser.add_argument(
        '--location', type=str, default='~/data/SuiteSparse/ssget/mat',
        help='root path of SuiteSparse problem '
        '(default: ~/data/SuiteSparse/ssget/mat)')
    parser.add_argument(
        '--rhs', choices=['b_all_ones', 'x_all_ones', 'b_randn', 'x_randn',
                          'from_problem'],
        default='b_randn',
        help='type of right-hand side (default: b_randn)')
    parser.add_argument(
        '--diagonal_scaling', type=str, choices=['True', 'False'], default='False',
        help='apply symmetric diagonal scaling D^{-1/2} A D^{-1/2} and '
        'D^{-1/2} b before solving')
    parser.add_argument(
        '--ichol_preprocessing', type=str, choices=['True', 'False'],
        default='False',
        help='apply incomplete-Cholesky preprocessing L^{-1} A L^{-T} and '
        'L^{-1} b before solving')
    parser.add_argument(
        '--seed', type=int, default=42,
        help='global random seed for the entire script (default: 42)')

    # Linear solver
    parser.add_argument(
        '--solver', choices=['gmres', 'cg'], default='gmres',
        help='outer linear solver (default: gmres)')
    parser.add_argument(
        '--use_custom_cg', action='store_true',
        help='when --solver cg is used, use the in-repo CG implementation '
        'instead of SciPy CG')
    parser.add_argument(
        '--restart', type=int, default=10,
        help='restart cycle in GMRES (default: 10; ignored by CG)')
    parser.add_argument(
        '--max_iters', type=int, default=1000,
        help='maximum number of solver iterations (default: 1000)')
    parser.add_argument(
        '--timeout', type=float, default=None,
        help='timeout in seconds (default: None). If timeout is not None, '
        'max_iters is disabled.')
    parser.add_argument(
        '--rtol', type=float, default=1e-12,
        help='relative residual tolerance in the outer solver (default: 1e-10)')
    parser.add_argument(
        '--cg_restart', type=parse_optional_float, default=1e-8,
        help='one-time CG restart threshold on relative residual; use '
        '"none" to disable (default: 1e-8)')

    # Preconditioner choices
    parser.add_argument(
        '--preconditioners', choices=['gmres', 'gnp', 'ilu', 'amg', 'amg_air',
                                      'jacobi', 'bjacobi', 'neumann',
                                      'chebyshev', 'autospec'],
        nargs='+',
        help='run the code with preconditioner(s)')

    # GMRES as preconditioner
    parser.add_argument(
        '--inner_iters', type=int, default=10,
        help='number of GMRES iterations as preconditioner (default: 10)')
    parser.add_argument(
        '--inner_rtol', type=float, default=1e-6,
        help='relative residual tolerance in inner GMRES solve (default: 1e-6)')
    
    # Generating streaming training data for GNP
    parser.add_argument(
        '--training_data', choices=['x_normal', 'x_subspace', 'x_mix', 'no_x'],
        default='x_mix',
        help='type of training data x (default: x_mix)')
    parser.add_argument(
        '-m', type=int, default=40,
        help='Krylov subspace dimension (default: 40). Only effective when '
        'training_data is x_subspace or x_mix')
    
    # GNP
    parser.add_argument(
        '--num_layers', type=int, default=8,
        help='number of layers in GNP (default: 8)')
    parser.add_argument(
        '--embed', type=int, default=16,
        help='embedding dimension in GNP (default: 16)')
    parser.add_argument(
        '--hidden', type=int, default=32,
        help='hidden dimension in MLPs (default: 32)')
    parser.add_argument(
        '--drop_rate', type=float, default=0.0,
        help='dropout rate in GNP (default: 0.0)')
    parser.add_argument(
        '--disable_scale_input', action='store_true',
        help='disable the scaling of inputs in the neural net')
    parser.add_argument(
        '--precision', choices=['float32', 'float16', 'bfloat16'],
        default='float32',
        help='training precision for neural net (default: float32)')

    # Training GNP
    parser.add_argument(
        '--batch_size', type=int, default=16,
        help='batch size in training GNP (default: 16)')
    parser.add_argument(
        '--grad_accu_steps', type=int, default=1,
        help='gradient accumulation steps in training GNP (default: 1)')
    parser.add_argument(
        '--epochs', type=int, default=1000,
        help='number of epochs in training GNP (default: 1000)')
    parser.add_argument(
        '--lr', type=float, default=1e-3,
        help='learning rate in training GNP (default: 1e-3)')
    parser.add_argument(
        '--weight_decay', type=float, default=0.0,
        help='weight decay in training GNP (default: 0.0)')
    parser.add_argument(
        '--num_workers', type=int, default=0,
        help='number of dataloader workers in training GNP (default: 0)')

    # GNP model saving/loading
    parser.add_argument(
        '--model_file', type=str,
        help='if invoked, supply filename (with path) of the model used by GNP')
    parser.add_argument(
        '--save_model', action='store_true',
        help='save model (only effective when model_file is not provided)')

    # ILU preconditioner
    parser.add_argument(
        '--ilu_factors_file', type=str,
        help='if invoked, supply filename (with path) of the ilu factors '
        'used by the ILU preconditioner')
    parser.add_argument(
        '--save_ilu_factors', action='store_true',
        help='save ilu factors (only effective when ilu_factors_file '
        'is not provided)')
    parser.add_argument(
        '--fill_factor', type=float, default=None,
        help='fill factor used by scipy.sparse.linalg.spilu (default: None; '
        'i.e., use scipy default)')
    
    # Block Jacobi preconditioner
    parser.add_argument(
        '--bjac_lu_factors_file', type=str,
        help='if invoked, supply filename (with path) of the block Jacobi '
        'LU factors')
    parser.add_argument(
        '--save_bjac_lu_factors', action='store_true',
        help='save block Jacobi LU factors (only effective when '
        'bjac_lu_factors_file is not provided)')
    parser.add_argument(
        '--block_size', type=int, default=32,
        help='block size in block Jacobi preconditioner (default: 32)')
    parser.add_argument(
        '--neumann_degree', type=int, default=None,
        help='number of matrix-vector products used by the Neumann '
        'preconditioner (default: match --chebyshev_degree)')
    parser.add_argument(
        '--neumann_omega', type=float, default=1.0,
        help='damping factor used by the Neumann preconditioner '
        '(default: 1.0)')
    parser.add_argument(
        '--chebyshev_degree', type=int, default=11,
        help='number of matrix-vector products used by Chebyshev, AutoSpec, '
        'and Neumann preconditioner applications (default: 11)')
    parser.add_argument(
        '--autospec_source', choices=['infer', 'file'], default='infer',
        help='how to obtain AutoSpec coefficients (default: infer)')
    parser.add_argument(
        '--autospec_path', type=str, default=None,
        help='directory containing AutoSpec spectral probe files when '
        '--autospec_source file is used')
    parser.add_argument(
        '--autospec_checkpoint_path', type=str, default=DEFAULT_CHECKPOINT_PATH,
        help='checkpoint used for on-the-fly AutoSpec coefficient inference')
    parser.add_argument(
        '--autospec_probe_iters', type=int, default=200,
        help='number of Lanczos iterations for AutoSpec spectral probes '
        '(default: 200)')
    parser.add_argument(
        '--autospec_probe_k', type=int, default=20,
        help='number of spectral probe values per end (default: 20)')
    parser.add_argument(
        '--autospec_seed', type=int, default=None,
        help='random seed used by AutoSpec spectral probing/inference '
        '(default: use --seed)')
    parser.add_argument(
        '--autospec_model_degree', type=int, default=10,
        help=argparse.SUPPRESS)
    parser.add_argument(
        '--autospec_backbone_input_dim', type=int, default=5,
        help='input dimension used by the AutoSpec backbone model '
        '(default: 5)')
    parser.add_argument(
        '--autospec_num_coeffs', type=int, default=4,
        help='number of coefficients predicted by the AutoSpec model '
        '(default: 4)')
    parser.add_argument(
        '--autospec_run_scipy_cg', action='store_true',
        help='also run SciPy CG with the AutoSpec linear operator '
        '(default: disabled)')
    parser.add_argument(
        '--autospec_B',
        choices=['identity', 'diag_inv', 'ilu', 'ichol', 'bjacobi', 'amg',
                 'jacobi', 'gnp'],
        default='identity',
        help='operator B used by AutoSpec and by AutoSpec spectral probing '
        'on AB; identity keeps the original AutoSpec behavior '
        '(default: identity)')
    parser.add_argument(
        '--autospec_B_gnp_model_file', type=str,
        help='checkpoint used when --autospec_B gnp is selected; defaults to '
        '--model_file and otherwise searches the local dump directory')
    parser.add_argument(
        '--autospec_B_gnp_search_dir', type=str,
        default=os.path.join(os.path.dirname(__file__), 'dump'),
        help='local directory searched for a saved GNP checkpoint when '
        '--autospec_B gnp is selected and no explicit checkpoint is given')
    parser.add_argument(
        '--autospec_B_gnp_psd_num_probes', type=int, default=16,
        help='number of random vectors used for the GNP AutoSpec-B PSD '
        'diagnostic (default: 16)')

    # Output, progress bar, debug, etc
    parser.add_argument(
        '--out_path', type=str, default='./dump/',
        help='path of output figures (default: ./dump/)')
    parser.add_argument(
        '--out_file_prefix', type=str,
        help='filename prefix of output figures. If argument is not set, '
        '''default is f"{args.problem.replace('/', '_')}_{args.rhs}_"''')
    parser.add_argument(
        '--skip_if_output_exists', action=argparse.BooleanOptionalAction,
        default=True,
        help='skip the run when the output directory already contains '
        'matching .json or .png files (default: enabled)')
    parser.add_argument(
        '--hide_solver_bar', action='store_true',
        help='hide progress bar in linear solver')
    parser.add_argument(
        '--hide_training_bar', action='store_true',
        help='hide progress bar in neural net training')
    
    # Print input arguments
    args = parser.parse_args()
    if args.chebyshev_degree < 1:
        parser.error('--chebyshev_degree must be >= 1.')
    if args.neumann_degree is None:
        args.neumann_degree = args.chebyshev_degree
    if args.neumann_degree < 1:
        parser.error('--neumann_degree must be >= 1.')
    if args.preconditioners is not None and 'autospec' in args.preconditioners:
        if args.chebyshev_degree < 2:
            parser.error(
                'AutoSpec uses one initial matvec plus learned recurrence '
                'steps, so aligned AutoSpec runs require '
                '--chebyshev_degree >= 2.')
    # AutoSpec performs one initial matvec before its learned recurrence, so
    # the model recurrence depth is one less than the requested matvec degree.
    assert args.autospec_model_degree == args.chebyshev_degree - 1, f"autospec_model_degree should be chebyshev_degree - 1, but got autospec_model_degree={args.autospec_model_degree} vs chebyshev_degree={args.chebyshev_degree}"
    if args.autospec_seed is None:
        args.autospec_seed = args.seed
    set_global_seed(args.seed)
    print('Input options. '
          '"n" and "location" may be adjusted according to "problem"')
    print(json.dumps(vars(args), indent=2))

    # Computing device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    # - Disable mps for now. mps does not support sparse tensors, nor float64
    # elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    #     device = torch.device('mps')
    else:
        device = torch.device('cpu')

    # Matrix A. 
    #
    if args.problem in problems:
        # Synthetic problem
        func = getattr(syn_problems, 'gen_' + args.problem)
        A = func(args.n).to(device)
    else:
        # SuiteSparse problem
        A = load_suitesparse(args.location, args.problem, device)
    #
    # Normalize A before everything, to avoid hassles
    # A = scale_A_by_spectral_radius(A)
    #
    n = A.shape[0]   # no guarantee that n == args.n
    print(f'\nMatrix A: name = {args.problem}, n = {n}, nnz = ' +
          (f'{A._nnz()}' if A.layout == torch.sparse_csc \
           else f'{torch.count_nonzero(A)}'))
        
    # Right-hand side b
    if args.rhs == 'b_all_ones':
        b = gen_b_all_ones(n).to(device)
    elif args.rhs == 'x_all_ones':
        x = gen_x_all_ones(n).to(device)
        b = A @ x
        del x
    elif args.rhs == 'b_randn':
        b = gen_b_randn(n).to(device)
        b = b / torch.linalg.norm(b)  # normalize b to avoid scaling issues
    elif args.rhs == 'x_randn':
        x = gen_x_randn(n).to(device)
        b = A @ x
        del x
    elif args.rhs == 'from_problem':
        raise Exception(f'Right-hand side type {args.rhs} not implemented yet!')
    else:
        raise Exception(f'Unsupported right-hand side type {args.rhs}!')

    if args.diagonal_scaling == 'True':
        print('\nApplying symmetric diagonal scaling D^{-1/2} A D^{-1/2} ...')
        A, b = apply_symmetric_diagonal_scaling(A, b)
        print('Done.')
    if args.ichol_preprocessing == 'True':
        print('\nApplying incomplete-Cholesky preprocessing L^{-1} A L^{-T} ...')
        A, b = apply_ichol_preprocessing(A, b)
        print('Done.')

    # Output path and filename
    args.out_path = os.path.abspath(os.path.expanduser(args.out_path))
    diag_precond_tag = f'diag_precond_{args.diagonal_scaling}'
    ichol_precond_tag = f'ichol_precond_{args.ichol_preprocessing}'
    cg_restart_tag = f'cg_restart_{format_float_tag(args.cg_restart)}'
    output_subdir_parts = [
        args.problem.replace('/', '_'),
        f'{args.solver}_{args.rhs}',
        f'seed_{args.seed}',
        diag_precond_tag,
        ichol_precond_tag,
        cg_restart_tag,
    ]
    output_uses_autospec = (
        args.preconditioners is not None and 'autospec' in args.preconditioners)
    if output_uses_autospec:
        output_subdir_parts.append(f'autospec_B_{args.autospec_B}')
        output_subdir_parts.append(
            f'autospec_model_degree_{args.autospec_model_degree}')
        output_subdir_parts.append(
            f'autospec_num_coeffs_{args.autospec_num_coeffs}')
        output_subdir_parts.append(
            f'autospec_probe_iters_{args.autospec_probe_iters}')
    if args.preconditioners is not None and 'gnp' in args.preconditioners and \
       args.model_file is None:
        output_subdir_parts.extend([
            'gnp_training',
            f'train_data_{args.training_data}',
            f'krylov_dim_{args.m}',
            f'precision_{args.precision}',
            f'batch_size_{args.batch_size}',
            f'grad_accu_{args.grad_accu_steps}',
            f'epochs_{args.epochs}',
            f'lr_{format_float_tag(args.lr)}',
            f'weight_decay_{format_float_tag(args.weight_decay)}',
            f'num_workers_{args.num_workers}',
            f'scale_input_{not args.disable_scale_input}',
        ])
    output_subdir = os.path.join(*output_subdir_parts)
    args.out_path = os.path.join(args.out_path, output_subdir)
    Path(args.out_path).mkdir(parents=True, exist_ok=True)
    if args.out_file_prefix is None:
        args.out_file_prefix = f"{args.problem.replace('/', '_')}_{args.rhs}_"
    out_file_prefix_with_path = os.path.join(args.out_path,
                                             args.out_file_prefix)
    existing_summary = {}
    existing_stats_arrays = {}
    has_existing_artifacts = output_directory_has_existing_artifacts(
        args.out_path, args.out_file_prefix)
    if has_existing_artifacts:
        existing_summary, existing_stats_arrays = \
            load_existing_output_artifacts(out_file_prefix_with_path)

    if args.skip_if_output_exists and has_existing_artifacts and \
       existing_run_has_requested_records(
           args.preconditioners, existing_stats_arrays):
        print(
            'Existing output records found in '
            f'{args.out_path} for prefix "{args.out_file_prefix}". '
            'Skipping run.'
        )
        return
    if args.skip_if_output_exists and has_existing_artifacts and \
       args.preconditioners is not None:
        requested_preconditioners = args.preconditioners
        args.preconditioners = missing_preconditioner_records(
            requested_preconditioners, existing_stats_arrays)
        skipped_preconditioners = [
            preconditioner for preconditioner in requested_preconditioners
            if preconditioner not in args.preconditioners
        ]
        if skipped_preconditioners:
            print(
                'Existing records found for preconditioner(s): '
                f'{", ".join(skipped_preconditioners)}. '
                'Running missing preconditioner(s): '
                f'{", ".join(args.preconditioners)}.'
            )
    if args.model_file is not None:
        args.model_file = os.path.abspath(
            os.path.expanduser(args.model_file))
    if args.autospec_B_gnp_model_file is not None:
        args.autospec_B_gnp_model_file = os.path.abspath(
            os.path.expanduser(args.autospec_B_gnp_model_file))
    if args.autospec_B_gnp_search_dir is not None:
        args.autospec_B_gnp_search_dir = os.path.abspath(
            os.path.expanduser(args.autospec_B_gnp_search_dir))
    if args.ilu_factors_file is not None:
        args.ilu_factors_file = os.path.abspath(
            os.path.expanduser(args.ilu_factors_file))
    if args.autospec_path is not None:
        args.autospec_path = os.path.abspath(
            os.path.expanduser(args.autospec_path))
    if args.autospec_checkpoint_path is not None:
        args.autospec_checkpoint_path = os.path.abspath(
            os.path.expanduser(args.autospec_checkpoint_path))

    autospec_result = None
    spectral_probe_result = None
    autospec_probe_result = None
    autospec_B = None
    autospec_B_gnp_psd = None

    def get_standard_probe_file_name():
        file_name = args.problem.replace('/', '_')
        if args.diagonal_scaling == 'True':
            file_name += '_diag_precond'
        if args.ichol_preprocessing == 'True':
            file_name += '_ichol_precond'
        return file_name

    def get_autospec_file_name():
        file_name = get_standard_probe_file_name()
        if args.autospec_B != 'identity':
            file_name += f'_autospec_B_{args.autospec_B}'
        return file_name

    def get_spectral_probe_result():
        nonlocal spectral_probe_result
        if spectral_probe_result is None:
            if args.autospec_source == 'file':
                file_name = get_standard_probe_file_name()
                probe_file = find_existing_autospec_probe_file(
                    args.autospec_path, file_name)
                print('\nLoading spectral probes from file ...')
                tic = time.time()
                model_input = load_model_input_from_probe_file(probe_file)
                half = model_input.numel() // 4
                lambda_max = float(model_input[0].item())
                small_block = model_input[2 * half:3 * half]
                positive_small = small_block[small_block > 0]
                if positive_small.numel() == 0:
                    raise ValueError(
                        'Spectral probe file does not contain a positive '
                        'lambda_min estimate.')
                lambda_min = float(positive_small[-1].item())
                spectral_probe_result = SimpleNamespace(
                    theta_small=torch.tensor([lambda_min], dtype=A.dtype,
                                             device=A.device),
                    theta_large=torch.tensor([lambda_max], dtype=A.dtype,
                                             device=A.device),
                    model_input=model_input,
                    probe_file=probe_file,
                )
                print(f'Done. Probe load time: {time.time()-tic} seconds')
            else:
                print('\nComputing spectral probes ...')
                tic = time.time()
                spectral_probe_result = compute_spectral_probe(
                    A, m=args.autospec_probe_iters, k=args.autospec_probe_k,
                    seed=args.autospec_seed, B=autospec_B)
                print(f'Done. Probe time: {time.time()-tic} seconds')
            print(f'Probe estimates: lambda_min = '
                  f'{spectral_probe_result.theta_small[0].item():.6e}, '
                  f'lambda_max = {spectral_probe_result.theta_large[0].item():.6e}')
        return spectral_probe_result

    def get_autospec_result():
        nonlocal autospec_result, autospec_probe_result, spectral_probe_result
        if autospec_result is None:
            print('\nRunning AutoSpec inference ...')
            tic = time.time()
            if spectral_probe_result is not None:
                print('Reusing previously computed spectral probe ...')
                autospec_probe_result = spectral_probe_result
                model_input = build_model_input_from_probe(
                    autospec_probe_result, target_k=args.autospec_probe_k)
                inferred = infer_coefficients_from_model_input(
                    model_input,
                    checkpoint_path=args.autospec_checkpoint_path,
                    degree=args.autospec_model_degree,
                    backbone_input_dim=args.autospec_backbone_input_dim,
                    num_coeffs=args.autospec_num_coeffs,
                    model_device=device,
                )
                autospec_result = SimpleNamespace(
                    coeffs=inferred.coeffs,
                    scaling_factor=inferred.scaling_factor,
                    probe=autospec_probe_result,
                    model_input=model_input,
                    normalized_input=inferred.normalized_input,
                    lambda_min=float(
                        autospec_probe_result.theta_small[0].item()),
                    lambda_max=float(
                        autospec_probe_result.theta_large[0].item()),
                )
            else:
                autospec_result = infer_coefficients_from_matrix(
                    A,
                    checkpoint_path=args.autospec_checkpoint_path,
                    degree=args.autospec_model_degree,
                    backbone_input_dim=args.autospec_backbone_input_dim,
                    num_coeffs=args.autospec_num_coeffs,
                    probe_iters=args.autospec_probe_iters,
                    probe_k=args.autospec_probe_k,
                    seed=args.autospec_seed,
                    model_device=device,
                    B=autospec_B,
                )
                autospec_probe_result = autospec_result.probe
            print(f'Done. Inference time: {time.time()-tic} seconds')
            print(f'AutoSpec scaling_factor = '
                  f'{autospec_result.scaling_factor:.6e}')
        return autospec_result

    # Solver
    if args.solver == 'gmres':
        solver = GMRES()
        solver_name = 'GMRES'
    elif args.use_custom_cg:
        solver = CG()
        solver_name = 'CG'
    else:
        solver = None
        solver_name = 'SciPy CG'

    if args.solver == 'cg' and \
       args.preconditioners is not None and 'gmres' in args.preconditioners:
        raise Exception('The GMRES preconditioner is only supported when '
                        '--solver gmres is used.')
    needs_autospec_B = (
        args.preconditioners is not None and (
            'autospec' in args.preconditioners or
            (output_uses_autospec and 'chebyshev' in args.preconditioners)
        )
    )
    if args.preconditioners is not None and 'autospec' in args.preconditioners:
        if args.solver != 'cg':
            raise Exception('The AutoSpec preconditioner is only supported '
                            'when --solver cg is used.')
        if args.autospec_source == 'file' and args.autospec_path is None:
            raise Exception('--autospec_path must be provided when using '
                            'the AutoSpec preconditioner with '
                            '--autospec_source file.')
    if needs_autospec_B:
        autospec_B = build_autospec_B(
            A, args, out_file_prefix_with_path, device)
        if args.autospec_B == 'gnp':
            print('\nEstimating a PSD diagnostic for AutoSpec B = GNP ...')
            print('This is a projected symmetrized estimate, not an exact '
                  'global eigenvalue, because GNP is nonlinear.')
            tic = time.time()
            autospec_B_gnp_psd = estimate_gnp_psd_diagnostic(
                autospec_B, A,
                num_probes=args.autospec_B_gnp_psd_num_probes,
                seed=args.autospec_seed)
            print(f'Done. Diagnostic time: {time.time()-tic} seconds')
            print(f'Estimated smallest eigenvalue (projected symmetrized) = '
                  f'{autospec_B_gnp_psd.min_eig_estimate:.6e}')
            print(f'Min sampled quadratic form x^T B(x) / ||x||^2 = '
                  f'{autospec_B_gnp_psd.min_quadratic_form:.6e}')
            print(f'Relative symmetry defect on probe subspace = '
                  f'{autospec_B_gnp_psd.relative_symmetry_defect:.6e}')

    # Solve without preconditioner
    print('\nSolving linear system without preconditioner ...')
    baseline_M = autospec_B if args.solver == 'cg' else None
    baseline_label = (
        f'baseline ({args.autospec_B})' if baseline_M is not None
        else 'no precond')
    if baseline_M is not None:
        print(f'Using AutoSpec B = {args.autospec_B} for the CG baseline.')
    if args.solver == 'gmres' or args.use_custom_cg:
        solve_with_selected_solver(
            A, b, M=baseline_M, args=args, solver=solver, progress_bar=False)
    _, main_info, hist_abs_res, hist_rel_res, hist_time = \
        solve_with_selected_solver(
            A, b, M=baseline_M, args=args, solver=solver,
            progress_bar=not args.hide_solver_bar)
    print(f'Done. Final relative residual = {hist_rel_res[-1]:.4e}')

    if args.solver == 'cg' and args.use_custom_cg:
        print(f'\nSolving linear system with SciPy CG ({baseline_label}) ...')
        _, scipy_cg_info, hist_abs_res_scipy_cg, hist_rel_res_scipy_cg, \
            hist_time_scipy_cg = run_scipy_cg(
                A, b, max_iters=args.max_iters,
                timeout=args.timeout, rtol=args.rtol,
                M=preconditioner_to_linear_operator(baseline_M, A, b.dtype),
                cg_restart=args.cg_restart)
        print(f'Done. Final relative residual = '
              f'{hist_rel_res_scipy_cg[-1]:.4e}, info = {scipy_cg_info}')

    # FGMRES (GMRES preconditioned by GMRES)
    if args.preconditioners is not None and 'gmres' in args.preconditioners:
        print('\nSolving linear system with GMRES preconditioner (FGMRES) ...')
        M = GMRESPreconditioner(A, inner_iters=args.inner_iters,
                                inner_rtol=args.inner_rtol)
        _, _, hist_abs_res_fgmres, hist_rel_res_fgmres, hist_time_fgmres = \
            solve_with_selected_solver(
            A, b, M=M, args=args, solver=solver,
            progress_bar=not args.hide_solver_bar)
        print(f'Done. Final relative residual = {hist_rel_res_fgmres[-1]:.4e}')

    # Solve with ILU preconditioner
    if args.preconditioners is not None and 'ilu' in args.preconditioners:
        print('\nSolving linear system with ILU preconditioner ...')
        tic = time.time()
        try:
            if args.ilu_factors_file is not None: # Load ILU factors from file
                M = ILU(A, args.ilu_factors_file, False)
            else:
                full_path = out_file_prefix_with_path + 'ilu.pkl'
                if args.save_ilu_factors is True: # Compute and save to file
                    M = ILU(A, full_path, True, fill_factor=args.fill_factor)
                else:                             # Compute but do not save
                    M = ILU(A, None, False, fill_factor=args.fill_factor)
        except RuntimeError as e:
            print('RuntimeError:', e)
            print('Fail to perform ILU factorization')
            hist_abs_res_ilu = None
            hist_rel_res_ilu = None
            hist_time_ilu = None
        else:
            if args.ilu_factors_file is not None:
                print(f'Loaded ILU factors from {args.ilu_factors_file}')
            else:
                print(f'ILU factorization time: {time.time()-tic} seconds')
                if args.save_ilu_factors is True:
                    print(f'ILU factors saved in {full_path}')
            _, _, hist_abs_res_ilu, hist_rel_res_ilu, hist_time_ilu = \
                solve_with_selected_solver(
                A, b, M=M, args=args, solver=solver,
                progress_bar=not args.hide_solver_bar)
            print(f'Done. Final relative residual = {hist_rel_res_ilu[-1]:.4e}')

    # Solve with AMG preconditioner
    if args.preconditioners is not None and 'amg' in args.preconditioners:
        print('\nSolving linear system with AMG preconditioner ...')
        try:
            tic = time.time()
            M = AMGPreconditioner(A)
        except TypeError as e:
            print('TypeError:', e)
            print('Fail to construct AMG preconditioner')
            hist_abs_res_amg = None
            hist_rel_res_amg = None
            hist_time_amg = None
        else:
            print(f'AMG construction time: {time.time()-tic} seconds')
            _, _, hist_abs_res_amg, hist_rel_res_amg, hist_time_amg = \
                solve_with_selected_solver(
                A, b, M=M, args=args, solver=solver,
                progress_bar=not args.hide_solver_bar)
            print(f'Done. Final relative residual = {hist_rel_res_amg[-1]:.4e}')

    # Solve with AMG_AIR preconditioner
    if args.preconditioners is not None and 'amg_air' in args.preconditioners:
        print('\nSolving linear system with AMG_AIR preconditioner ...')
        try:
            tic = time.time()
            M = AMGPreconditioner_AIR(A)
        except TypeError as e:
            print('TypeError:', e)
            print('Fail to construct AMG_AIR preconditioner')
            hist_abs_res_amg_air = None
            hist_rel_res_amg_air = None
            hist_time_amg_air = None
        else:
            print(f'AMG_AIR construction time: {time.time()-tic} seconds')
            _, _, hist_abs_res_amg_air, hist_rel_res_amg_air, \
                hist_time_amg_air = solve_with_selected_solver(
                A, b, M=M, args=args, solver=solver,
                progress_bar=not args.hide_solver_bar)
            print(f'Done. Final relative residual = '
                  f'{hist_rel_res_amg_air[-1]:.4e}')

    # Solve with Jacobi preconditioner
    if args.preconditioners is not None and 'jacobi' in args.preconditioners:
        print('\nSolving linear system with Jacobi preconditioner ...')
        M = Jacobi(A)
        _, _, hist_abs_res_jacobi, hist_rel_res_jacobi, hist_time_jacobi = \
            solve_with_selected_solver(
            A, b, M=M, args=args, solver=solver,
            progress_bar=not args.hide_solver_bar)
        print(f'Done. Final relative residual = {hist_rel_res_jacobi[-1]:.4e}')

    # Solve with Neumann preconditioner
    if args.preconditioners is not None and 'neumann' in args.preconditioners:
        print('\nSolving linear system with Neumann preconditioner ...')
        try:
            M = Neumann(A, degree=args.neumann_degree,
                        omega=args.neumann_omega)
        except ValueError as e:
            print('ValueError:', e)
            print('Fail to construct Neumann preconditioner')
            hist_abs_res_neumann = None
            hist_rel_res_neumann = None
            hist_time_neumann = None
        else:
            _, _, hist_abs_res_neumann, hist_rel_res_neumann, \
                hist_time_neumann = solve_with_selected_solver(
                A, b, M=M, args=args, solver=solver,
                progress_bar=not args.hide_solver_bar)
            print(f'Done. Final relative residual = '
                  f'{hist_rel_res_neumann[-1]:.4e}')

    # Solve with block Jacobi preconditioner
    if args.preconditioners is not None and 'bjacobi' in args.preconditioners:
        print('\nSolving linear system with block Jacobi preconditioner ...')
        tic = time.time()
        try:
            if args.bjac_lu_factors_file is not None: # Load factors from file
                M = BlockJacobi(A, args.bjac_lu_factors_file, False)
            else:
                full_path = out_file_prefix_with_path + 'bjac_lu.pkl'
                if args.save_bjac_lu_factors is True: # Compute and save to file
                    M = BlockJacobi(A, full_path, True,
                                    block_size=args.block_size)
                else:                                 # Compute but do not save
                    M = BlockJacobi(A, None, False, block_size=args.block_size)
        except RuntimeError as e:
            print('RuntimeError:', e)
            print('Fail to perform block Jacobi LU factorization')
            hist_abs_res_bjac_lu = None
            hist_rel_res_bjac_lu = None
            hist_time_bjac_lu = None
        else:
            if args.bjac_lu_factors_file is not None:
                print(f'Loaded block Jacobi LU factors from '
                      f'{args.bjac_lu_factors_file}')
            else:
                print(f'Block Jacobi LU factorization time: '
                      f'{time.time()-tic} seconds')
                if args.save_bjac_lu_factors is True:
                    print(f'Block Jacobi LU factors saved in {full_path}')
            _, _, hist_abs_res_bjac_lu, hist_rel_res_bjac_lu, \
                hist_time_bjac_lu = solve_with_selected_solver(
                A, b, M=M, args=args, solver=solver,
                progress_bar=not args.hide_solver_bar)
            print(f'Done. Final relative residual = '
                  f'{hist_rel_res_bjac_lu[-1]:.4e}')

    # Solve with Chebyshev preconditioner
    if args.preconditioners is not None and 'chebyshev' in args.preconditioners:
        print('\nSolving linear system with Chebyshev preconditioner ...')
        try:
            tic = time.time()
            probe = get_spectral_probe_result()
            M = Chebyshev(
                A, degree=args.chebyshev_degree,
                lambda_min=probe.theta_small[0].item(),
                lambda_max=probe.theta_large[0].item(),
                B=autospec_B)
        except ValueError as e:
            print('ValueError:', e)
            print('Fail to construct Chebyshev preconditioner')
            hist_abs_res_chebyshev = None
            hist_rel_res_chebyshev = None
            hist_time_chebyshev = None
        else:
            print(f'Chebyshev construction time: {time.time()-tic} seconds')
            _, _, hist_abs_res_chebyshev, hist_rel_res_chebyshev, \
                hist_time_chebyshev = solve_with_selected_solver(
                A, b, M=M, args=args, solver=solver,
                progress_bar=not args.hide_solver_bar)
            print(f'Done. Final relative residual = '
                  f'{hist_rel_res_chebyshev[-1]:.4e}')

    # Solve with AutoSpec
    if args.preconditioners is not None and 'autospec' in args.preconditioners:
        print('\nSolving linear system with AutoSpec preconditioner ...')
        if args.autospec_source == 'infer':
            autospec_data = get_autospec_result()
            coeffs = autospec_data.coeffs
            scaling_factor = autospec_data.scaling_factor
            print('Loaded AutoSpec coefficients from live inference')
        else:
            file_name = get_autospec_file_name()
            probe_file = find_existing_autospec_probe_file(
                args.autospec_path, file_name)
            autospec_data = infer_coefficients_from_probe_file(
                probe_file,
                checkpoint_path=args.autospec_checkpoint_path,
                degree=args.autospec_model_degree,
                backbone_input_dim=args.autospec_backbone_input_dim,
                num_coeffs=args.autospec_num_coeffs,
                model_device=device,
            )
            coeffs = autospec_data.coeffs
            scaling_factor = autospec_data.scaling_factor
            print(f'Loaded AutoSpec spectral probe from {probe_file} and '
                  'ran model inference')
        save_autospec_inference_artifacts(
            autospec_data.model_input, coeffs, scaling_factor,
            out_file_prefix_with_path)
        if scaling_factor == 0.0:
            raise ValueError('AutoSpec scaling_factor must be nonzero.')
        inv_scaling_factor = 1.0 / scaling_factor
        A_autospec = A * inv_scaling_factor
        b_autospec = b
        print(f'Using AutoSpec scaling_factor = {scaling_factor:.6e}')
        if autospec_B is not None:
            print(f'Using AutoSpec B = {args.autospec_B}')
        M = AutoSpec(A_autospec, coeffs, B=autospec_B)
        _, _, hist_abs_res_autospec, hist_rel_res_autospec, \
            hist_time_autospec = solve_with_selected_solver(
            A_autospec, b_autospec, M=M, args=args, solver=solver,
            progress_bar=not args.hide_solver_bar, use_autospec=True)
        print(f'Done. Final relative residual = '
              f'{hist_rel_res_autospec[-1]:.4e}')
        hist_abs_res_scipy_cg_autospec = None
        hist_rel_res_scipy_cg_autospec = None
        hist_time_scipy_cg_autospec = None
        scipy_cg_autospec_info = None
        if args.autospec_run_scipy_cg:
            print('\nSolving linear system with SciPy CG and AutoSpec '
                  'preconditioner ...')
            _, scipy_cg_autospec_info, hist_abs_res_scipy_cg_autospec, \
                hist_rel_res_scipy_cg_autospec, hist_time_scipy_cg_autospec = \
                run_scipy_cg(
                    A_autospec, b_autospec, max_iters=args.max_iters,
                    timeout=args.timeout, rtol=args.rtol,
                    M=M.as_linear_operator(), cg_restart=args.cg_restart)
            print(f'Done. Final relative residual = '
                  f'{hist_rel_res_scipy_cg_autospec[-1]:.4e}, info = '
                  f'{scipy_cg_autospec_info}')
            
    # Solve with GNP
    if args.preconditioners is not None and 'gnp' in args.preconditioners:
        
        # Training precision
        if args.precision == 'float32':
            dtype = torch.float32
        elif args.precision == 'float16' or args.precision == 'bfloat16':
            raise Exception(f'Precision {args.precision} not implemented yet!')
        else:
            raise Exception(f'Unsupported training precision {args.precision}!')

        net = ResGCN(A, args.num_layers, args.embed, args.hidden,
                     args.drop_rate,
                     scale_input=not args.disable_scale_input,
                     dtype=dtype).to(device)

        if args.model_file is None:
            
            # Optimizer
            optimizer = torch.optim.Adam(net.parameters(), lr=args.lr,
                                         weight_decay=args.weight_decay)
            scheduler = None
            
            # Train preconditioner
            print('\nTraining GNP ...')
            M = GNP(A, args.training_data, args.m, net, device)
            tic = time.time()
            hist_loss, best_loss, best_epoch, args.model_file = M.train(
                args.batch_size, args.grad_accu_steps, args.epochs, optimizer,
                scheduler, num_workers=args.num_workers,
                checkpoint_prefix_with_path=\
                out_file_prefix_with_path if args.save_model else None,
                progress_bar=not args.hide_training_bar)
            print(f'Done. Training time: {time.time()-tic} seconds')
            print(f'Loss: inital = {hist_loss[0]}, '
                  f'final = {hist_loss[-1]}, '
                  f'best = {best_loss}, epoch = {best_epoch}')
            if args.save_model:
                print(f'Best model saved in {args.model_file}')

            # Investigate training history of the preconditioner
            print('\nPlotting training history ...')
            plt.figure(figsize=FIGURE_SIZE)
            plt.semilogy(hist_loss, label='train')
            plt.title(f'{args.problem}: Preconditioner convergence (MAE loss)')
            plt.legend()
            # plt.show()
            full_path = out_file_prefix_with_path + 'training.png'
            plt.savefig(full_path, dpi=FIGURE_DPI, bbox_inches='tight')
            print(f'Figure saved in {full_path}')

        if args.model_file:
            
            # Load model for the preconditioner (either the best
            # trained model or the saved model)
            print(f'\nLoading model from {args.model_file} ...')
            net.load_state_dict(torch.load(args.model_file,
                                           map_location=device))
            M = GNP(A, args.training_data, args.m, net, device)
            print('Done.')
            
        else:
            
            # Use the model in the last training epoch
            print('\nNo checkpoint is saved. Use model from the last epoch.')

        # Solve
        print('\nSolving linear system with GNP ...')
        warnings.filterwarnings('error')
        try:
            _, _, hist_abs_res_gnp, hist_rel_res_gnp, hist_time_gnp = \
                solve_with_selected_solver(
                A, b, M=M, args=args, solver=solver,
                progress_bar=not args.hide_solver_bar)
        except UserWarning as w:
            print('Warning:', w)
            print(f'{solver_name} preconditioned by GNP fails')
            hist_abs_res_gnp = None
            hist_rel_res_gnp = None
            hist_time_gnp = None
        else:
            print(f'Done. '
                  f'Final relative residual = {hist_rel_res_gnp[-1]:.4e}')
        warnings.resetwarnings()
        
    # Investigate solution history
    print('\nPlotting solution history ...')
    plt.figure(2)
    plt.plot(hist_rel_res, color=METHOD_COLORS['baseline'],
             linestyle='-', label=baseline_label)
    if args.solver == 'cg' and args.use_custom_cg:
        plt.plot(hist_rel_res_scipy_cg,
                 color=METHOD_COLORS['scipy_cg'], linestyle='--',
                 label=('SciPy CG + baseline B'
                        if baseline_M is not None else 'SciPy CG'))
    if args.preconditioners is not None:
        if 'gmres' in args.preconditioners:
            plt.plot(hist_rel_res_fgmres,
                     color=METHOD_COLORS['gmres'],
                     linestyle='-', label="precond'ed by GMRES")
        if 'ilu' in args.preconditioners and hist_rel_res_ilu is not None:
            plt.plot(hist_rel_res_ilu,
                     color=METHOD_COLORS['ilu'], linestyle='-',
                     label='ILU')
        if 'amg' in args.preconditioners and hist_rel_res_amg is not None:
            plt.plot(hist_rel_res_amg,
                     color=METHOD_COLORS['amg'], linestyle='-',
                     label='AMG')
        if 'amg_air' in args.preconditioners and \
           hist_rel_res_amg_air is not None:
            plt.plot(hist_rel_res_amg_air,
                     color=METHOD_COLORS['amg_air'], linestyle='-',
                     label='AMG_AIR')
        if 'jacobi' in args.preconditioners and hist_rel_res_jacobi is not None:
            plt.plot(hist_rel_res_jacobi,
                     color=METHOD_COLORS['jacobi'], linestyle='-',
                     label='Jacobi')
        if 'bjacobi' in args.preconditioners and \
           hist_rel_res_bjac_lu is not None:
            plt.plot(hist_rel_res_bjac_lu,
                     color=METHOD_COLORS['bjacobi'], linestyle='-',
                     label='Block Jacobi')
        if 'neumann' in args.preconditioners and \
           hist_rel_res_neumann is not None:
            plt.plot(hist_rel_res_neumann,
                     color=METHOD_COLORS['neumann'], linestyle='-',
                     label='Neumann')
        if 'chebyshev' in args.preconditioners and \
           hist_rel_res_chebyshev is not None:
            plt.plot(hist_rel_res_chebyshev,
                     color=METHOD_COLORS['chebyshev'], linestyle='-',
                     label='Chebyshev')
        if 'autospec' in args.preconditioners and \
           hist_rel_res_autospec is not None:
            plt.plot(hist_rel_res_autospec,
                     color=METHOD_COLORS['autospec'], linestyle='-',
                     label='AutoSpec')
            if hist_rel_res_scipy_cg_autospec is not None:
                plt.plot(hist_rel_res_scipy_cg_autospec,
                         color=METHOD_COLORS['autospec'],
                         linestyle='--',
                         label='SciPy CG + AutoSpec')
        if 'gnp' in args.preconditioners and hist_rel_res_gnp is not None:
            plt.plot(hist_rel_res_gnp,
                     color=METHOD_COLORS['gnp'], linestyle='-',
                     label='GNP')
    style_convergence_axis('Solver Iteration')
    plt.legend(fontsize=LEGEND_FONTSIZE)
    plt.tight_layout()
    full_path = out_file_prefix_with_path + 'solver.png'
    plt.savefig(full_path, dpi=FIGURE_DPI)
    print(f'Figure saved in {full_path}')
    
    # Compare solution speed
    print('\nPlotting solution history (time to solution) ...')
    plt.figure(3)
    plt.plot(hist_time, hist_rel_res,
             color=METHOD_COLORS['baseline'], linestyle='-',
             label=baseline_label)
    if args.solver == 'cg' and args.use_custom_cg:
        plt.plot(hist_time_scipy_cg, hist_rel_res_scipy_cg,
                 color=METHOD_COLORS['scipy_cg'], linestyle='--',
                 label=('SciPy CG + baseline B'
                        if baseline_M is not None else 'SciPy CG'))
    if args.preconditioners is not None:
        if 'gmres' in args.preconditioners:
            plt.plot(hist_time_fgmres, hist_rel_res_fgmres,
                     color=METHOD_COLORS['gmres'], linestyle='-',
                     label="precond'ed by GMRES")
        if 'ilu' in args.preconditioners and hist_rel_res_ilu is not None:
            plt.plot(hist_time_ilu, hist_rel_res_ilu,
                     color=METHOD_COLORS['ilu'], linestyle='-',
                     label='ILU')
        if 'amg' in args.preconditioners and hist_rel_res_amg is not None:
            plt.plot(hist_time_amg, hist_rel_res_amg,
                     color=METHOD_COLORS['amg'], linestyle='-',
                     label='AMG')
        if 'amg_air' in args.preconditioners and \
           hist_rel_res_amg_air is not None:
            plt.plot(hist_time_amg_air, hist_rel_res_amg_air,
                     color=METHOD_COLORS['amg_air'], linestyle='-',
                     label='AMG_AIR')
        if 'jacobi' in args.preconditioners and hist_rel_res_jacobi is not None:
            plt.plot(hist_time_jacobi, hist_rel_res_jacobi,
                     color=METHOD_COLORS['jacobi'], linestyle='-',
                     label='Jacobi')
        if 'bjacobi' in args.preconditioners and \
           hist_rel_res_bjac_lu is not None:
            plt.plot(hist_time_bjac_lu, hist_rel_res_bjac_lu,
                     color=METHOD_COLORS['bjacobi'], linestyle='-',
                     label='Block Jacobi')
        if 'neumann' in args.preconditioners and \
           hist_rel_res_neumann is not None:
            plt.plot(hist_time_neumann, hist_rel_res_neumann,
                     color=METHOD_COLORS['neumann'], linestyle='-',
                     label='Neumann')
        if 'chebyshev' in args.preconditioners and \
           hist_rel_res_chebyshev is not None:
            plt.plot(hist_time_chebyshev, hist_rel_res_chebyshev,
                     color=METHOD_COLORS['chebyshev'], linestyle='-',
                     label='Chebyshev')
        if 'autospec' in args.preconditioners and \
           hist_rel_res_autospec is not None:
            plt.plot(hist_time_autospec, hist_rel_res_autospec,
                     color=METHOD_COLORS['autospec'], linestyle='-',
                     label='AutoSpec')
            if hist_rel_res_scipy_cg_autospec is not None:
                plt.plot(hist_time_scipy_cg_autospec,
                         hist_rel_res_scipy_cg_autospec,
                         color=METHOD_COLORS['autospec'],
                         linestyle='--',
                         label='SciPy CG + AutoSpec')
        if 'gnp' in args.preconditioners and hist_rel_res_gnp is not None:
            plt.plot(hist_time_gnp, hist_rel_res_gnp,
                     color=METHOD_COLORS['gnp'], linestyle='-',
                     label='GNP')
    style_convergence_axis('Time (seconds)')
    plt.legend(fontsize=LEGEND_FONTSIZE)
    plt.tight_layout()
    full_path = out_file_prefix_with_path + 'time.png'
    plt.savefig(full_path, dpi=FIGURE_DPI)
    print(f'Figure saved in {full_path}')

    # Save convergence statistics for future use
    print('\nSaving convergence statistics ...')
    stats_arrays = {
        'hist_abs_res': np.asarray(hist_abs_res, dtype=np.float64),
        'hist_rel_res': np.asarray(hist_rel_res, dtype=np.float64),
        'hist_time': np.asarray(hist_time, dtype=np.float64),
        'hist_iters': np.arange(len(hist_rel_res), dtype=np.int64),
    }
    rel_res_step_threshold = 1e-10
    summary = {
        'problem': args.problem,
        'solver': args.solver,
        'solver_impl': (
            'custom_cg' if args.solver == 'cg' and args.use_custom_cg
            else 'scipy_cg' if args.solver == 'cg'
            else 'gmres'
        ),
        'rhs': args.rhs,
        'cg_restart': args.cg_restart,
        'preconditioner_matvec_degree': int(args.chebyshev_degree),
        'autospec_matvecs_per_apply': int(args.autospec_model_degree + 1),
        'chebyshev_matvecs_per_apply': int(args.chebyshev_degree),
        'neumann_matvecs_per_apply': int(args.neumann_degree),
        'autospec_source': args.autospec_source,
        'autospec_B': args.autospec_B,
        'autospec_model_degree': int(args.autospec_model_degree),
        'autospec_backbone_input_dim': int(args.autospec_backbone_input_dim),
        'autospec_num_coeffs': int(args.autospec_num_coeffs),
        'autospec_run_scipy_cg': args.autospec_run_scipy_cg,
        'baseline_uses_autospec_B': baseline_M is not None,
        'out_path': args.out_path,
        'out_file_prefix': args.out_file_prefix,
        'matrix_size': int(n),
        'final_abs_res': float(hist_abs_res[-1]),
        'final_rel_res': float(hist_rel_res[-1]),
        'num_iters': int(len(hist_rel_res) - 1),
        'rel_res_step_threshold': rel_res_step_threshold,
        'num_iters_to_rel_res_1e-10': first_iters_below_rel_res(
            hist_rel_res, rel_res_step_threshold),
        'preconditioners': args.preconditioners,
        'stats_file': out_file_prefix_with_path + 'stats.npz',
    }
    if args.autospec_B == 'gnp':
        summary['autospec_B_gnp_model_file'] = (
            args.autospec_B_gnp_model_file or args.model_file)
        summary['autospec_B_gnp_psd_num_probes'] = (
            int(args.autospec_B_gnp_psd_num_probes))
        if autospec_B_gnp_psd is not None:
            summary['autospec_B_gnp_psd_note'] = (
                'projected symmetrized diagnostic; not an exact global '
                'eigenvalue for the nonlinear GNP map')
            summary['autospec_B_gnp_min_eig_estimate'] = (
                float(autospec_B_gnp_psd.min_eig_estimate))
            summary['autospec_B_gnp_min_quadratic_form'] = (
                float(autospec_B_gnp_psd.min_quadratic_form))
            summary['autospec_B_gnp_max_quadratic_form'] = (
                float(autospec_B_gnp_psd.max_quadratic_form))
            summary['autospec_B_gnp_symmetry_defect'] = (
                float(autospec_B_gnp_psd.symmetry_defect))
            summary['autospec_B_gnp_relative_symmetry_defect'] = (
                float(autospec_B_gnp_psd.relative_symmetry_defect))
    if args.preconditioners is not None and 'gnp' in args.preconditioners:
        summary['gnp_training_enabled'] = (args.model_file is None)
        if args.model_file is None:
            summary['gnp_training_dir'] = args.out_path
            summary['gnp_training_data'] = args.training_data
            summary['gnp_training_krylov_dim'] = int(args.m)
            summary['gnp_training_precision'] = args.precision
            summary['gnp_training_batch_size'] = int(args.batch_size)
            summary['gnp_training_grad_accu_steps'] = int(args.grad_accu_steps)
            summary['gnp_training_epochs'] = int(args.epochs)
            summary['gnp_training_lr'] = float(args.lr)
            summary['gnp_training_weight_decay'] = float(args.weight_decay)
            summary['gnp_training_num_workers'] = int(args.num_workers)
            summary['gnp_training_scale_input'] = (
                not args.disable_scale_input)
        else:
            summary['gnp_model_file'] = args.model_file
    if args.solver == 'cg' and args.use_custom_cg:
        stats_arrays['hist_abs_res_scipy_cg'] = np.asarray(
            hist_abs_res_scipy_cg, dtype=np.float64)
        stats_arrays['hist_rel_res_scipy_cg'] = np.asarray(
            hist_rel_res_scipy_cg, dtype=np.float64)
        stats_arrays['hist_time_scipy_cg'] = np.asarray(
            hist_time_scipy_cg, dtype=np.float64)
        stats_arrays['hist_iters_scipy_cg'] = np.arange(
            len(hist_rel_res_scipy_cg), dtype=np.int64)
        summary['scipy_cg_info'] = (
            int(scipy_cg_info) if isinstance(scipy_cg_info, (int, np.integer))
            else str(scipy_cg_info)
        )
        summary['final_abs_res_scipy_cg'] = float(hist_abs_res_scipy_cg[-1])
        summary['final_rel_res_scipy_cg'] = float(hist_rel_res_scipy_cg[-1])
        summary['num_iters_to_rel_res_1e-10_scipy_cg'] = \
            first_iters_below_rel_res(
                hist_rel_res_scipy_cg, rel_res_step_threshold)

    if args.preconditioners is not None and 'gmres' in args.preconditioners:
        stats_arrays['hist_abs_res_fgmres'] = np.asarray(
            hist_abs_res_fgmres, dtype=np.float64)
        stats_arrays['hist_rel_res_fgmres'] = np.asarray(
            hist_rel_res_fgmres, dtype=np.float64)
        stats_arrays['hist_time_fgmres'] = np.asarray(
            hist_time_fgmres, dtype=np.float64)
        stats_arrays['hist_iters_fgmres'] = np.arange(
            len(hist_rel_res_fgmres), dtype=np.int64)
        summary['final_abs_res_fgmres'] = float(hist_abs_res_fgmres[-1])
        summary['final_rel_res_fgmres'] = float(hist_rel_res_fgmres[-1])
        summary['num_iters_to_rel_res_1e-10_fgmres'] = \
            first_iters_below_rel_res(
                hist_rel_res_fgmres, rel_res_step_threshold)
    if args.preconditioners is not None and 'ilu' in args.preconditioners and \
       hist_rel_res_ilu is not None:
        stats_arrays['hist_abs_res_ilu'] = np.asarray(
            hist_abs_res_ilu, dtype=np.float64)
        stats_arrays['hist_rel_res_ilu'] = np.asarray(
            hist_rel_res_ilu, dtype=np.float64)
        stats_arrays['hist_time_ilu'] = np.asarray(
            hist_time_ilu, dtype=np.float64)
        stats_arrays['hist_iters_ilu'] = np.arange(
            len(hist_rel_res_ilu), dtype=np.int64)
        summary['final_abs_res_ilu'] = float(hist_abs_res_ilu[-1])
        summary['final_rel_res_ilu'] = float(hist_rel_res_ilu[-1])
        summary['num_iters_to_rel_res_1e-10_ilu'] = \
            first_iters_below_rel_res(
                hist_rel_res_ilu, rel_res_step_threshold)
    if args.preconditioners is not None and 'amg' in args.preconditioners and \
       hist_rel_res_amg is not None:
        stats_arrays['hist_abs_res_amg'] = np.asarray(
            hist_abs_res_amg, dtype=np.float64)
        stats_arrays['hist_rel_res_amg'] = np.asarray(
            hist_rel_res_amg, dtype=np.float64)
        stats_arrays['hist_time_amg'] = np.asarray(
            hist_time_amg, dtype=np.float64)
        stats_arrays['hist_iters_amg'] = np.arange(
            len(hist_rel_res_amg), dtype=np.int64)
        summary['final_abs_res_amg'] = float(hist_abs_res_amg[-1])
        summary['final_rel_res_amg'] = float(hist_rel_res_amg[-1])
        summary['num_iters_to_rel_res_1e-10_amg'] = \
            first_iters_below_rel_res(
                hist_rel_res_amg, rel_res_step_threshold)
    if args.preconditioners is not None and 'amg_air' in args.preconditioners and \
       hist_rel_res_amg_air is not None:
        stats_arrays['hist_abs_res_amg_air'] = np.asarray(
            hist_abs_res_amg_air, dtype=np.float64)
        stats_arrays['hist_rel_res_amg_air'] = np.asarray(
            hist_rel_res_amg_air, dtype=np.float64)
        stats_arrays['hist_time_amg_air'] = np.asarray(
            hist_time_amg_air, dtype=np.float64)
        stats_arrays['hist_iters_amg_air'] = np.arange(
            len(hist_rel_res_amg_air), dtype=np.int64)
        summary['final_abs_res_amg_air'] = float(hist_abs_res_amg_air[-1])
        summary['final_rel_res_amg_air'] = float(hist_rel_res_amg_air[-1])
        summary['num_iters_to_rel_res_1e-10_amg_air'] = \
            first_iters_below_rel_res(
                hist_rel_res_amg_air, rel_res_step_threshold)
    if args.preconditioners is not None and 'jacobi' in args.preconditioners and \
       hist_rel_res_jacobi is not None:
        stats_arrays['hist_abs_res_jacobi'] = np.asarray(
            hist_abs_res_jacobi, dtype=np.float64)
        stats_arrays['hist_rel_res_jacobi'] = np.asarray(
            hist_rel_res_jacobi, dtype=np.float64)
        stats_arrays['hist_time_jacobi'] = np.asarray(
            hist_time_jacobi, dtype=np.float64)
        stats_arrays['hist_iters_jacobi'] = np.arange(
            len(hist_rel_res_jacobi), dtype=np.int64)
        summary['final_abs_res_jacobi'] = float(hist_abs_res_jacobi[-1])
        summary['final_rel_res_jacobi'] = float(hist_rel_res_jacobi[-1])
        summary['num_iters_to_rel_res_1e-10_jacobi'] = \
            first_iters_below_rel_res(
                hist_rel_res_jacobi, rel_res_step_threshold)
    if args.preconditioners is not None and 'bjacobi' in args.preconditioners and \
       hist_rel_res_bjac_lu is not None:
        stats_arrays['hist_abs_res_bjacobi'] = np.asarray(
            hist_abs_res_bjac_lu, dtype=np.float64)
        stats_arrays['hist_rel_res_bjacobi'] = np.asarray(
            hist_rel_res_bjac_lu, dtype=np.float64)
        stats_arrays['hist_time_bjacobi'] = np.asarray(
            hist_time_bjac_lu, dtype=np.float64)
        stats_arrays['hist_iters_bjacobi'] = np.arange(
            len(hist_rel_res_bjac_lu), dtype=np.int64)
        summary['final_abs_res_bjacobi'] = float(hist_abs_res_bjac_lu[-1])
        summary['final_rel_res_bjacobi'] = float(hist_rel_res_bjac_lu[-1])
        summary['num_iters_to_rel_res_1e-10_bjacobi'] = \
            first_iters_below_rel_res(
                hist_rel_res_bjac_lu, rel_res_step_threshold)
    if args.preconditioners is not None and 'neumann' in args.preconditioners and \
       hist_rel_res_neumann is not None:
        stats_arrays['hist_abs_res_neumann'] = np.asarray(
            hist_abs_res_neumann, dtype=np.float64)
        stats_arrays['hist_rel_res_neumann'] = np.asarray(
            hist_rel_res_neumann, dtype=np.float64)
        stats_arrays['hist_time_neumann'] = np.asarray(
            hist_time_neumann, dtype=np.float64)
        stats_arrays['hist_iters_neumann'] = np.arange(
            len(hist_rel_res_neumann), dtype=np.int64)
        summary['neumann_degree'] = int(args.neumann_degree)
        summary['neumann_omega'] = float(args.neumann_omega)
        summary['final_abs_res_neumann'] = float(hist_abs_res_neumann[-1])
        summary['final_rel_res_neumann'] = float(hist_rel_res_neumann[-1])
        summary['num_iters_to_rel_res_1e-10_neumann'] = \
            first_iters_below_rel_res(
                hist_rel_res_neumann, rel_res_step_threshold)
    if args.preconditioners is not None and 'chebyshev' in args.preconditioners and \
       hist_rel_res_chebyshev is not None:
        stats_arrays['hist_abs_res_chebyshev'] = np.asarray(
            hist_abs_res_chebyshev, dtype=np.float64)
        stats_arrays['hist_rel_res_chebyshev'] = np.asarray(
            hist_rel_res_chebyshev, dtype=np.float64)
        stats_arrays['hist_time_chebyshev'] = np.asarray(
            hist_time_chebyshev, dtype=np.float64)
        stats_arrays['hist_iters_chebyshev'] = np.arange(
            len(hist_rel_res_chebyshev), dtype=np.int64)
        summary['chebyshev_degree'] = int(args.chebyshev_degree)
        summary['final_abs_res_chebyshev'] = float(
            hist_abs_res_chebyshev[-1])
        summary['final_rel_res_chebyshev'] = float(
            hist_rel_res_chebyshev[-1])
        summary['num_iters_to_rel_res_1e-10_chebyshev'] = \
            first_iters_below_rel_res(
                hist_rel_res_chebyshev, rel_res_step_threshold)
    if args.preconditioners is not None and 'autospec' in args.preconditioners and \
       hist_rel_res_autospec is not None:
        stats_arrays['hist_abs_res_autospec'] = np.asarray(
            hist_abs_res_autospec, dtype=np.float64)
        stats_arrays['hist_rel_res_autospec'] = np.asarray(
            hist_rel_res_autospec, dtype=np.float64)
        stats_arrays['hist_time_autospec'] = np.asarray(
            hist_time_autospec, dtype=np.float64)
        stats_arrays['hist_iters_autospec'] = np.arange(
            len(hist_rel_res_autospec), dtype=np.int64)
        summary['final_abs_res_autospec'] = float(hist_abs_res_autospec[-1])
        summary['final_rel_res_autospec'] = float(hist_rel_res_autospec[-1])
        summary['num_iters_to_rel_res_1e-10_autospec'] = \
            first_iters_below_rel_res(
                hist_rel_res_autospec, rel_res_step_threshold)
        if hist_rel_res_scipy_cg_autospec is not None:
            stats_arrays['hist_abs_res_scipy_cg_autospec'] = np.asarray(
                hist_abs_res_scipy_cg_autospec, dtype=np.float64)
            stats_arrays['hist_rel_res_scipy_cg_autospec'] = np.asarray(
                hist_rel_res_scipy_cg_autospec, dtype=np.float64)
            stats_arrays['hist_time_scipy_cg_autospec'] = np.asarray(
                hist_time_scipy_cg_autospec, dtype=np.float64)
            stats_arrays['hist_iters_scipy_cg_autospec'] = np.arange(
                len(hist_rel_res_scipy_cg_autospec), dtype=np.int64)
            summary['scipy_cg_autospec_info'] = (
                int(scipy_cg_autospec_info)
                if isinstance(scipy_cg_autospec_info, (int, np.integer))
                else str(scipy_cg_autospec_info)
            )
            summary['final_abs_res_scipy_cg_autospec'] = float(
                hist_abs_res_scipy_cg_autospec[-1])
            summary['final_rel_res_scipy_cg_autospec'] = float(
                hist_rel_res_scipy_cg_autospec[-1])
            summary['num_iters_to_rel_res_1e-10_scipy_cg_autospec'] = \
                first_iters_below_rel_res(
                    hist_rel_res_scipy_cg_autospec,
                    rel_res_step_threshold)
    if args.preconditioners is not None and 'gnp' in args.preconditioners and \
       hist_rel_res_gnp is not None:
        stats_arrays['hist_abs_res_gnp'] = np.asarray(
            hist_abs_res_gnp, dtype=np.float64)
        stats_arrays['hist_rel_res_gnp'] = np.asarray(
            hist_rel_res_gnp, dtype=np.float64)
        stats_arrays['hist_time_gnp'] = np.asarray(
            hist_time_gnp, dtype=np.float64)
        stats_arrays['hist_iters_gnp'] = np.arange(
            len(hist_rel_res_gnp), dtype=np.int64)
        summary['final_abs_res_gnp'] = float(hist_abs_res_gnp[-1])
        summary['final_rel_res_gnp'] = float(hist_rel_res_gnp[-1])
        summary['num_iters_to_rel_res_1e-10_gnp'] = \
            first_iters_below_rel_res(
                hist_rel_res_gnp, rel_res_step_threshold)
    if args.preconditioners is not None and 'gnp' in args.preconditioners and \
       'hist_loss' in locals():
        stats_arrays['hist_loss_gnp'] = np.asarray(hist_loss, dtype=np.float64)
        summary['best_loss_gnp'] = float(best_loss)
        summary['best_epoch_gnp'] = int(best_epoch)
    if autospec_B_gnp_psd is not None:
        stats_arrays['autospec_B_gnp_projected_eigvals'] = np.asarray(
            autospec_B_gnp_psd.eigvals, dtype=np.float64)
        stats_arrays['autospec_B_gnp_projected_matrix'] = np.asarray(
            autospec_B_gnp_psd.projected_matrix, dtype=np.float64)
        stats_arrays['autospec_B_gnp_projected_matrix_sym'] = np.asarray(
            autospec_B_gnp_psd.projected_matrix_sym, dtype=np.float64)

    summary, stats_arrays = merge_output_artifacts(
        existing_summary, existing_stats_arrays, summary, stats_arrays)

    np.savez(out_file_prefix_with_path + 'stats.npz', **stats_arrays)
    with open(out_file_prefix_with_path + 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    save_convergence_plots_from_stats(
        stats_arrays, summary, out_file_prefix_with_path)
    print(f'Statistics saved in {out_file_prefix_with_path}stats.npz')
    print(f'Summary saved in {out_file_prefix_with_path}summary.json')
    

#-----------------------------------------------------------------------------
if __name__ == '__main__':
    main()
