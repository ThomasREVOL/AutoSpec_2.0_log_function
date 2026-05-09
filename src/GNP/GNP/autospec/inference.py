import os
from dataclasses import dataclass

import numpy as np
import torch
import scipy.io as sio

from .compute_spectral_probe import LanczosResult, lanczos_extremal_ritz
from .mymodel import DeepRecurredModelLinsolve, DeepUnrolledModelCombineLinsolve

DEFAULT_CHECKPOINT_PATH = os.environ.get('AUTOSPEC_INFERENCE_CHECKPOINT_PATH', None)

@dataclass
class AutoSpecInferenceResult:
    coeffs: np.ndarray
    scaling_factor: float
    probe: LanczosResult | None
    model_input: torch.Tensor
    normalized_input: torch.Tensor
    lambda_min: float
    lambda_max: float

def load_model_input_from_probe_file(probe_file):
    suffix = os.path.splitext(probe_file)[1].lower()

    def _coerce_vector(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        value = np.asarray(value)
        if value.ndim == 2 and 1 in value.shape:
            value = value.reshape(-1)
        if value.ndim != 1:
            raise ValueError(
                f'Expected a 1D spectral probe vector in {probe_file}, got '
                f'shape {value.shape}.')
        return torch.as_tensor(value, dtype=torch.float64)

    if suffix == '.npy':
        loaded = np.load(probe_file, allow_pickle=True)
        if isinstance(loaded, np.ndarray) and loaded.dtype != object:
            return _coerce_vector(loaded)
        if isinstance(loaded, np.ndarray) and loaded.shape == ():
            loaded = loaded.item()
        if isinstance(loaded, dict):
            for key in ['model_input', 'spectral_probe', 'probe',
                        'input_matlab_export']:
                if key in loaded:
                    return _coerce_vector(loaded[key])
        raise ValueError(f'Unsupported spectral probe .npy format in {probe_file}.')

    if suffix == '.pt':
        loaded = torch.load(probe_file, map_location='cpu')
        if isinstance(loaded, dict):
            for key in ['model_input', 'spectral_probe', 'probe',
                        'input_matlab_export']:
                if key in loaded:
                    return _coerce_vector(loaded[key])
        return _coerce_vector(loaded)

    if suffix == '.mat':
        loaded = sio.loadmat(probe_file)
        for key in ['model_input', 'spectral_probe', 'probe',
                    'input_matlab_export']:
            if key in loaded:
                return _coerce_vector(loaded[key])
        raise ValueError(
            f'Could not find a recognized spectral probe variable in {probe_file}.')

    raise ValueError(
        f'Unsupported spectral probe file extension "{suffix}" for {probe_file}.')


def obtain_coefficients(model, input_values, spec=None, approx_inference=True):
    if spec is None:
        spec = input_values
    _, approx_coeffs_list, _, _ = model(
        input_values, spec, train=True, coeff_only=True,
        approx_inference=approx_inference)

    all_coeffs = []
    for coeffs in approx_coeffs_list:
        gamma = coeffs[:, 0].squeeze(0).clone().item()
        eta = coeffs[:, 1].squeeze(0).clone().item()
        alpha = coeffs[:, 2].squeeze(0).clone().item()
        beta = coeffs[:, 3].squeeze(0).clone().item()
        # norm_factor = coeffs[:, 4].squeeze(0).clone().item()
        norm_factor = torch.abs(coeffs[:, 4]).squeeze(0).clone().item()

        gamma /= (norm_factor + 1e-8)
        eta /= (norm_factor + 1e-8)
        alpha /= (norm_factor + 1e-8)
        beta /= (norm_factor + 1e-8)
        layer_coeffs = [gamma, eta, alpha, beta]

        if coeffs.shape[-1] > 5:
            rho = coeffs[:, 5].squeeze(0).clone().item()
            layer_coeffs.append(rho)

        all_coeffs.append(layer_coeffs)

    return np.asarray(all_coeffs, dtype=np.float64)


def fix_seed(seed=42):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _apply_B(B, x):
    if B is None:
        return x
    if hasattr(B, 'apply'):
        return B.apply(x)
    if callable(B):
        return B(x)
    return B @ x


# def compute_spectral_probe(A, m=200, k=20, seed=42, B=None):
#     fix_seed(seed)
#     if B is None:
#         probe_operator = A
#     else:
#         probe_operator = lambda x: A @ _apply_B(B, x)
#     return lanczos_extremal_ritz(
#         probe_operator, m=m, k=k, force_symmetrize=True, device=A.device,
#         n=A.shape[0],
#         generalized=True, Binv=lambda x: x)


def compute_spectral_probe(A, m=200, k=20, seed=42, B=None):
    fix_seed(seed)
    Binv=lambda x: x if B is None else _apply_B(B, x)
    return lanczos_extremal_ritz(
        A, m=m, k=k, force_symmetrize=True, device=A.device,
        n=A.shape[0],
        generalized=True, Binv=Binv)


def build_model_input_from_probe(probe, target_k=20):
    available_k = int(probe.theta_large.numel())
    use_k = min(available_k, target_k)
    model_input = torch.zeros((4 * target_k,), device=probe.theta_large.device,
                              dtype=probe.theta_large.dtype)
    theta_small_indices = torch.argsort(probe.theta_small, descending=True)
    model_input[:use_k] = probe.theta_large[:use_k]
    model_input[target_k:target_k + use_k] = probe.res_large[:use_k]
    model_input[2 * target_k:2 * target_k + use_k] = \
        probe.theta_small[theta_small_indices][:use_k]
    model_input[3 * target_k:3 * target_k + use_k] = \
        probe.res_small[theta_small_indices][:use_k]
    return model_input


def load_autospec_model(checkpoint_path=DEFAULT_CHECKPOINT_PATH, degree=10,
                        backbone_input_dim=5, num_coeffs=4, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device)

    try:
        state_dict = torch.load(
            checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(checkpoint_path, map_location=device)
    backbone_model = DeepRecurredModelLinsolve(
        m=1000, T=degree, num_coeffs=num_coeffs, hid_dim=16, norm='aq_2_randperm',
        input_dim=backbone_input_dim, num_layers=degree, mlp_block='mlp_norm',
        init_process=False, recurr_len=0, input_coeffs=False).to(device)
    model = DeepUnrolledModelCombineLinsolve(
        backbone_model, eigs_dim=20, input_dim=backbone_input_dim,
        args=None).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


@torch.no_grad()
def infer_coefficients_from_model_input(
    model_input, checkpoint_path=DEFAULT_CHECKPOINT_PATH, degree=10,
    backbone_input_dim=5, num_coeffs=4, model_device=None,
):
    model_input = torch.as_tensor(model_input, dtype=torch.float64).reshape(-1)
    scaling_factor = float(1.5 * model_input[0].item())
    if scaling_factor == 0.0:
        raise ValueError('AutoSpec inference produced a zero scaling factor.')
    normalized_input = model_input / scaling_factor

    if model_device is None:
        model_device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
    model = load_autospec_model(
        checkpoint_path=checkpoint_path, degree=degree,
        backbone_input_dim=backbone_input_dim, num_coeffs=num_coeffs, device=model_device)
    model_param_device = next(model.parameters()).device
    coeffs = obtain_coefficients(
        model, normalized_input.to(model_param_device).to(torch.float32))

    half = model_input.numel() // 4
    lambda_max = float(model_input[0].item())
    small_block = model_input[2 * half:3 * half]
    positive_small = small_block[small_block > 0]
    if positive_small.numel() == 0:
        raise ValueError(
            'Spectral probe file does not contain a positive lambda_min estimate.')
    lambda_min = float(positive_small[-1].item())

    return AutoSpecInferenceResult(
        coeffs=coeffs,
        scaling_factor=scaling_factor,
        probe=None,
        model_input=model_input,
        normalized_input=normalized_input,
        lambda_min=lambda_min,
        lambda_max=lambda_max,
    )


@torch.no_grad()
def infer_coefficients_from_matrix(
    A, checkpoint_path=DEFAULT_CHECKPOINT_PATH, degree=10,
    backbone_input_dim=5, num_coeffs=4, probe_iters=200, probe_k=20, seed=42,
    model_device=None, B=None,
):
    probe = compute_spectral_probe(
        A, m=probe_iters, k=probe_k, seed=seed, B=B)
    model_input = build_model_input_from_probe(probe)

    print(f"Model input:")
    print(model_input)

    result = infer_coefficients_from_model_input(
        model_input, checkpoint_path=checkpoint_path, degree=degree,
        backbone_input_dim=backbone_input_dim, num_coeffs=num_coeffs, model_device=model_device)
    return AutoSpecInferenceResult(
        coeffs=result.coeffs,
        scaling_factor=result.scaling_factor,
        probe=probe,
        model_input=model_input,
        normalized_input=result.normalized_input,
        lambda_min=float(probe.theta_small[0].item()),
        lambda_max=float(probe.theta_large[0].item()),
    )


@torch.no_grad()
def infer_coefficients_from_probe_file(
    probe_file, checkpoint_path=DEFAULT_CHECKPOINT_PATH, degree=10,
    backbone_input_dim=5, num_coeffs=4, model_device=None,
):
    model_input = load_model_input_from_probe_file(probe_file)
    print(f"Loaded spectral probe from {probe_file} with model input shape {model_input.shape} and scaling factor {model_input[0].item()}")
    print(model_input)
    return infer_coefficients_from_model_input(
        model_input, checkpoint_path=checkpoint_path, degree=degree,
        backbone_input_dim=backbone_input_dim, num_coeffs=num_coeffs, model_device=model_device)


def save_coefficients(result, save_dir, problem, diagonal_scaling=False,
                      ichol_preprocessing=False):
    os.makedirs(save_dir, exist_ok=True)
    save_file_name = problem.replace('/', '_')
    if diagonal_scaling:
        save_file_name += '_diag_precond'
    if ichol_preprocessing:
        save_file_name += '_ichol_precond'
    coeffs_path = os.path.join(save_dir, f'{save_file_name}.npy')
    coeffs_dict = {
        'coeffs': result.coeffs,
        'scaling_factor': result.scaling_factor,
    }
    np.save(coeffs_path, coeffs_dict)
    return coeffs_path