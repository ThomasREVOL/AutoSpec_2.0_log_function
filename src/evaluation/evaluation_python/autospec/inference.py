import os
from dataclasses import dataclass

import numpy as np
import torch
import scipy.io as sio
import os

from model.model import LinsolveBackbone, LinsolveEmbedding

from .compute_spectral_probe import LanczosResult, lanczos_extremal_ritz

import re
from collections.abc import Mapping

DEFAULT_CHECKPOINT_PATH = os.environ.get('AUTOSPEC_INFERENCE_CHECKPOINT_PATH', None)

@dataclass(frozen=True)
class LinsolveCheckpointArchitecture:
    degree: int
    num_coeffs: int
    backbone_input_dim: int
    eigs_dim: int
    input_coeffs: bool
    mlp_block: str
    state_dim: int
    raw_output_dim: int


@dataclass
class AutoSpecInferenceResult:
    coeffs: np.ndarray
    scaling_factor: float
    probe: LanczosResult | None
    model_input: torch.Tensor
    normalized_input: torch.Tensor
    lambda_min: float
    lambda_max: float

def _normalize_state_dict(checkpoint):
    if (
        isinstance(checkpoint, dict)
        and 'model_state_dict' in checkpoint
    ):
        state_dict = checkpoint['model_state_dict']
    elif (
        isinstance(checkpoint, dict)
        and 'state_dict' in checkpoint
    ):
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    if state_dict and all(
        key.startswith('module.')
        for key in state_dict
    ):
        state_dict = {
            key[len('module.'):]: value
            for key, value in state_dict.items()
        }

    return state_dict

def _infer_linsolve_architecture(
    state_dict,
) -> LinsolveCheckpointArchitecture:
    """
    Infer the LinsolveEmbedding architecture from a model state dictionary.

    The function currently supports the normalized backbone blocks used by
    AutoSpec:

        linear_norm
            One Linear layer:
            state_dim -> num_coeffs + 1

        relu_mlp_norm
            Two Linear layers:
            state_dim -> state_dim -> num_coeffs + 1

    It also expects the checkpoint to contain a LinsolveEmbedding combinator
    with two branches:

        combinator.net_1
        combinator.net_2

    Parameters
    ----------
    state_dict:
        Flat PyTorch state dictionary containing both the frozen backbone and
        trained embedding/combinator parameters.

    Returns
    -------
    LinsolveCheckpointArchitecture
        Architecture values required to reconstruct the model.

    Raises
    ------
    TypeError
        If state_dict is not a mapping or contains non-tensor weights.

    ValueError
        If expected layers are missing, inconsistent, or unsupported.
    """

    if not isinstance(state_dict, Mapping):
        raise TypeError(
            'Expected a state dictionary mapping parameter names to tensors, '
            f'but received {type(state_dict).__name__}.'
        )

    if not state_dict:
        raise ValueError('The checkpoint state dictionary is empty.')

    # Matches keys such as:
    #   base_model.iterative_mlps.0.mlp.0.weight
    #   base_model.iterative_mlps.3.mlp.2.weight
    backbone_weight_pattern = re.compile(
        r'^base_model\.iterative_mlps\.(\d+)\.'
        r'mlp\.(\d+)\.weight$'
    )

    # Structure:
    # {recurrence_layer_index: {sequential_module_index: weight_tensor}}
    block_weights = {}

    for key, value in state_dict.items():
        match = backbone_weight_pattern.match(key)
        if match is None:
            continue

        if not torch.is_tensor(value):
            raise TypeError(
                f'Checkpoint entry "{key}" must be a tensor, '
                f'but received {type(value).__name__}.'
            )

        if value.ndim != 2:
            raise ValueError(
                f'Checkpoint weight "{key}" must be two-dimensional, '
                f'but has shape {tuple(value.shape)}.'
            )

        recurrence_index = int(match.group(1))
        module_index = int(match.group(2))

        block_weights.setdefault(
            recurrence_index,
            {},
        )[module_index] = value

    if not block_weights:
        raise ValueError(
            'The checkpoint does not contain any backbone recurrence weights '
            'matching '
            '"base_model.iterative_mlps.<index>.mlp.<index>.weight".'
        )

    # Infer and validate recurrence depth
    layer_indices = sorted(block_weights)

    expected_layer_indices = list(range(len(layer_indices)))

    if layer_indices != expected_layer_indices:
        raise ValueError(
            'Backbone recurrence layers are not contiguous. '
            f'Found indices {layer_indices}, but expected '
            f'{expected_layer_indices}.'
        )

    degree = len(layer_indices)

    # Every recurrence block must have the same internal structure.
    reference_module_indices = sorted(block_weights[0])

    for recurrence_index in layer_indices:
        current_module_indices = sorted(
            block_weights[recurrence_index]
        )

        if current_module_indices != reference_module_indices:
            raise ValueError(
                'Inconsistent backbone block structure: '
                f'block 0 contains Linear-module indices '
                f'{reference_module_indices}, while block '
                f'{recurrence_index} contains '
                f'{current_module_indices}.'
            )
    
    # Identify the current backbone block type
    if reference_module_indices == [0]:
        # LinearwithNorm:
        # nn.Sequential(nn.Linear(state_dim, num_coeffs + 1))
        mlp_block = 'linear_norm'

        first_weight = block_weights[0][0]
        final_weight = first_weight

    elif reference_module_indices == [0, 2]:
        # TwoLayerReluMLPwithNorm:
        # nn.Sequential(nn.Linear(state_dim, state_dim),nn.ReLU(),nn.Linear(state_dim, num_coeffs + 1))
        mlp_block = 'relu_mlp_norm'

        first_weight = block_weights[0][0]
        final_weight = block_weights[0][2]

    else:
        raise ValueError(
            'Unsupported backbone block structure. '
            f'Found Linear-module indices {reference_module_indices}; '
            'the evaluator currently supports [0] for linear_norm and '
            '[0, 2] for relu_mlp_norm.'
        )

    state_dim = int(first_weight.shape[1])
    raw_output_dim = int(final_weight.shape[0])

    if raw_output_dim < 5:
        raise ValueError(
            'The normalized linear-system recurrence requires at least '
            'five raw outputs: gamma, eta, alpha, beta, and a '
            f'normalization factor. Found only {raw_output_dim}.'
        )

    # LinearwithNorm produces num_coeffs recurrence values plus one
    # normalization-factor output.
    num_coeffs = raw_output_dim - 1

    # Validate the internal dimensions of the reference block.
    if mlp_block == 'linear_norm':
        expected_shape = (raw_output_dim, state_dim)

        if tuple(first_weight.shape) != expected_shape:
            raise ValueError(
                'Invalid linear_norm weight shape: '
                f'found {tuple(first_weight.shape)}, expected '
                f'{expected_shape}.'
            )

    elif mlp_block == 'relu_mlp_norm':
        expected_first_shape = (state_dim, state_dim)
        expected_final_shape = (
            raw_output_dim,
            state_dim,
        )

        if tuple(first_weight.shape) != expected_first_shape:
            raise ValueError(
                'Invalid first relu_mlp_norm weight shape: '
                f'found {tuple(first_weight.shape)}, expected '
                f'{expected_first_shape}.'
            )

        if tuple(final_weight.shape) != expected_final_shape:
            raise ValueError(
                'Invalid final relu_mlp_norm weight shape: '
                f'found {tuple(final_weight.shape)}, expected '
                f'{expected_final_shape}.'
            )

    # Verify that all recurrence blocks have identical weight shapes.
    reference_shapes = {
        module_index: tuple(weight.shape)
        for module_index, weight in block_weights[0].items()
    }

    for recurrence_index in layer_indices:
        for module_index in reference_module_indices:
            current_shape = tuple(
                block_weights[recurrence_index][module_index].shape
            )
            expected_shape = reference_shapes[module_index]

            if current_shape != expected_shape:
                raise ValueError(
                    'Inconsistent recurrence weight shape: '
                    f'block {recurrence_index}, module {module_index} '
                    f'has shape {current_shape}, but block 0 has '
                    f'shape {expected_shape}.'
                )

    # Infer the embedding/combinator architecture
    required_combinator_weights = {
        'large_first': 'combinator.net_1.0.weight',
        'large_final': 'combinator.net_1.2.weight',
        'small_first': 'combinator.net_2.0.weight',
        'small_final': 'combinator.net_2.2.weight',
    }

    combinator_weights = {}

    for name, key in required_combinator_weights.items():
        if key not in state_dict:
            raise ValueError(
                f'The checkpoint is missing required embedding weight '
                f'"{key}". Make sure this is an embedding checkpoint, '
                'not a backbone-only checkpoint.'
            )

        value = state_dict[key]

        if not torch.is_tensor(value):
            raise TypeError(
                f'Checkpoint entry "{key}" must be a tensor, '
                f'but received {type(value).__name__}.'
            )

        if value.ndim != 2:
            raise ValueError(
                f'Checkpoint weight "{key}" must be two-dimensional, '
                f'but has shape {tuple(value.shape)}.'
            )

        combinator_weights[name] = value

    large_first = combinator_weights['large_first']
    large_final = combinator_weights['large_final']
    small_first = combinator_weights['small_first']
    small_final = combinator_weights['small_final']

    # Both branches must have identical architectures.
    if tuple(large_first.shape) != tuple(small_first.shape):
        raise ValueError(
            'The large- and small-spectrum combinator input layers have '
            'different shapes: '
            f'{tuple(large_first.shape)} versus '
            f'{tuple(small_first.shape)}.'
        )

    if tuple(large_final.shape) != tuple(small_final.shape):
        raise ValueError(
            'The large- and small-spectrum combinator output layers have '
            'different shapes: '
            f'{tuple(large_final.shape)} versus '
            f'{tuple(small_final.shape)}.'
        )

    combinator_input_dim = int(large_first.shape[1])
    combinator_hidden_dim = int(large_first.shape[0])

    if combinator_input_dim % 2 != 0:
        raise ValueError(
            'The combinator branch input dimension must be even because it '
            'contains equal-sized eigenvalue and error blocks. '
            f'Found {combinator_input_dim}.'
        )

    eigs_dim = combinator_input_dim // 2

    # In the current LinsolveEmbeddingLayer, hidden dimension equals input
    # dimension: 2 * eigs_dim.
    if combinator_hidden_dim != combinator_input_dim:
        raise ValueError(
            'Unexpected combinator hidden dimension: '
            f'input dimension is {combinator_input_dim}, but hidden '
            f'dimension is {combinator_hidden_dim}.'
        )

    backbone_input_dim = int(large_final.shape[0])

    if int(large_final.shape[1]) != combinator_hidden_dim:
        raise ValueError(
            'The combinator output layer does not accept the expected hidden '
            f'dimension: found shape {tuple(large_final.shape)}, expected '
            f'its second dimension to be {combinator_hidden_dim}.'
        )

    # ------------------------------------------------------------------
    # Infer whether previous coefficients are part of the backbone input
    # ------------------------------------------------------------------

    state_dim_without_coeffs = (
        2 * backbone_input_dim
        + 1
    )

    state_dim_with_coeffs = (
        2 * backbone_input_dim
        + 1
        + num_coeffs
        + 1
    )

    if state_dim == state_dim_without_coeffs:
        input_coeffs = False

    elif state_dim == state_dim_with_coeffs:
        input_coeffs = True

    else:
        raise ValueError(
            'Backbone state dimension is incompatible with the embedding '
            'and coefficient dimensions. '
            f'Checkpoint state_dim={state_dim}; expected '
            f'{state_dim_without_coeffs} for input_coeffs=False or '
            f'{state_dim_with_coeffs} for input_coeffs=True.'
        )

    return LinsolveCheckpointArchitecture(
        degree=degree,
        num_coeffs=num_coeffs,
        backbone_input_dim=backbone_input_dim,
        eigs_dim=eigs_dim,
        input_coeffs=input_coeffs,
        mlp_block=mlp_block,
        state_dim=state_dim,
        raw_output_dim=raw_output_dim,
    )
    
def _validate_requested_value(
    name,
    requested,
    inferred,
):
    """
    Validate an explicitly requested architecture value against the value
    inferred from the checkpoint.

    Parameters
    ----------
    name:
        Human-readable configuration name used in error messages, for example
        "degree" or "num_coeffs".

    requested:
        Value supplied by the caller or command line. If None, the evaluator
        accepts the checkpoint value automatically.

    inferred:
        Value inferred from the checkpoint parameter names and tensor shapes.

    Returns
    -------
    The inferred checkpoint value.

    Raises
    ------
    ValueError
        If the caller explicitly requested a value that does not match the
        checkpoint architecture.
    """

    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            'Architecture value name must be a non-empty string.'
        )

    if inferred is None:
        raise ValueError(
            f'Could not infer "{name}" from the checkpoint.'
        )

    # None means that the caller wants automatic checkpoint inference.
    if requested is None:
        return inferred

    # Treat Boolean architecture options strictly. Python considers
    # True == 1 and False == 0, which should not silently pass here.
    if isinstance(inferred, bool):
        values_match = (
            isinstance(requested, bool)
            and requested == inferred
        )
    else:
        values_match = requested == inferred

    if not values_match:
        raise ValueError(
            f'AutoSpec architecture mismatch for "{name}": '
            f'the evaluator requested {requested!r}, but the checkpoint '
            f'requires {inferred!r}. Remove the explicit setting to use '
            'checkpoint inference, or provide a compatible checkpoint.'
        )

    return inferred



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


def obtain_coefficients(model, model_input, approx_inference=True):
    _, approx_coeffs_list, _, _ = model(
        model_input, model_input, coeff_only=True,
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
    # Full reorthogonalisation, off by default (worklist T3: probes above 200 steps).
    reorth = os.environ.get("AUTOSPEC_PROBE_REORTH", "0") == "1"
    if reorth:
        print(f"Lanczos probe: full reorthogonalisation ON ({m} steps)")
    return lanczos_extremal_ritz(
        A, m=m, k=k, force_symmetrize=True, device=A.device,
        n=A.shape[0],
        generalized=True, Binv=Binv, reorth=reorth)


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


def load_autospec_model(
    checkpoint_path=DEFAULT_CHECKPOINT_PATH,
    degree=None,
    backbone_input_dim=None,
    num_coeffs=None,
    device=None,
):
    if checkpoint_path is None:
        raise ValueError(
            'An AutoSpec checkpoint path is required.'
        )

    if device is None:
        device = torch.device(
            'cuda'
            if torch.cuda.is_available()
            else 'cpu'
        )
    else:
        device = torch.device(device)

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
        )

    state_dict = _normalize_state_dict(checkpoint)
    architecture = _infer_linsolve_architecture(
        state_dict
    )

    _validate_requested_value(
        'degree',
        degree,
        architecture.degree,
    )
    _validate_requested_value(
        'backbone_input_dim',
        backbone_input_dim,
        architecture.backbone_input_dim,
    )
    _validate_requested_value(
        'num_coeffs',
        num_coeffs,
        architecture.num_coeffs,
    )

    backbone = LinsolveBackbone(
        m=1000,
        T=architecture.degree,
        num_coeffs=architecture.num_coeffs,
        hid_dim=16,
        input_dim=architecture.backbone_input_dim,
        num_layers=architecture.degree,
        mlp_block=architecture.mlp_block,
        input_coeffs=architecture.input_coeffs,
    ).to(device)

    model = LinsolveEmbedding(
        backbone,
        eigs_dim=architecture.eigs_dim,
        input_dim=architecture.backbone_input_dim,
    ).to(device)

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.eval()
    return model


@torch.no_grad()
def infer_coefficients_from_model_input(
    model_input, checkpoint_path=DEFAULT_CHECKPOINT_PATH, degree=10,
    backbone_input_dim=5, num_coeffs=5, model_device=None,
):
    model_input = torch.as_tensor(model_input, dtype=torch.float64).reshape(-1)
    # Margin between the probed largest eigenvalue and the top of the polynomial's
    # domain. 1.0, the authors' MATLAB code, is the reference (Zihang, 16 October);
    # eval_autospec.sh sets 1.5 for probes shorter than 50 steps, which underestimate
    # lambda_max more. Training perturbs the scale over roughly [0.57, 1.75], so both
    # are inside what the model was taught to tolerate.
    _margin = float(os.environ.get("AUTOSPEC_SCALE_MARGIN", "1.0"))
    scaling_factor = float(_margin * model_input[0].item())
    if scaling_factor == 0.0:
        raise ValueError('AutoSpec inference produced a zero scaling factor.')
    h = model_input.numel() // 4
    normalized_input = model_input.clone()
    if os.environ.get("AUTOSPEC_LEGACY_INPUT_SCALING", "0") == "1":
        # checkpoints trained before M26 (the released ones) saw the whole
        # vector divided, the large relative residuals included
        normalized_input /= scaling_factor
    else:
        normalized_input[:h] /= scaling_factor          # large eigenvalues
        normalized_input[2*h:3*h] /= scaling_factor     # small eigenvalues
        normalized_input[3*h:] /= scaling_factor        # small ABS residuals
        # large relative residuals [h:2h] are scale-invariant -- left untouched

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
    backbone_input_dim=5, num_coeffs=5, probe_iters=200, probe_k=20, seed=42,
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
    backbone_input_dim=5, num_coeffs=5, model_device=None,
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
