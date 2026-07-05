import argparse
import importlib
import os
import sys

import numpy as np
import torch



def normalize_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("state_dict"), dict):
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    if state_dict and all(k.startswith("module.") for k in state_dict):
        state_dict = {k[len("module."):]: v for k, v in state_dict.items()}
    return state_dict


def infer_linsolve_architecture(state_dict, fallback_degree, fallback_num_coeffs, fallback_eigs_dim):
    layer_indices = []
    first_mlp_weight = None
    first_combinator_weight = None
    for key, value in state_dict.items():
        if "iterative_mlps." in key:
            suffix = key.split("iterative_mlps.", 1)[1]
            layer_indices.append(int(suffix.split(".", 1)[0]))
            if first_mlp_weight is None and key.endswith(".weight") and getattr(value, "ndim", 0) == 2:
                first_mlp_weight = value
        if first_combinator_weight is None and key == "combinator.net_1.0.weight":
            first_combinator_weight = value

    degree = max(layer_indices) + 1 if layer_indices else fallback_degree
    num_coeffs = int(first_mlp_weight.shape[0] - 1) if first_mlp_weight is not None else fallback_num_coeffs
    eigs_dim = int(first_combinator_weight.shape[1] // 2) if first_combinator_weight is not None else fallback_eigs_dim
    return degree, num_coeffs, eigs_dim


def obtain_coefficients(model, input_vec, approx_inference=True):
    _, approx_coeffs_list, _, _ = model(
        input_vec,
        input_vec,
        train=True,
        coeff_only=True,
        approx_inference=approx_inference,
    )

    all_coeffs = []
    for coeffs in approx_coeffs_list:
        coeffs = coeffs.detach().cpu()
        gamma = coeffs[:, 0].squeeze(0).clone().item()
        eta = coeffs[:, 1].squeeze(0).clone().item()
        alpha = coeffs[:, 2].squeeze(0).clone().item()
        beta = coeffs[:, 3].squeeze(0).clone().item()
        norm_factor = abs(coeffs[:, 4].squeeze(0).clone().item())

        layer_coeffs = [
            gamma / (norm_factor + 1e-8),
            eta / (norm_factor + 1e-8),
            alpha / (norm_factor + 1e-8),
            beta / (norm_factor + 1e-8),
        ]
        if coeffs.shape[-1] > 5:
            layer_coeffs.append(coeffs[:, 5].squeeze(0).clone().item())
        all_coeffs.append(layer_coeffs)

    return np.asarray(all_coeffs, dtype=np.float64)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--degree", type=int, default=10)
    parser.add_argument("--num_coeffs", type=int, default=5)
    parser.add_argument("--num_layers", type=int, default=0)
    parser.add_argument("--backbone_input_dim", type=int, default=5)
    parser.add_argument("--eigs_dim", type=int, default=20)
    parser.add_argument("--approx_inference", type=int, default=1)
    parser.add_argument("--model_py", required=True)
    return parser.parse_args()


def main():
    args = parse_args()

    torch.set_default_dtype(torch.float32)
    try:
        torch.set_default_device("cpu")
    except Exception:
        pass
    device = torch.device("cpu")

    sys.path.insert(0, os.path.dirname(os.path.abspath(args.model_py)))
    autospec_model = importlib.import_module("autospec_model")

    ckpt = torch.load(args.checkpoint_path, map_location="cpu")
    state_dict = normalize_state_dict(ckpt)
    inferred_degree, inferred_num_coeffs, inferred_eigs_dim = infer_linsolve_architecture(
        state_dict,
        fallback_degree=args.degree,
        fallback_num_coeffs=args.num_coeffs,
        fallback_eigs_dim=args.eigs_dim,
    )

    degree = inferred_degree
    num_coeffs = inferred_num_coeffs
    eigs_dim = inferred_eigs_dim
    num_layers = args.num_layers if args.num_layers > 0 else degree

    backbone = autospec_model.LinsolveBackbone(
        m=1000,
        T=degree,
        num_coeffs=num_coeffs,
        hid_dim=16,
        norm="aq_2_randperm",
        input_dim=args.backbone_input_dim,
        num_layers=num_layers,
        mlp_block="mlp_norm",
        init_process=False,
        recurr_len=0,
        input_coeffs=False,
    ).to(device).float()

    model = autospec_model.LinsolveEmbedding(
        backbone,
        eigs_dim=eigs_dim,
        input_dim=args.backbone_input_dim,
        args=None,
    ).to(device).float()

    print(f"DEBUG inferred degree: {degree} (arg degree: {args.degree})")
    print(f"DEBUG inferred num_coeffs: {num_coeffs} (arg num_coeffs: {args.num_coeffs})")
    print(f"DEBUG inferred eigs_dim: {eigs_dim} (arg eigs_dim: {args.eigs_dim})")

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    x = np.asarray(np.loadtxt(args.input_csv, delimiter=","), dtype=np.float32).reshape(-1)
    x_t = torch.tensor(x, dtype=torch.float32, device=device)
    coeffs = obtain_coefficients(
        model,
        x_t,
        approx_inference=bool(args.approx_inference),
    )
    np.savetxt(args.output_csv, coeffs, delimiter=",")


if __name__ == "__main__":
    main()
