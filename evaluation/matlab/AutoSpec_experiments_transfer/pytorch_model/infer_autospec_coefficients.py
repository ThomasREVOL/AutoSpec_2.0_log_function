import argparse
import importlib
import os
import sys

import numpy as np
import torch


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

    backbone = autospec_model.DeepRecurredModelLinsolve(
        m=1000,
        T=args.degree,
        num_coeffs=args.num_coeffs,
        hid_dim=16,
        norm="aq_2_randperm",
        input_dim=args.backbone_input_dim,
        num_layers=10,
        mlp_block="mlp_norm",
        init_process=False,
        recurr_len=0,
        input_coeffs=False,
    ).to(device).float()

    model = autospec_model.DeepUnrolledModelCombineLinsolve(
        backbone,
        eigs_dim=args.eigs_dim,
        input_dim=args.backbone_input_dim,
        args=None,
    ).to(device).float()

    ckpt = torch.load(args.checkpoint_path, map_location="cpu")
    if isinstance(ckpt, dict) and isinstance(ckpt.get("state_dict"), dict):
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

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
