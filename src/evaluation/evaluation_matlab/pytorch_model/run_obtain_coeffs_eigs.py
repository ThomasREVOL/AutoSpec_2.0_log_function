import argparse
import os
import sys
import re
import numpy as np
import torch


def pick_device():
    # Keep CPU for MATLAB file-pipe stability unless you explicitly decide otherwise.
    return torch.device("cpu")


def _normalize_state_dict(sd):
    """Handle common training wrappers (e.g., DataParallel adds 'module.')."""
    if not isinstance(sd, dict):
        raise TypeError(f"Expected a state_dict dict, got {type(sd)}")
    if sd and all(k.startswith("module.") for k in sd.keys()):
        sd = {k[len("module."):]: v for k, v in sd.items()}
    return sd


def _infer_num_layers_from_state_dict(sd):
    """Infer number of iterative MLP layers from checkpoint keys, if present."""
    pat = re.compile(r"(?:^|\.)iterative_mlps\.(\d+)\.")
    idxs = []
    for k in sd.keys():
        m = pat.search(k)
        if m:
            idxs.append(int(m.group(1)))
    return (max(idxs) + 1) if idxs else None


def _infer_eigs_dim_from_state_dict(sd):
    """Infer eigs_dim from combinator input weight if possible (often in_dim = 2*eigs_dim)."""
    w = sd.get("combinator.net_1.0.weight", None)
    if w is None:
        return None
    # torch.Size([hidden, in_dim])
    if hasattr(w, "shape") and len(w.shape) == 2:
        in_dim = int(w.shape[1])
        if in_dim % 2 == 0:
            return in_dim // 2
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_path", required=True)
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--output_csv", required=True)

    # Kept for backward compatibility with your MATLAB command.
    ap.add_argument("--degree", type=int, default=10)

    # Paths to the python modules copied into the temp folder.
    ap.add_argument("--model_py", required=True)   # path to autospec_eigs_model.py
    ap.add_argument("--iface_py", required=True)   # path to model_interface_eigs.py

    # These match defaults in model_interface_eigs.py; can be overridden if needed.
    ap.add_argument("--num_approx_eigvals", type=int, default=104)
    ap.add_argument("--test_k_idx", type=int, default=10)
    ap.add_argument("--test_l_idx", type=int, default=100)

    args = ap.parse_args()

    try:
        torch.set_default_device("cpu")
    except Exception:
        pass
    torch.set_default_dtype(torch.float32)
    device = pick_device()

    # Make modules importable from their copied temp directory
    sys.path.insert(0, os.path.dirname(os.path.abspath(args.model_py)))
    sys.path.insert(0, os.path.dirname(os.path.abspath(args.iface_py)))

    import importlib

    # Import by filename stem to avoid hard-coding module names
    model_mod = os.path.splitext(os.path.basename(args.model_py))[0]
    iface_mod = os.path.splitext(os.path.basename(args.iface_py))[0]
    mymodel = importlib.import_module(model_mod)
    iface = importlib.import_module(iface_mod)
    if hasattr(mymodel, "device"):
        mymodel.device = device
    if hasattr(iface, "device"):
        iface.device = device

    # Load checkpoint early so we can infer architecture parameters reliably
    ckpt = torch.load(args.checkpoint_path, map_location="cpu")

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
        saved_args = ckpt.get("args", None) or ckpt.get("config", None)
    else:
        state_dict = ckpt
        saved_args = None

    state_dict = _normalize_state_dict(state_dict)

    inferred_layers = _infer_num_layers_from_state_dict(state_dict)
    degree = int(inferred_layers) if inferred_layers is not None else int(args.degree)

    inferred_eigs_dim = _infer_eigs_dim_from_state_dict(state_dict)
    eigs_dim = int(inferred_eigs_dim) if inferred_eigs_dim is not None else int(args.num_approx_eigvals)

    # Build an args-like object for the model (many repos expect these fields)
    if isinstance(saved_args, dict):
        model_args = argparse.Namespace(**saved_args)
    elif isinstance(saved_args, argparse.Namespace):
        model_args = saved_args
    else:
        model_args = argparse.Namespace()

    # Ensure required fields exist (match model_interface_eigs expectations)
    model_args.degree = getattr(model_args, "degree", degree)
    model_args.num_approx_eigvals = getattr(model_args, "num_approx_eigvals", eigs_dim)
    model_args.test_k_idx = getattr(model_args, "test_k_idx", args.test_k_idx)
    model_args.test_l_idx = getattr(model_args, "test_l_idx", args.test_l_idx)

    # ---- Build model to match model_interface_eigs.py ----
    # model_interface_eigs uses:
    #   base_model = EigsBackbone(..., T=args.degree, num_layers=args.degree, ...)
    #   adapter_model = EigsInputAdapter(base_model)
    #   model = EigsEmbedding(adapter_model, eigs_dim=args.num_approx_eigvals, args=args)
    #
    # The checkpoint you showed expects the adapter nesting:
    #   base_model.base_model.* and base_model.adapter.*
    base_model = mymodel.EigsBackbone(
        m=1000,
        T=degree,
        num_coeffs=4,
        hid_dim=16,
        norm="aq_2_randperm",
        input_dim=5,
        num_layers=degree,
        mlp_block="mlp_norm",
        init_process=False,
    ).to(device)

    adapter_model = mymodel.EigsInputAdapter(base_model).to(device)
    model = mymodel.EigsEmbedding(adapter_model, eigs_dim=eigs_dim, args=model_args).to(device)

    # Load weights
    model.load_state_dict(state_dict)

    model = model.to(device).float()
    model.eval()

    # Load input; force float32
    x = np.loadtxt(args.input_csv, delimiter=",")
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    x_t = torch.tensor(x, device=device, dtype=torch.float32)

    # Helpful diagnostics
    print("DEBUG device selected:", device)
    print("DEBUG inferred degree:", degree, "(arg degree:", args.degree, ")")
    print("DEBUG inferred eigs_dim:", eigs_dim, "(arg num_approx_eigvals:", args.num_approx_eigvals, ")")
    print("DEBUG x_t shape/dtype/device:", tuple(x_t.shape), x_t.dtype, x_t.device)

    # Run inference through the interface
    coeffs = iface.obtain_coefficients(model, x_t, approx_inference=True, args=model_args)
    coeffs = np.asarray(coeffs)
    np.savetxt(args.output_csv, coeffs, delimiter=",")


if __name__ == "__main__":
    main()
