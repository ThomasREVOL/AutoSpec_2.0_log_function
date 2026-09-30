#!/usr/bin/env python
"""Check the cluster spike mode before training on it (worklist item A).

Four checks, and a non-zero exit if any fails, so it can gate a launch:

  1. The default mode is bit-identical to the generator every spiked model so
     far was trained with (read from git at --old_rev), so those models stay
     reproducible and their cache and checkpoint paths stay valid.
  2. An unknown mode is rejected rather than silently treated as the default.
  3. The cluster step keeps the order of the eigenvalues, leaves the two
     largest untouched (the generator's spec[1] filter reads them), and
     inflates kappa by at most SPIKE_GAP_MAX, the same budget as the gap mode.
  4. The cluster mode forms no gap: among the 30 smallest eigenvalues no two
     neighbours are more than a factor 3 apart in more than 1% of spectra,
     where the gap mode does so in most spiked spectra.

Usage, from the repository root:
    python tools/check_spike_modes.py
"""
import argparse
import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

GEN_PATH = "src/utils/generate_eigenspectrum.py"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def generate(M, n, dim, ratio, **kw):
    M.GEN.manual_seed(7)
    torch.manual_seed(7)
    M._SOBOL_ENGINE = torch.quasirandom.SobolEngine(dimension=5, scramble=True, seed=M.SEED)
    with contextlib.redirect_stdout(io.StringIO()):
        return M.generate_linsolve(1, n, dim, spike_ratio=ratio, **kw).reshape(n, dim)


def max_neighbour_ratio(X, k=30):
    X = X.numpy().astype(np.float64)
    t = X[:, -(k + 1):]
    return (t[:, :-1] / t[:, 1:]).max(axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--old_rev", default="ebffa13", help="commit holding the generator the existing spiked models used")
    args = ap.parse_args()
    ok = True

    old_src = subprocess.run(["git", "show", "%s:%s" % (args.old_rev, GEN_PATH)],
                             capture_output=True, text=True, encoding="utf-8", check=True).stdout
    with tempfile.TemporaryDirectory() as tmp:
        old_file = os.path.join(tmp, "old_generator.py")
        with open(old_file, "w", encoding="utf-8") as f:
            f.write(old_src)
        OLD = load_module(old_file, "old_generator")
        NEW = load_module(GEN_PATH, "new_generator")

        same = all(torch.equal(generate(OLD, 300, dim, r), generate(NEW, 300, dim, r)) and
                   torch.equal(generate(OLD, 300, dim, r), generate(NEW, 300, dim, r, spike_mode="gap"))
                   for dim in (100, 1000) for r in (0.0, 0.5, 0.9))
    print("1. default mode bit-identical to %s:  %s" % (args.old_rev, "PASS" if same else "FAIL"))
    ok &= same

    try:
        NEW.generate_linsolve(1, 1, 100, spike_ratio=0.5, spike_mode="clusters")
        rejected = False
    except ValueError:
        rejected = True
    print("2. unknown mode rejected:              %s" % ("PASS" if rejected else "FAIL"))
    ok &= rejected

    base = generate(NEW, 2000, 1000, 0.0)
    NEW.GEN.manual_seed(3)
    infl, order, top = [], True, True
    for s in base:
        c = NEW._add_low_cluster(s.clone())
        infl.append(float(s[-1] / c[-1]))
        order &= bool(torch.all(c[:-1] >= c[1:]))
        top &= bool(torch.equal(c[:2], s[:2]))
    infl = np.array(infl)
    bounded = infl.max() <= NEW.SPIKE_GAP_MAX * (1 + 1e-5)
    print("3. cluster step: order kept %s, top two untouched %s, kappa inflation max %.2f (bound %g):  %s"
          % (order, top, infl.max(), NEW.SPIKE_GAP_MAX, "PASS" if (order and top and bounded) else "FAIL"))
    ok &= order and top and bounded

    print("4. share of spectra with a neighbour ratio above 3 among the 30 smallest, spike ratio 0.9:")
    for dim in (100, 500, 2000):
        g = 100 * np.mean(max_neighbour_ratio(generate(NEW, 1000, dim, 0.9)) > 3)
        c = 100 * np.mean(max_neighbour_ratio(generate(NEW, 1000, dim, 0.9, spike_mode="cluster")) > 3)
        print("   dim %4d   gap %5.1f%%   cluster %5.1f%%" % (dim, g, c))
        ok &= c <= 1.0
    print("VERDICT: " + ("cluster mode as intended, safe to launch" if ok else "NOT as intended, do not launch"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
