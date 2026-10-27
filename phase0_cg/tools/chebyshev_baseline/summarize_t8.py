#!/usr/bin/env python
"""Summarise the T8 runs: the authors' Chebyshev against ours, and how much each one spreads.

Reads checkpoints/suitesparse_eval_T8_<variant>_PROBE<P>_0_0_rhs<seed>/ (written by
src/scripts/slurm/t8_chebyshev_variants.sbatch) and prints, per matrix and probe length, for each
Chebyshev variant: its iterations to 1e-10 over the right-hand sides (mean, standard deviation,
lowest and highest, and how many converged) and the work ratio W against AutoSpec, each method
charged its own matrix-vector products per CG iteration (AutoSpec 12; odd11 11, even12 and
matlab 12). AutoSpec's own count is printed once per variant as a check: it should not depend on
the variant, since only the Chebyshev polynomial changes.

The question (Q12, Q4): does the authors' construction spread across probes where ours does not,
and is it the even degree (even12 against odd11) or the off-by-one recurrence (matlab against
even12)?

Usage, from the repository root:
  python tools/summarize_t8.py
"""
import collections
import glob
import json
import os
import re

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))  # the repository root
DIR_RE = re.compile(r"suitesparse_eval_T8_(odd11|even12|matlab)_PROBE(\d+)_0_0_rhs(\d+)$")
COST = {"odd11": 11, "even12": 12, "matlab": 12}
ORDER = ("odd11", "even12", "matlab")


def main():
    runs = collections.defaultdict(list)
    for d in glob.glob(os.path.join(ROOT, "checkpoints", "suitesparse_eval_T8_*")):
        m = DIR_RE.search(os.path.basename(d))
        if not m:
            continue
        var, P, seed = m.group(1), int(m.group(2)), int(m.group(3))
        for dp, _, fs in os.walk(d):
            for f in fs:
                if f.endswith("summary.json"):
                    s = json.load(open(os.path.join(dp, f)))
                    runs[(s.get("problem"), P, var)].append(
                        (seed, s.get("num_iters_to_rel_res_1e-10_chebyshev"), s.get("num_iters_to_rel_res_1e-10_autospec")))
    if not runs:
        print("no T8 runs found"); return
    probs = sorted({k[0] for k in runs}); probes = sorted({k[1] for k in runs}, reverse=True)
    print("Chebyshev iterations to 1e-10 over the right-hand sides: mean (sd) [lowest, highest] converged/run;"
          " W = 12 N_AutoSpec / (c N_Chebyshev), on the right-hand sides where both converged")
    for prob in probs:
        for P in probes:
            print(f"\n== {prob}   probe {P}")
            for var in ORDER:
                rs = runs.get((prob, P, var))
                if not rs:
                    continue
                ch = np.array([r[1] for r in rs if r[1] is not None], dtype=float)
                both = [(r[1], r[2]) for r in rs if r[1] is not None and r[2] is not None]
                asp = np.array([r[2] for r in rs if r[2] is not None], dtype=float)
                W = np.mean([12 * a / (COST[var] * c) for c, a in both]) if both else float("nan")
                print(f"   {var:7s} Chebyshev {ch.mean():8.1f} ({ch.std():6.1f}) [{ch.min():6.0f}, {ch.max():6.0f}] {len(ch)}/{len(rs)}"
                      f"   W {W:6.3f}   AutoSpec {asp.mean():7.1f} (check)" if len(ch) else
                      f"   {var:7s} Chebyshev: no right-hand side converged ({len(rs)} run)")


if __name__ == "__main__":
    main()
