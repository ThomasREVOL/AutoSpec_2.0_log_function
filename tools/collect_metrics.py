"""Report accuracy, cost and robustness metrics for AutoSpec experiments.

The project success criteria are framed as an accuracy-cost tradeoff, plus
robustness and generalisation. This tool reports all three axes:

  accuracy    iterations to a fixed residual, and the residual actually achieved
  cost        wall-clock solve time, and the ratio against the Chebyshev baseline
  robustness  whether the backbone converged, and how many samples failed

Accuracy and cost come from the evaluation directories; robustness comes from the
training logs, so both are worth passing.

Usage:
    # accuracy and cost
    python tools/collect_metrics.py checkpoints/suitesparse_eval_MLP_6000_42
    python tools/collect_metrics.py --csv metrics.csv checkpoints/suitesparse_eval_*

    # robustness, from a training stdout.log (repeatable)
    python tools/collect_metrics.py --train-log path/to/backbone/stdout.log \
                                    --train-log path/to/embedding/stdout.log

    # both at once
    python tools/collect_metrics.py checkpoints/suitesparse_eval_MLP_6000_42 \
                                    --train-log path/to/backbone/stdout.log

Wall-clock caveat: on a shared cluster node, repeated runs of a near-identical
preconditioner have been observed to differ by around 10 percent in time, versus
about 1 percent in iteration count. Treat time as supporting evidence, not as the
primary measure, until a change actually alters the work done per iteration.
"""

import argparse
import csv
import glob
import os
import re

import numpy as np

TOL = 1e-10
METHODS = ("autospec", "chebyshev")
CONVERGED_GAP = 0.5     # best minus tail mean below this counts as converged.
                        # The tail RANGE is a poor criterion: it measures jitter,
                        # not whether the run settled somewhere good. Healthy runs
                        # show gaps of 0.03-0.07; a run that drifted off its peak
                        # showed 2.14 and an outright failure 12.52.
TAIL = 300


# ---------------------------------------------------------------- accuracy / cost

def iters_to_tol(rel_res, tol=TOL):
    """First iteration index at which the relative residual is at or below tol."""
    hit = np.nonzero(np.asarray(rel_res, dtype=float) <= tol)[0]
    return int(hit[0]) if hit.size else None


def read_matrix(stats_path):
    """Extract per-method metrics from one *_stats.npz file."""
    z = np.load(stats_path, allow_pickle=True)
    row = {}
    for m in METHODS:
        rk, tk = "hist_rel_res_" + m, "hist_time_" + m
        if rk not in z.files:
            continue
        rel = np.ravel(z[rk]).astype(float)
        row[m + "_iters"] = iters_to_tol(rel)
        row[m + "_final_res"] = float(rel[-1]) if rel.size else None
        if tk in z.files:
            t = np.ravel(z[tk]).astype(float)
            row[m + "_time_s"] = float(t[-1]) if t.size else None
    return row


def scan(root):
    """Collect one row per matrix under an evaluation directory."""
    rows = []
    pattern = os.path.join(root, "**", "*_stats.npz")
    for stats_path in sorted(glob.glob(pattern, recursive=True)):
        rel = os.path.relpath(stats_path, root)
        row = {"run": os.path.basename(os.path.normpath(root)),
               "matrix": rel.split(os.sep)[0]}
        row.update(read_matrix(stats_path))
        rows.append(row)
    return rows


def ratio(num, den):
    if num is None or den in (None, 0):
        return None
    return num / den


def fmt(value, spec=""):
    if value is None:
        return "-"
    return format(value, spec) if spec else str(value)


def report_eval(rows):
    for r in rows:
        r["iters_vs_cheb"] = ratio(r.get("autospec_iters"), r.get("chebyshev_iters"))
        r["time_vs_cheb"] = ratio(r.get("autospec_time_s"), r.get("chebyshev_time_s"))

    run_w = max(len(r["run"]) for r in rows) + 2
    mat_w = max(len(r["matrix"]) for r in rows) + 2
    header = ("run".ljust(run_w) + "matrix".ljust(mat_w)
              + "cheb_it".rjust(9) + "auto_it".rjust(9) + "it_ratio".rjust(10)
              + "cheb_s".rjust(10) + "auto_s".rjust(10) + "t_ratio".rjust(10)
              + "auto_res".rjust(12) + "cheb_res".rjust(12))
    print()
    print("=== ACCURACY AND COST " + "=" * max(0, len(header) - 22))
    print(header)
    print("-" * len(header))
    for r in rows:
        print(r["run"].ljust(run_w) + r["matrix"].ljust(mat_w)
              + fmt(r.get("chebyshev_iters")).rjust(9)
              + fmt(r.get("autospec_iters")).rjust(9)
              + fmt(r.get("iters_vs_cheb"), ".3f").rjust(10)
              + fmt(r.get("chebyshev_time_s"), ".2f").rjust(10)
              + fmt(r.get("autospec_time_s"), ".2f").rjust(10)
              + fmt(r.get("time_vs_cheb"), ".3f").rjust(10)
              + fmt(r.get("autospec_final_res"), ".2e").rjust(12)
              + fmt(r.get("chebyshev_final_res"), ".2e").rjust(12))
    print()
    print("Ratios below 1.0 mean AutoSpec beat Chebyshev; iterations are measured at a "
          "relative residual of {0:.0e}.".format(TOL))
    print("Wall-clock carries roughly 10 percent run-to-run noise on a shared node; "
          "iteration counts carry roughly 1 percent.")


# ------------------------------------------------------------------- robustness

OBJ_RE = re.compile(r"^Evaluation: Epoch\s+(\d+).*?"
                    r"(?:objective\)|AutoSpec Log Improvement):\s*(-?[\d.]+)")
FAIL_RE = re.compile(r"Failure (?:samples|cases):\s*(\d+)\s*/\s*(\d+)")


def read_train_log(path):
    """Convergence and failure statistics from a training stdout.log."""
    epochs, values, fails = [], [], None
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if not line.startswith("Evaluation: Epoch"):
                continue
            m = OBJ_RE.match(line)
            if m:
                epochs.append(int(m.group(1)))
                values.append(float(m.group(2)))
            f = FAIL_RE.search(line)
            if f:
                fails = (int(f.group(1)), int(f.group(2)))
    if not values:
        return None
    v = np.asarray(values, dtype=float)
    tail = v[-TAIL:]
    return {
        "log": path,
        "epochs": len(v),
        "best": float(v.max()),
        "final": float(v[-1]),
        "best_minus_final": float(v.max() - v[-1]),
        "tail_range": float(tail.max() - tail.min()),
        "tail_mean": float(tail.mean()),
        "converged": bool((v.max() - tail.mean()) < CONVERGED_GAP),
        "failures": fails,
    }


def report_train(rows):
    print()
    print("=== ROBUSTNESS " + "=" * 80)
    for r in rows:
        short = os.sep.join(r["log"].split(os.sep)[-4:])
        fail = "-" if r["failures"] is None else "{0}/{1}".format(*r["failures"])
        print("  ..." + short)
        print("    epochs={0}  best={1:.3f}  final={2:.3f}  best-final={3:.3f}"
              .format(r["epochs"], r["best"], r["final"], r["best_minus_final"]))
        print("    last {0}: mean={1:.3f}  range={2:.3f}  best-mean={3:.3f}  ->  {4}   failures={5}"
              .format(TAIL, r["tail_mean"], r["tail_range"], r["best"] - r["tail_mean"],
                      "CONVERGED" if r["converged"] else "DID NOT CONVERGE", fail))
    print()
    print("A run that did not converge is not a data point about the change under "
          "test; rerun or exclude it.")


# ------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="*", help="evaluation directories (accuracy and cost)")
    ap.add_argument("--train-log", action="append", default=[], dest="train_logs",
                    help="training stdout.log to assess convergence (repeatable)")
    ap.add_argument("--csv", help="also write the accuracy/cost rows to this CSV file")
    args = ap.parse_args()

    if not args.dirs and not args.train_logs:
        ap.error("give at least one evaluation directory or --train-log")

    rows = []
    for d in args.dirs:
        if not os.path.isdir(d):
            print("SKIP (not a directory): " + d)
            continue
        found = scan(d)
        if not found:
            print("SKIP (no *_stats.npz found): " + d)
        rows.extend(found)
    if rows:
        report_eval(rows)
    elif args.dirs:
        print("No evaluation data found.")

    trows = []
    for p in args.train_logs:
        if not os.path.isfile(p):
            print("SKIP (no such log): " + p)
            continue
        r = read_train_log(p)
        if r is None:
            print("SKIP (no Evaluation lines): " + p)
        else:
            trows.append(r)
    if trows:
        report_train(trows)

    if args.csv and rows:
        fields = ["run", "matrix",
                  "chebyshev_iters", "autospec_iters", "iters_vs_cheb",
                  "chebyshev_time_s", "autospec_time_s", "time_vs_cheb",
                  "autospec_final_res", "chebyshev_final_res"]
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print("CSV written to " + args.csv)


if __name__ == "__main__":
    main()
