#!/usr/bin/env python
"""Summarise probe-sweep results by tag: AutoSpec and Chebyshev iterations and the work ratio.

Reads every checkpoints/suitesparse_eval_<TAG>_PROBE<P>_<BS>_<HS>_rhs<seed>/ written by
src/scripts/slurm/autospec_probe_sweep.sbatch and prints, for each tag, problem and probe length,
the mean iterations to 1e-10 over the right-hand sides on which both methods converged, and the
work ratio W = (D + 2) N_AutoSpec / (d N_Chebyshev) (D the AutoSpec layers, d the Chebyshev
degree; below 1 means AutoSpec does less work). With --small-eigs it summarises the CSV of
tools/count_small_eigs.py instead, grouped by backbone input size and training spectra.

Usage, from the repository root:
  python tools/summarize_sweeps.py --list                      # every tag on disk, with counts
  python tools/summarize_sweeps.py --tags 'T9_|T7_'            # a regular expression on the tag
  python tools/summarize_sweeps.py --small-eigs ~/autospec_project/small_eigs.csv
"""
import argparse
import collections
import csv
import glob
import json
import os
import re

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))  # the repository root
DIR_RE = re.compile(r"suitesparse_eval_(.+)_PROBE(\d+)_(\d+)_(\d+)_rhs(\d+)$")


def load():
    rows = []
    for d in glob.glob(os.path.join(ROOT, "checkpoints", "suitesparse_eval_*_PROBE*_rhs*")):
        m = DIR_RE.search(os.path.basename(d))
        if not m:
            continue
        tag, P, bs, hs, rhs = m.group(1), int(m.group(2)), m.group(3), m.group(4), int(m.group(5))
        for dp, _, fs in os.walk(d):
            for f in fs:
                if not f.endswith("summary.json"):
                    continue
                try:
                    s = json.load(open(os.path.join(dp, f)))
                except Exception:
                    continue
                rows.append(dict(tag=tag, probe=P, seeds=f"{bs}/{hs}", rhs=rhs, problem=s.get("problem"),
                                 D=s.get("autospec_model_degree"), d=s.get("preconditioner_matvec_degree"),
                                 a=s.get("num_iters_to_rel_res_1e-10_autospec"),
                                 c=s.get("num_iters_to_rel_res_1e-10_chebyshev"),
                                 restart=s.get("cg_restart"), scale=s.get("autospec_scale_margin"),
                                 ckpt=s.get("autospec_checkpoint_path")))
    return rows


def table(rows):
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["tag"], r["problem"], r["probe"])].append(r)
    last = None
    for (tag, prob, P) in sorted(g, key=lambda k: (k[0], str(k[1]), -k[2])):
        rs = g[(tag, prob, P)]
        both = [r for r in rs if r["a"] is not None and r["c"] is not None]
        a_all = [r["a"] for r in rs if r["a"] is not None]
        if tag != last:
            r0 = rs[0]
            print(f"\n== {tag}   seeds {r0['seeds']}   AutoSpec {r0['D']} layers, Chebyshev degree {r0['d']}, "
                  f"scale {r0['scale']}, restart {r0['restart']}")
            print(f"   {'problem':34s} {'probe':>5s} {'AutoSpec':>9s} {'Cheb':>8s} {'W':>6s}  rhs (both / AutoSpec / all)")
            last = tag
        if both:
            A = np.mean([r["a"] for r in both]); C = np.mean([r["c"] for r in both])
            D, d = rs[0]["D"], rs[0]["d"]
            W = (D + 2) * A / (d * C) if D and d else float("nan")
            print(f"   {str(prob):34s} {P:5d} {A:9.1f} {C:8.1f} {W:6.3f}  {len(both)}/{len(a_all)}/{len(rs)}")
        else:
            A = np.mean(a_all) if a_all else float("nan")
            print(f"   {str(prob):34s} {P:5d} {A:9.1f} {'-':>8s} {'-':>6s}  0/{len(a_all)}/{len(rs)}  (Chebyshev did not converge)")


def small_eigs(path):
    g = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.expanduser(path))):
        train = r["model"].split("_")[1]                       # clean, clu0.5, clu0.9
        g[(r["problem"], int(r["probe"]), train, int(r["input_dim"]))].append(r)
    models = collections.defaultdict(set)
    for r in csv.DictReader(open(os.path.expanduser(path))):
        models[(r["model"].split("_")[1], int(r["input_dim"]))].add(r["model"])
    print("models per group:", {f"{k[0]} in{k[1]}": len(v) for k, v in sorted(models.items())})
    print(f"\n{'problem':22s} {'probe':>5s} {'training':>8s} | {'input 5: <0.1  <0.25  pred':>28s} | {'input 20: <0.1  <0.25  pred':>29s}")
    for prob in sorted({k[0] for k in g}):
        for P in sorted({k[1] for k in g}, reverse=True):
            for train in ("clean", "clu0.5", "clu0.9"):
                cells = []
                for dim in (5, 20):
                    rs = g.get((prob, P, train, dim), [])
                    if rs:
                        cells.append(f"{np.mean([int(r['below_0.1']) for r in rs]):12.1f} {np.mean([int(r['below_0.25']) for r in rs]):6.1f} {np.nanmean([float(r['predicted_iters']) for r in rs]):6.1f}")
                    else:
                        cells.append(f"{'-':>26s}")
                if any(c.strip() != "-" for c in cells):
                    print(f"{prob:22s} {P:5d} {train:>8s} | {cells[0]:>28s} | {cells[1]:>29s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default=None, help="regular expression on the tag")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--small-eigs", default=None)
    args = ap.parse_args()
    if args.small_eigs:
        small_eigs(args.small_eigs)
        return
    rows = load()
    if args.list:
        c = collections.Counter(r["tag"] for r in rows)
        for t in sorted(c):
            print(f"{t:40s} {c[t]:5d} solves")
        return
    if args.tags:
        rows = [r for r in rows if re.search(args.tags, r["tag"])]
    table(rows)


if __name__ == "__main__":
    main()
