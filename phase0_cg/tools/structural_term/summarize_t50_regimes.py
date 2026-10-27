#!/usr/bin/env python
"""Where AutoSpec without L_struct loses iterations on T50's search spectra, and whether a structural
term helps there (worklist T50, step 2; complements tools/summarize_t50.py).

Reading the first summary showed that the ratio (deepest interior dip over the value at the smallest
eigenvalue) misses the failure that costs: when the bottom of the spectrum is a group well separated
from the bulk, every polynomial leaves that group for CG to deflate, so the value at the smallest
eigenvalue says nothing about the bulk. What costs is a band of small preconditioned eigenvalues
inside the bulk. This tool therefore judges by cost, model against model on the same spectrum:

  1. the ratio, positive values only, below 1 and 2, by condition number and input; polynomials
     negative between eigenvalues (ratio <= 0) and indefinite at eigenvalues counted apart
  2. per condition-number band, for spectra whose bottom is a separated group (isolated, pairs or a
     cluster at least 30 times below the bulk) and for the rest: each structural term's PCG count
     over the no-term model's (median, share faster by more than 2%), the no-term model's work
     against Chebyshev, and the two polynomials' interior dip and count of eigenvalues below 0.1
  3. indefinite polynomials by the structure at the top of the spectrum

Usage (local, on the copied shards):
  python tools/summarize_t50_regimes.py job_summary/oct22/t50_step2_*.jsonl
"""
import argparse
import glob
import math

import numpy as np

from summarize_t50 import load

TERMS = ["paper", "log", "omega"]
SOURCES = [("emb|p200", "cheb|p200"), ("emb|p1000", "cheb|p1000"), ("exact", "cheb|p1000")]
BANDS = [(1e2, 1e3), (1e3, 1e4), (1e4, 1e6), (1e6, 1e8 * 1.01)]
GAP = 30.0


def band(p):
    k = p.get("kappa_true", p["kappa"])
    return next(i for i, (lo, hi) in enumerate(BANDS) if lo <= k < hi or (i == 0 and k < lo))


def separated(p):
    return p["bottom"] != "none" and p.get("bottom_gap", 0) >= GAP


def lab(i):
    lo, hi = BANDS[i]
    return f"kappa 1e{round(math.log10(lo))}-1e{round(math.log10(hi))}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    rows = load(sorted({p for f in a.files for p in glob.glob(f)}))
    print(f"{len(rows)} spectra")

    print("\n1. Ratio of the model without L_struct (positive values), by condition number and input")
    print(f"   {'':16s}" + "".join(f"{s:>34s}" for s, _ in SOURCES))
    print(f"   {'':16s}" + "".join(f"{'n   <1     <2   neg.between indef':>34s}" for _ in SOURCES))
    for i in range(len(BANDS)):
        b = [r for r in rows if band(r["params"]) == i]
        cells = []
        for s, _ in SOURCES:
            q = [r["polys"][f"noLs|{s}"] for r in b]
            pos = [x["ratio"] for x in q if x.get("ratio") is not None and x["ratio"] > 0]
            neg = sum(1 for x in q if x.get("ratio") is not None and x["ratio"] <= 0 and not x["negative"])
            ind = sum(1 for x in q if x["negative"])
            cells.append(f"{len(b):4d} {100 * np.mean(np.array(pos) < 1):4.0f}% {100 * np.mean(np.array(pos) < 2):4.0f}% {neg:8d} {ind:5d}")
        print(f"   {lab(i):16s}" + "".join(f"{c:>34s}" for c in cells))

    print("\n2. Structural terms against no term, same spectra and input (pairs where both solved)")
    for sep in (True, False):
        print(f"   {'bottom a group at least 30 times below the bulk' if sep else 'every other spectrum'}")
        for i in range(len(BANDS)):
            b = [r for r in rows if band(r["params"]) == i and separated(r["params"]) == sep]
            if not b:
                continue
            for s, cheb in SOURCES:
                parts = []
                for t in TERMS:
                    x = [r["polys"][f"{t}|{s}"]["pcg"] / r["polys"][f"noLs|{s}"]["pcg"] for r in b
                         if r["polys"][f"{t}|{s}"]["pcg"] and r["polys"][f"noLs|{s}"]["pcg"]]
                    ind = sum(1 for r in b if r["polys"][f"{t}|{s}"]["negative"])
                    parts.append(f"{t} {np.median(x):4.2f} ({100 * np.mean(np.array(x) < 0.98):3.0f}% faster{', ' + str(ind) + ' indef.' if ind else ''})"
                                 if x else f"{t} -")
                w = [12 * r["polys"][f"noLs|{s}"]["pcg"] / (11 * r["polys"][cheb]["pcg"]) for r in b
                     if r["polys"][f"noLs|{s}"]["pcg"] and r["polys"][cheb]["pcg"]]
                d0 = [r["polys"][f"noLs|{s}"]["dip"] for r in b if r["polys"][f"noLs|{s}"].get("dip") is not None]
                d1 = [r["polys"][f"paper|{s}"]["dip"] for r in b if r["polys"][f"paper|{s}"].get("dip") is not None]
                n0 = [r["polys"][f"noLs|{s}"]["below_1e-1"] for r in b]
                n1 = [r["polys"][f"paper|{s}"]["below_1e-1"] for r in b]
                print(f"     {lab(i):15s} n={len(b):3d} {s:9s} " + "; ".join(parts)
                      + f" | no term: W {np.median(w):4.2f}, dip {np.median(d0):.3f}, below 0.1 {np.median(n0):5.0f}"
                      + f" | paper: dip {np.median(d1):.3f}, below 0.1 {np.median(n1):5.0f}")

    print("\n3. Indefinite polynomials (some eigenvalue with lambda P(lambda) <= 0), by the top of the spectrum")
    for top in ("none", "outliers"):
        b = [r for r in rows if r["params"]["top"] == top]
        print(f"   top {top:8s} ({len(b)} spectra): " + "; ".join(
            f"{s} " + " ".join(f"{m} {sum(1 for r in b if r['polys'][f'{m}|{s}']['negative'])}" for m in ["noLs"] + TERMS)
            for s, _ in SOURCES))


if __name__ == "__main__":
    main()
