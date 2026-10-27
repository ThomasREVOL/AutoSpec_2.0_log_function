#!/usr/bin/env python
"""Summarise the spectrum search of worklist T50, step 2 (tools/search_cluster_spectra.py).

The claim under test (F18): without L_struct, AutoSpec's dips in lambda P(lambda) stay well above its
value at the smallest eigenvalue, where Chebyshev's sink to it. The search tries to break it. This
tool reports, for each source of the backbone's input (the embedding at a 200-step and a 1,000-step
probe, and the exact extreme eigenvalues):

  1. where it fails: the share of spectra where the model without L_struct has a ratio (deepest
     interior dip over its value at the smallest eigenvalue) below 2 and below 5, by each
     structural parameter of the spectrum. Chebyshev on the exact interval has a ratio of 1; on
     the real matrices the model scores 16 to 52, and 3.1 on Dubcova2 at 1,000 steps (D91, T50).
  2. whether it costs iterations there: the model's work against Chebyshev at the same probe
     (cheb|p1000 for the exact input, whose 1,000-step reorthogonalised probe finds the extremes of
     a diagonal matrix of 10,000 eigenvalues), and its PCG count over the deflation model's
     prediction, failing spectra against the rest.
  3. whether L_struct helps there: on the same spectra and the same input, each model with a
     structural term against the model without, in ratio and in PCG iterations. A spectrum counts
     for a term only if that model's ratio is higher and it solves faster (Oleg's criterion).
  4. whether PCG and GMRES agree on each comparison, where both ran.
  5. the worst spectra, with their parameters and every count.

The thresholds 2 and 5 are not a property of CG: they mark dips within a factor 2 or 5 of
Chebyshev's depth relative to the bottom of the spectrum, and the full distribution is printed too.
A difference counts as a win or a loss beyond 2% in iterations (step 1 measured right-hand-side
spreads of 1 to 3%).

Usage (local, on the shards copied from the cluster; any number of files, duplicates dropped):
  python tools/summarize_t50.py job_summary/oct25/t50_step2_*.jsonl
"""
import argparse
import glob
import json
import math
from collections import defaultdict

import numpy as np

MODELS = ["noLs", "paper", "log", "omega"]
TERMS = ["paper", "log", "omega"]
SOURCES = [("emb|p200", "cheb|p200", "embedding, 200-step probe"),
           ("emb|p1000", "cheb|p1000", "embedding, 1,000-step probe"),
           ("exact", "cheb|p1000", "backbone fed the exact eigenvalues")]
COST = {"auto": 12, "cheb": 11}
TIE = 0.02
LEVELS = (2.0, 5.0)


def load(paths):
    rows = {}
    for p in paths:
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:            # a line cut by the time limit
                continue
            rows[r["params"]["index"]] = r
    return [rows[k] for k in sorted(rows)]


def kappa_band(p):
    e = math.log10(p.get("kappa_true", p["kappa"]))
    return "kappa 1e2-1e4" if e < 4 else ("kappa 1e4-1e6" if e < 6 else "kappa 1e6-1e8")


GROUPS = [("all", lambda p: "all"), ("bottom", lambda p: "bottom " + p["bottom"]),
          ("middle", lambda p: "middle " + p["middle"]), ("top", lambda p: "top " + p["top"]),
          ("bulk", lambda p: "bulk " + p["bulk"]), ("kappa", kappa_band)]


def pct(k, n):
    return f"{100.0 * k / n:5.1f}%" if n else "    -"


def q(v, f=np.median):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return f(v) if v else float("nan")


def W(r, name, cheb):
    a, c = r["polys"].get(name, {}).get("pcg"), r["polys"].get(cheb, {}).get("pcg")
    return COST["auto"] * a / (COST["cheb"] * c) if a and c else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--worst", type=int, default=12)
    a = ap.parse_args()
    paths = sorted({p for f in a.files for p in glob.glob(f)})
    rows = load(paths)
    print(f"{len(rows)} spectra from {len(paths)} files")
    if not rows:
        return

    # ---------------------------------------------------------------- 0. the sample
    print("\n0. The sample: spectra per structure, and polynomials that failed outright")
    for gname, g in GROUPS[1:]:
        c = defaultdict(int)
        for r in rows:
            c[g(r["params"])] += 1
        print("   " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    names = sorted({k for r in rows for k in r["polys"]})
    bad = []
    for nm in names:
        neg = sum(1 for r in rows if (r["polys"].get(nm, {}).get("negative") or 0) > 0)
        nc = sum(1 for r in rows if nm in r["polys"] and r["polys"][nm].get("pcg") is None)
        if neg or nc:
            bad.append(f"{nm} {neg} indefinite, {nc} PCG not converged")
    print("   " + ("; ".join(bad) if bad else "every polynomial positive on every spectrum, every PCG converged"))

    for src, cheb, label in SOURCES:
        base = f"noLs|{src}"
        have = [r for r in rows if base in r["polys"]]
        if not have:
            continue
        print(f"\n==================== input: {label}  ({len(have)} spectra; Chebyshev reference {cheb})")
        # a ratio <= 0 means lambda P(lambda) < 0 between eigenvalues, not a deep dip: left out with the spectra without a dip
        ratio = lambda r, m=base: (lambda x: x if x is not None and x > 0 else None)(r["polys"][m].get("ratio"))

        # ---------------------------------------------------------------- 1. where it fails
        rs = [ratio(r) for r in have]
        qs = np.nanpercentile([x for x in rs if x is not None], [5, 10, 25, 50, 75]) if any(x is not None for x in rs) else []
        print("1. Ratio of the model without L_struct: 5th, 10th, 25th, 50th, 75th percentiles "
              + ", ".join(f"{x:.1f}" for x in qs) + f"   (Chebyshev on its interval: median {q([r['polys'][cheb].get('ratio') for r in have]):.2f})")
        print(f"   {'':22s} {'n':>5s} {'ratio<2':>8s} {'ratio<5':>8s}  {'median ratio':>12s}")
        for gname, g in GROUPS:
            bucket = defaultdict(list)
            for r in have:
                bucket[g(r["params"])].append(r)
            for key in sorted(bucket):
                b = bucket[key]
                v = [ratio(r) for r in b]
                print(f"   {key:22s} {len(b):5d} {pct(sum(1 for x in v if x is not None and x < 2), len(b)):>8s} "
                      f"{pct(sum(1 for x in v if x is not None and x < 5), len(b)):>8s}  {q(v):12.1f}")

        # ---------------------------------------------------------------- 2. does it cost iterations
        print("2. Cost where it fails. Work against Chebyshev (median [10th, 90th]) and PCG over the deflation model's prediction")
        for lo, hi, lab in ((0, 2, "ratio < 2"), (2, 5, "2 <= ratio < 5"), (5, math.inf, "ratio >= 5")):
            b = [r for r in have if ratio(r) is not None and lo <= ratio(r) < hi]
            if not b:
                print(f"   {lab:16s}    0 spectra")
                continue
            w = [W(r, base, cheb) for r in b]
            pd = [r["polys"][base]["pcg"] / r["polys"][base]["deflation_pred"] for r in b
                  if r["polys"][base].get("pcg") and r["polys"][base].get("deflation_pred")]
            print(f"   {lab:16s} {len(b):4d} spectra   W {q(w):.3f} [{q(w, lambda x: np.percentile(x, 10)):.3f}, "
                  f"{q(w, lambda x: np.percentile(x, 90)):.3f}]   loses to Chebyshev on {pct(sum(1 for x in w if x and x > 1 + TIE), len(b))}"
                  f"   PCG / predicted {q(pd):.2f}")
        none_r = sum(1 for r in have if ratio(r) is None)
        if none_r:
            print(f"   ({none_r} spectr{'um' if none_r == 1 else 'a'} with no positive interior minimum, left out: no dip, or lambda P(lambda) negative between eigenvalues)")


        # ---------------------------------------------------------------- 3. does L_struct help there
        print("3. Each model with a structural term against the one without, same spectra and input")
        print(f"   {'':8s} {'subset':16s} {'n':>5s} {'PCG ratio med':>13s} {'faster':>7s} {'slower':>7s} {'higher ratio':>12s} {'counts for term':>15s}")
        for t in TERMS:
            name = f"{t}|{src}"
            for lab, sel in (("all", lambda r: True), ("noLs ratio < 5", lambda r: ratio(r) is not None and ratio(r) < 5),
                             ("noLs ratio < 2", lambda r: ratio(r) is not None and ratio(r) < 2)):
                b = [r for r in have if name in r["polys"] and sel(r)
                     and r["polys"][name].get("pcg") and r["polys"][base].get("pcg")]
                if not b:
                    print(f"   {t:8s} {lab:16s}     0")
                    continue
                pr = [r["polys"][name]["pcg"] / r["polys"][base]["pcg"] for r in b]
                hr = [(ratio(r, name) or 0) > (ratio(r) or 0) for r in b]
                cf = sum(1 for x, h in zip(pr, hr) if x < 1 - TIE and h)
                print(f"   {t:8s} {lab:16s} {len(b):5d} {np.median(pr):13.3f} {pct(sum(1 for x in pr if x < 1 - TIE), len(b)):>7s} "
                      f"{pct(sum(1 for x in pr if x > 1 + TIE), len(b)):>7s} {pct(sum(hr), len(b)):>12s} {pct(cf, len(b)):>15s}")

        # ---------------------------------------------------------------- 4. PCG and GMRES
        agree = tot = 0
        gp = []
        for r in have:
            for t in TERMS + ["cheb"]:
                other = cheb if t == "cheb" else f"{t}|{src}"
                x, y = r["polys"][base], r["polys"].get(other, {})
                if x.get("gmres") and y.get("gmres") and x.get("pcg") and y.get("pcg"):
                    dp, dg = y["pcg"] - x["pcg"], y["gmres"] - x["gmres"]
                    if abs(dp) > TIE * x["pcg"] or abs(dg) > TIE * x["gmres"]:
                        tot += 1
                        agree += (dp > 0) == (dg > 0)
            if r["polys"][base].get("gmres") and r["polys"][base].get("pcg"):
                gp.append(r["polys"][base]["gmres"] / r["polys"][base]["pcg"])
        print(f"4. GMRES over PCG for the model without L_struct: median {q(gp):.3f} ({len(gp)} spectra); "
              f"comparisons against it that differ by more than 2%: same sign under both solvers in {agree} of {tot}")

        # ---------------------------------------------------------------- 5. the worst spectra
        worst = sorted([r for r in have if ratio(r) is not None], key=ratio)[:a.worst]
        print(f"5. The {len(worst)} spectra with the lowest ratio for the model without L_struct")
        print(f"   {'index':>5s} {'kappa':>8s} {'bulk':5s} {'eta':>4s} {'bottom':12s} {'middle':8s} {'top':8s} | ratio "
              + " ".join(f"{m:>6s}" for m in MODELS) + " | PCG " + " ".join(f"{m:>5s}" for m in MODELS + ["cheb"]))
        for r in worst:
            p = r["params"]
            bottom = p["bottom"] + (f"{p.get('bottom_m', '')}" if p["bottom"] != "none" else "")
            rts = " ".join(f"{(r['polys'].get(f'{m}|{src}', {}).get('ratio') or float('nan')):6.1f}" for m in MODELS)
            its = " ".join(f"{str(r['polys'].get(f'{m}|{src}', {}).get('pcg')):>5s}" for m in MODELS)
            print(f"   {p['index']:5d} {p.get('kappa_true', p['kappa']):8.1e} {p['bulk'][:5]:5s} {p['eta']:4.1f} {bottom:12s} "
                  f"{p['middle']:8s} {p['top']:8s} | {rts}      | {its} {str(r['polys'][cheb].get('pcg')):>5s}")


if __name__ == "__main__":
    main()
