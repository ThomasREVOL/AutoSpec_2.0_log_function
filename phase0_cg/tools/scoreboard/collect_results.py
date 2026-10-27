#!/usr/bin/env python3
import argparse
import csv
import json
import os
import sys


def find_summaries(root):
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.endswith("summary.json"):
                yield os.path.join(dirpath, fn)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root", nargs="?",
        default=os.path.expanduser(
            "~/autospec_project/autospec_dev/checkpoints/suitesparse_eval"))
    parser.add_argument("--csv", default=None,
                        help="optional path to also write a CSV")
    args = parser.parse_args()

    rows = []
    for path in sorted(find_summaries(args.root)):
        try:
            with open(path) as f:
                s = json.load(f)
        except Exception as e:
            print(f"WARN: could not parse {path}: {e}", file=sys.stderr)
            continue

        cheb_iters = s.get("num_iters_to_rel_res_1e-10_chebyshev")
        auto_iters = s.get("num_iters_to_rel_res_1e-10_autospec")
        overhead = None
        if cheb_iters and auto_iters:
            overhead = 100.0 * (auto_iters - cheb_iters) / cheb_iters

        rows.append({
            "problem": s.get("problem"),
            "n": s.get("matrix_size"),
            "autospec_B": s.get("autospec_B"),
            "cheb_final_res": s.get("final_rel_res_chebyshev"),
            "cheb_iters@1e-10": cheb_iters,
            "auto_final_res": s.get("final_rel_res_autospec"),
            "auto_iters@1e-10": auto_iters,
            "auto_vs_cheb_pct": overhead,
            "path": path,
        })

    if not rows:
        print(f"No summary.json files found under {args.root}")
        return

    cols = ["problem", "n", "autospec_B", "cheb_iters@1e-10",
            "auto_iters@1e-10", "auto_vs_cheb_pct"]

    def cell(r, c):
        v = r[c]
        if c == "auto_vs_cheb_pct":
            return f"{v:+.1f}%" if v is not None else "n/a"
        return "n/a" if v is None else str(v)

    widths = {c: max(len(c), max(len(cell(r, c)) for r in rows)) for c in cols}

    def fmt_row(vals):
        return "  ".join(v.ljust(widths[c]) for c, v in zip(cols, vals))

    print(fmt_row(cols))
    print(fmt_row(["-" * widths[c] for c in cols]))
    for r in rows:
        print(fmt_row([cell(r, c) for c in cols]))

    print("\n(auto_vs_cheb_pct: positive = AutoSpec needed more iterations than "
          "Chebyshev at matched matvec cost; negative = AutoSpec won)")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nCSV written to {args.csv}")


if __name__ == "__main__":
    main()
