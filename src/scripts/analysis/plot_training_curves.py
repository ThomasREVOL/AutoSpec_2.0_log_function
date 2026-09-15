#!/usr/bin/env python
"""Overlay loss_obj / loss_reg / test objective across trained models.

Usage:  python src/scripts/analysis/plot_training_curves.py [loss_name ...]
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT = ["log_ratio_exp", "log_ratio_exp_wobj_neumann", "log_ratio_exp_wobj"]


def find_run(loss, seed="6000"):
    hits = [d for d in glob.glob(
        "checkpoints/randnla/**/loss_%s/**/seed_%s" % (loss, seed), recursive=True)
        if "epochs_1300" in d and os.path.exists(os.path.join(d, "all_loss_dict.npy"))]
    if len(hits) != 1:
        print("  %-30s %d matching runs -- skipped" % (loss, len(hits)))
        for h in hits:
            print("      %s" % h)
        return None
    return hits[0]


def main():
    names = sys.argv[1:] or DEFAULT
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for loss in names:
        d = find_run(loss)
        if d is None:
            continue
        ld = np.load(os.path.join(d, "all_loss_dict.npy"), allow_pickle=True).item()
        es = np.load(os.path.join(d, "eval_stats.npy"), allow_pickle=True).item()
        lbl = loss.replace("log_ratio_exp", "base")
        if "loss_obj" in ld:
            x = np.arange(len(ld["loss_obj"])) * 200
            ax[0].plot(x, ld["loss_obj"], lw=1.2, label=lbl)
        if "loss_reg" in ld:
            x = np.arange(len(ld["loss_reg"])) * 200
            ax[1].plot(x, ld["loss_reg"], lw=1.2, label=lbl)
        ax[2].plot(es["step"], es["test_log_objective"], lw=1.2, label=lbl)
        print("  %-30s %s" % (loss, d))

    for a, t, yl in zip(ax,
                        ["Main objective (loss_obj)",
                         "Worst-case guard (loss_reg)",
                         "Reported test objective"],
                        ["loss_obj", "loss_reg", "log improvement"]):
        a.set_title(t)
        a.set_xlabel("training step")
        a.set_ylabel(yl)
        a.grid(alpha=.3)
        a.legend(fontsize=8)
    ax[0].set_yscale("log")
    ax[1].set_yscale("log")
    plt.tight_layout()
    out = "training_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print("\nwritten: %s" % out)


if __name__ == "__main__":
    main()
