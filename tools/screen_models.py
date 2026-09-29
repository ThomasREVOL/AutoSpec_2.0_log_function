#!/usr/bin/env python
"""Quality screen for every trained model on disk, and for every evaluation tag.

Why this exists. The repair catalogue established in September (M31's
calibration note) that runs whose models reach comparable training objectives
agree to about 1 to 2% on every matrix, while a weaker model is worse by a
near-constant factor on all of them. Its protocol was to screen every model
before comparing it. The attribution grid was built without that screen, and
on 25 September three seeds of one configuration reproduced the pattern: two
healthy runs within 2% of each other on all four matrices, one weak run worse
by 24% on all four. This tool runs the screen across everything on disk, so
every published number can be traced to a model whose quality is known.

Two screens, one per training stage, read from logs that already exist:

  backbone   the held-out objective across the backbone's training. Converged
             means best minus the mean of the last 300 evaluations is below
             0.5, the gate used throughout the project; below 3.0 is drifting.
  embedding  the final held-out objective and failure count, plus the epoch at
             which model.pth was last written. Caveat C-17: a model.pth saved
             in the first tenth of training is an under-trained checkpoint,
             and it is the file every evaluation loads.

Two caveats on old logs. Before repair M1 the embedding's failure counter read
a quantity that could never exceed its threshold, so embeddings trained before
early September print 0 failures regardless. And before the 21 September
guard, a run whose selector fired only once left the first epoch's weights in
model.pth; the tool flags that case by comparing timestamps.

Part two maps each evaluation tag to the model it graded, where the summary
recorded it (caveat C-15: many older ones did not), with its thermal1 mean.

Usage, from the repository root on the server:
    python tools/screen_models.py                 # both parts
    python tools/screen_models.py --models        # model census only
    python tools/screen_models.py --tags          # tag mapping only
    python tools/screen_models.py --match SPK09   # tags matching a regex
"""
import argparse
import collections
import glob
import json
import os
import re

ROOT = "checkpoints/randnla/"
HELD = re.compile(r"Held-out Evaluation: Epoch\s+(\d+).*?Log Improvement[^:]*:\s*([-0-9.eE+]+)"
                  r".*?Failure (?:cases|samples):\s*(\d+)/(\d+)")
BEST = re.compile(r"New best log (?:ratio|objective):\s*([-0-9.eE+]+)")


def parse_log(path):
    """Held-out objective per evaluation, final failure count, and the last best save."""
    if not os.path.exists(path):
        return None
    series, fails, total, epoch, last_best, n_best = [], None, None, None, None, 0
    with open(path, errors="ignore") as f:
        for line in f:
            m = HELD.search(line)
            if m:
                epoch = int(m.group(1))
                series.append(float(m.group(2)))
                fails, total = int(m.group(3)), int(m.group(4))
            elif BEST.search(line):
                n_best += 1
                last_best = epoch
    if not series:
        return None
    return dict(series=series, fails=fails, total=total, last_best=last_best,
                n_best=n_best, n_evals=len(series))


def backbone_quality(b):
    if b is None:
        return None, None, None, "no log"
    tail = b["series"][-300:]
    best, mean = max(b["series"]), sum(tail) / len(tail)
    gap = best - mean
    verdict = "converged" if gap < 0.5 else ("drifting" if gap < 3.0 else "NOT CONVERGED")
    return best, mean, gap, verdict


def model_is_final(d):
    """True when model.pth and final_model.pth were written within two minutes of each other."""
    a, b = os.path.join(d, "model.pth"), os.path.join(d, "final_model.pth")
    if not (os.path.exists(a) and os.path.exists(b)):
        return None
    return abs(os.path.getmtime(a) - os.path.getmtime(b)) < 120


def embedding_quality(e, emb_dir):
    if e is None:
        return None, None, None, "?", "no log"
    final = e["series"][-1]
    if e["n_best"] <= 1:
        saved = "final" if model_is_final(emb_dir) else "EPOCH 0"
        early = saved == "EPOCH 0"
    else:
        saved = "ep %s/%d" % (e["last_best"], e["n_evals"])
        early = e["last_best"] is not None and e["last_best"] < 0.1 * e["n_evals"]
    if e["fails"]:
        verdict = "FAILURES"
    elif early:
        verdict = "EARLY CKPT"
    else:
        verdict = "healthy"
    return final, e["fails"], e["total"], saved, verdict


def _int_suffix(s):
    try:
        return int(s.rsplit("_", 1)[-1])
    except ValueError:
        return 0


def describe(emb_dir):
    parts = emb_dir.split("/")
    i = parts.index("embedding")
    bb = parts[:i]
    block = "mlp" if "relu_mlp_norm" in bb else ("lin" if "linear_norm" in bb else "?")
    loss = next((p[5:] for p in bb if p.startswith("loss_")), "?")
    loss = "no-term" if loss == "log_ratio_exp" else loss.replace("log_ratio_exp_", "")
    spike = next((p.replace("shift_0.0", "").lstrip("_") or "clean" for p in bb if p.startswith("shift_")), "?")
    nl = next((p.split("nlayers_")[1] for p in bb if "nlayers_" in p), "?")
    head_ep = next((_int_suffix(p) for p in parts[i:] if p.startswith("head_epochs_")), 0)
    return dict(block=block, loss=loss, spike=spike, nl=nl,
                bb=parts[i - 1].replace("seed_", ""), hd=parts[-1].replace("seed_", ""),
                head_ep=head_ep)


def census(show):
    bb_cache, quality, rows = {}, {}, []
    for log in glob.glob(ROOT + "**/embedding/**/stdout.log", recursive=True):
        emb = os.path.dirname(log).replace(os.sep, "/")
        info = describe(emb)
        if info["head_ep"] < 100:
            continue                                   # 1- and 2-epoch smoke tests
        bdir = emb.split("/embedding/")[0]
        if bdir not in bb_cache:
            bb_cache[bdir] = backbone_quality(parse_log(os.path.join(bdir, "stdout.log")))
        bq = bb_cache[bdir]
        eq = embedding_quality(parse_log(log), emb)
        quality[emb] = (info, bq, eq)
        rows.append((info, bq, eq))
    if show:
        rows.sort(key=lambda r: (r[0]["block"], r[0]["loss"], r[0]["spike"], r[0]["nl"], r[0]["bb"], r[0]["hd"]))
        print("MODEL CENSUS  %d embeddings" % len(rows))
        print("%-3s %-17s %-9s %-2s %-12s %-13s | %6s %6s %5s %-13s | %6s %9s %-11s %s"
              % ("blk", "loss", "spike", "nl", "backbone", "head", "best", "tail", "gap", "backbone",
                 "final", "fails", "model.pth", "embedding"))
        for info, bq, eq in rows:
            best, mean, gap, bv = bq
            final, fails, total, saved, ev = eq
            f = lambda x, p=2: "-" if x is None else ("%.*f" % (p, x))
            print("%-3s %-17s %-9s %-2s %-12s %-13s | %6s %6s %5s %-13s | %6s %9s %-11s %s"
                  % (info["block"], info["loss"][:17], info["spike"][:9], info["nl"], info["bb"][:12],
                     info["hd"][:13], f(best), f(mean), f(gap), bv, f(final),
                     "-" if fails is None else "%d/%d" % (fails, total), saved, ev))
        print()
    return quality


def tag_map(quality, match):
    by_tag = collections.defaultdict(list)
    for p in glob.glob("checkpoints/suitesparse_eval_*/**/*_summary.json", recursive=True):
        p = p.replace(os.sep, "/")
        by_tag[re.sub(r"_rhs\d+$", "", p.split("/")[1])].append(p)
    print("EVALUATION TAGS  thermal1 mean over right-hand sides, and the model behind it")
    print("%-40s %9s %3s  %-40s | %-13s %6s %s" % ("tag", "thermal1", "n", "model", "backbone", "final", "embedding"))
    for tag in sorted(by_tag):
        short = tag.replace("suitesparse_eval_", "")
        if match and not re.search(match, short):
            continue
        ck, t1 = "", []
        for p in by_tag[tag]:
            try:
                d = json.load(open(p))
            except (OSError, ValueError):
                continue
            ck = ck or d.get("autospec_checkpoint_path") or ""
            it = d.get("num_iters_to_rel_res_1e-10_autospec")
            if d.get("problem") == "Schmid/thermal1" and it is not None:
                t1.append(it)
        t1s = "%.1f" % (sum(t1) / len(t1)) if t1 else "-"
        if not ck:
            print("%-40s %9s %3d  %-40s |" % (short, t1s, len(t1), "UNRECORDED (C-15)"))
            continue
        if ROOT not in ck:
            print("%-40s %9s %3d  %-40s |" % (short, t1s, len(t1), "external: " + os.path.basename(ck)))
            continue
        emb = os.path.dirname(ROOT + ck.split(ROOT, 1)[1])
        q = quality.get(emb)
        if q is None:
            print("%-40s %9s %3d  %-40s |" % (short, t1s, len(t1), "not in census: " + emb[-30:]))
            continue
        info, bq, eq = q
        key = "%s %s %s nl%s %s/%s" % (info["block"], info["loss"], info["spike"], info["nl"], info["bb"], info["hd"])
        final = "-" if eq[0] is None else "%.2f" % eq[0]
        print("%-40s %9s %3d  %-40s | %-13s %6s %s" % (short, t1s, len(t1), key[:40], bq[3], final, eq[4]))


def main():
    ap = argparse.ArgumentParser(description="Quality screen for every trained model and evaluation tag.")
    ap.add_argument("--models", action="store_true", help="print the model census only")
    ap.add_argument("--tags", action="store_true", help="print the tag mapping only")
    ap.add_argument("--match", help="only list tags matching this regular expression")
    a = ap.parse_args()
    both = not (a.models or a.tags)
    quality = census(show=a.models or both)
    if a.tags or both:
        tag_map(quality, a.match)


if __name__ == "__main__":
    main()
