#!/usr/bin/env python
"""Usability screen for every trained model on disk, and for every evaluation tag.

The question it answers. A training run is usable only for a reason that is
understood, never by chance. The embedding loads the backbone's *best*
checkpoint, so on a training curve that settled onto a plateau the saved model
is typical of where training lives, while on a curve that never settled the
saved model is simply the highest peak the selector happened to catch, and a
second seed would catch a different one. The screen therefore asks, for each
stage, whether the saved model is typical of the plateau its training reached.

Run level, one verdict per training stage, read from logs that already exist:

  plateau     the median of the last evaluations lies within 0.5 of the best,
              so the saved model is typical of where training settled. The
              median, not the mean, because a handful of collapsed epochs have
              enormous residual error and would otherwise drag the tail to
              -900 on a run that sat on its plateau the rest of the time.
              Collapses (evaluations below zero, i.e. worse than no
              preconditioner at all) are counted separately: they describe
              instability, not whether the saved model is representative.
  PEAK ONLY   the best lies more than 0.5 above that median: the saved model
              is a peak the run passed through, and its quality is chance.

The backbone uses its last 300 evaluations, the embedding its last 100. The
embedding must also end with at most 1% of its held-out samples failing, have
written model.pth after the first tenth of training (caveat C-17), and have
completed at least 90% of its epochs. A run is usable when both stages pass.

Why 1% and not zero. On 29 September zero rejected two runs that solved as
fast as their healthy neighbours, with 1 and 3 failures out of 1280. Every
genuinely broken embedding on disk had 124 or more; nothing lies in between.

Between stages. `--check RUN_DIR` applies the rule to one backbone or one
embedding directory, prints the reason for each verdict, writes it into the
directory as usability.json, and exits 1 if the run is not usable (2 if there
is no log to judge). The launchers call it after each training stage, so a
backbone that fails is never given an embedding and an embedding that fails is
never evaluated, and the job shows FAILED instead of COMPLETED.

Configuration level. Runs are grouped by block, objective, training spikes,
depth, embedding recipe and generator, and two properties are reported
separately, because agreement among the seeds that happened to train says
nothing about how often training works:

  reliability   backbone seeds with a usable run, out of backbone seeds trained
  consistency   whether the passing seeds' final embedding scores agree to
                within 0.5, about 3% of a thermal1 solve at the slope measured
                on 25 September (8.7 iterations per unit)

A backbone refused by the launcher's first gate never gets an embedding, so it
cannot be found through embedding logs. It is read instead from the
usability.json the gate wrote, listed separately in the census, and counted as
a failed seed in every recipe group trained on the same backbone configuration
(or in a group of its own when there is none). Without that, every gated batch
would look more reliable than it is. Only refusals the gate recorded count: a
backbone with no usability.json may still be training. Read a batch only after
its jobs have finished, since an embedding still training is judged INCOMPLETE.

ESTABLISHED needs both: every seed trained passed, at least two of them, and
they agree. CONSISTENT, UNRELIABLE means the seeds that passed agree but some
seeds failed; UNRELIABLE, ONE PASS that only one of several passed. Two or
three seeds can expose an unreliable configuration but never prove a reliable
one: with two passes out of two, a failure rate as high as about 78% is still
consistent with the data at 95% confidence. Consistency compares seeds within
one configuration only, since across objectives a lower score can be the
genuine effect of the change.

The generator is read from provenance.json when a run has one. Otherwise the
tool can only use a label in the backbone directory name such as PRE_M30, and
unlabelled runs are grouped together on the assumption that they share the
current generator (caveat C-15), which the output marks with a question mark.

Two caveats on old logs. Before repair M1 the embedding's failure counter read
a quantity that could never exceed its threshold, so embeddings trained before
early September print 0 failures regardless. And before the 21 September
guard, a run whose selector fired only once left the first epoch's weights in
model.pth; the tool flags that case by comparing timestamps.

Usage, from the repository root on the server:
    python tools/screen_models.py                 # all three parts
    python tools/screen_models.py --models        # run census only
    python tools/screen_models.py --configs       # configuration verdicts only
    python tools/screen_models.py --tags          # tag mapping only
    python tools/screen_models.py --tags --match SPK09
"""
import argparse
import collections
import glob
import json
import os
import re
import statistics

ROOT = "checkpoints/randnla/"
TAIL_BB, TAIL_EMB = 300, 100      # evaluations whose median defines the plateau
GAP = 0.5                         # best may sit at most this far above that median
AGREE = 0.5                       # usable seeds of one configuration must agree this well
MAX_FAIL = 0.01                   # largest fraction of held-out samples still failing at the end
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


def plateau(series, tail_len):
    """Best, median of the tail, the gap between them, and collapses in the tail."""
    tail = series[-tail_len:]
    best, med = max(series), statistics.median(tail)
    return best, med, best - med, sum(v < 0 for v in tail)


def backbone_quality(b):
    if b is None:
        return dict(best=None, median=None, gap=None, collapses=None, verdict="no log")
    if b["n_evals"] < TAIL_BB:
        return dict(best=max(b["series"]), median=None, gap=None, collapses=None, verdict="too short")
    best, med, gap, col = plateau(b["series"], TAIL_BB)
    return dict(best=best, median=med, gap=gap, collapses=col,
                verdict="plateau" if gap < GAP else "PEAK ONLY")


def model_is_final(d):
    """True when model.pth and final_model.pth were written within two minutes of each other."""
    a, b = os.path.join(d, "model.pth"), os.path.join(d, "final_model.pth")
    if not (os.path.exists(a) and os.path.exists(b)):
        return None
    return abs(os.path.getmtime(a) - os.path.getmtime(b)) < 120


def embedding_quality(e, emb_dir, head_ep):
    if e is None:
        return dict(final=None, fails=None, total=None, saved="?", gap=None, collapses=None, verdict="no log")
    if e["n_best"] <= 1:
        saved = "final" if model_is_final(emb_dir) else "EPOCH 0"
        early = saved == "EPOCH 0"
    else:
        saved = "ep %s/%d" % (e["last_best"], e["n_evals"])
        early = e["last_best"] is not None and e["last_best"] < 0.1 * e["n_evals"]
    q = dict(final=e["series"][-1], fails=e["fails"], total=e["total"], saved=saved, gap=None, collapses=None)
    if head_ep and e["n_evals"] < 0.9 * head_ep:
        q["verdict"] = "INCOMPLETE"
        return q
    best, med, gap, col = plateau(e["series"], TAIL_EMB)
    q.update(gap=gap, collapses=col)
    if e["fails"] and e["fails"] > MAX_FAIL * e["total"]:
        q["verdict"] = "FAILURES"
    elif early:
        q["verdict"] = "EARLY CKPT"
    elif gap >= GAP:
        q["verdict"] = "PEAK ONLY"
    else:
        q["verdict"] = "plateau"
    return q


def usable(bq, eq):
    # eq is None for a backbone refused at the launcher's first gate: no embedding was trained
    return bq["verdict"] == "plateau" and eq is not None and eq["verdict"] == "plateau"


def _int_suffix(s):
    try:
        return int(s.rsplit("_", 1)[-1])
    except ValueError:
        return 0


def _seed(component):
    """'seed_6000_PRE_M30' -> ('6000', 'PRE_M30')."""
    m = re.match(r"seed_(\d+)(?:_(.+))?$", component)
    return (m.group(1), m.group(2) or "") if m else (component, "")


def generator_label(bdir, bb_tag):
    p = os.path.join(bdir, "provenance.json")
    try:
        return "gen " + json.load(open(p))["generator_sha256_16"][:8]
    except (OSError, ValueError, KeyError):
        return bb_tag if bb_tag else "gen ?"


def describe_backbone(bdir):
    """What a backbone directory's path says about it: the backbone half of describe()."""
    bb = bdir.split("/")
    block = "mlp" if "relu_mlp_norm" in bb else ("lin" if "linear_norm" in bb else "?")
    loss = next((p[5:] for p in bb if p.startswith("loss_")), "?")
    loss = "no-term" if loss == "log_ratio_exp" else loss.replace("log_ratio_exp_", "")
    spike = next((p.replace("shift_0.0", "").lstrip("_") or "clean" for p in bb if p.startswith("shift_")), "?")
    if spike.endswith("_cluster"):          # cluster spike mode: "spike_0.5_cluster" would be cut to
        spike = "clus_" + spike[len("spike_"):-len("_cluster")]   # "spike_0.5" in the 9-wide column
    nl = next((p.split("nlayers_")[1] for p in bb if "nlayers_" in p), "?")
    epochs = next((_int_suffix(p) for p in bb if p.startswith("bs_") and "_epochs_" in p), 0)
    bb_seed, bb_tag = _seed(bb[-1])
    return dict(block=block, loss=loss, spike=spike, nl=nl, epochs=epochs,
                bb=bb_seed, bb_tag=bb_tag, gen=generator_label(bdir, bb_tag))


def describe(emb_dir):
    parts = emb_dir.split("/")
    i = parts.index("embedding")
    head = parts[i:]
    info = describe_backbone("/".join(parts[:i]))
    head_ep = next((_int_suffix(p) for p in head if p.startswith("head_epochs_")), 0)
    head_loss = next((p[5:] for p in head if p.startswith("loss_")), "?")
    head_shift = next((p.replace("head_shift_0.0", "").lstrip("_") for p in head if p.startswith("head_shift_")), "")
    hd_seed, hd_tag = _seed(parts[-1])
    recipe = "head %s%s%s" % (head_loss.replace("log_ratio_exp", "lre"),
                              (" " + head_shift) if head_shift else "",
                              (" " + hd_tag) if hd_tag else "")
    info.update(head_ep=head_ep, hd=hd_seed, hd_tag=hd_tag, recipe=recipe)
    return info



def config_key(info):
    return (info["block"], info["loss"], info["spike"], info["nl"], info["gen"], info["recipe"])


def census(show):
    bb_cache, quality = {}, {}
    for log in glob.glob(ROOT + "**/embedding/**/stdout.log", recursive=True):
        emb = os.path.dirname(log).replace(os.sep, "/")
        info = describe(emb)
        if info["head_ep"] < 100:
            continue                                   # 1- and 2-epoch smoke tests
        bdir = emb.split("/embedding/")[0]
        if bdir not in bb_cache:
            bb_cache[bdir] = backbone_quality(parse_log(os.path.join(bdir, "stdout.log")))
        quality[emb] = (info, bb_cache[bdir], embedding_quality(parse_log(log), emb, info["head_ep"]))
    # Backbones refused at the launcher's first gate: they have no embedding, so the
    # loop above cannot see them. Only refusals the gate recorded in usability.json
    # count; a backbone without one may still be training, and one the gate passed
    # but that has no embedding yet says nothing about whether the backbone trained.
    refused = []
    for path in glob.glob(ROOT + "**/seed_*/usability.json", recursive=True):
        bdir = os.path.dirname(path).replace(os.sep, "/")
        if "/embedding/" in bdir or bdir in bb_cache:
            continue
        try:
            u = json.load(open(path))
        except (OSError, ValueError):
            continue
        if u.get("usable") or "backbone" not in u.get("stages", {}) or "embedding" in u["stages"]:
            continue
        info = describe_backbone(bdir)
        if info["epochs"] < 100:
            continue                                   # smoke tests
        refused.append((info, u["stages"]["backbone"]))
    if show:
        f = lambda x: "-" if x is None else "%.2f" % x
        n = lambda x: "-" if x is None else "%d" % x
        print("RUN CENSUS  %d embeddings" % len(quality))
        print("%-3s %-15s %-9s %-2s %-5s %-5s | %6s %7s %5s %4s %-10s | %6s %9s %-11s %5s %4s %-10s | %s"
              % ("blk", "loss", "spike", "nl", "bb", "head", "best", "median", "gap", "col", "backbone",
                 "final", "fails", "model.pth", "gap", "col", "embedding", "usable"))
        for emb, (info, bq, eq) in sorted(quality.items(), key=lambda kv: (config_key(kv[1][0]), kv[1][0]["bb"])):
            print("%-3s %-15s %-9s %-2s %-5s %-5s | %6s %7s %5s %4s %-10s | %6s %9s %-11s %5s %4s %-10s | %s"
                  % (info["block"], info["loss"][:15], info["spike"][:9], info["nl"], info["bb"], info["hd"],
                     f(bq["best"]), f(bq["median"]), f(bq["gap"]), n(bq["collapses"]), bq["verdict"],
                     f(eq["final"]), "-" if eq["fails"] is None else "%d/%d" % (eq["fails"], eq["total"]),
                     eq["saved"], f(eq["gap"]), n(eq["collapses"]), eq["verdict"],
                     "yes" if usable(bq, eq) else "no"))
        print()
        print("REFUSED AT THE FIRST GATE  %d backbones, no embedding trained" % len(refused))
        print("%-3s %-15s %-9s %-2s %-5s | %6s %7s %5s %4s %-10s" % ("blk", "loss", "spike", "nl", "bb", "best", "median", "gap", "col", "backbone"))
        for info, bq in sorted(refused, key=lambda r: (config_key(dict(r[0], recipe="")), r[0]["bb"])):
            print("%-3s %-15s %-9s %-2s %-5s | %6s %7s %5s %4s %-10s"
                  % (info["block"], info["loss"][:15], info["spike"][:9], info["nl"], info["bb"],
                     f(bq.get("best")), f(bq.get("median")), f(bq.get("gap")), n(bq.get("collapses")), bq.get("verdict", "?")))
        print()
    return quality, refused


def configurations(quality, refused, show):
    groups = collections.defaultdict(list)
    for info, bq, eq in quality.values():
        groups[config_key(info)].append((info, bq, eq))
    # A refused backbone has no embedding recipe, so it counts as a failed seed in every
    # recipe group trained on the same backbone configuration, or in a group of its own
    # when there is none.
    for info, bq in refused:
        bkey = config_key(dict(info, recipe=""))[:5]
        targets = [k for k in groups if k[:5] == bkey] or [bkey + ("(refused at gate)",)]
        for k in targets:
            groups[k].append((info, bq, None))
    verdicts = {}
    for key, runs in groups.items():
        # Reliability and consistency are two separate properties, and a configuration
        # is established only when both hold. Reliability counts backbone seeds, not
        # runs: a second embedding trained on the same backbone is a retry, and would
        # otherwise inflate the count. A seed passes when at least one of its runs is
        # usable. Consistency is judged among the seeds that passed, but the verdict
        # never sets the failures aside.
        trained = sorted(set(i["bb"] for i, bq, eq in runs))
        ok = [(i, eq["final"]) for i, bq, eq in runs if usable(bq, eq)]
        passed = sorted(set(i["bb"] for i, _ in ok))
        scores = [s for _, s in ok]
        spread = max(scores) - min(scores) if len(scores) >= 2 else None
        failed = len(trained) - len(passed)
        if not passed:
            v = "NO USABLE RUN"
        elif len(passed) == 1:
            v = "ONE SEED" if failed == 0 else "UNRELIABLE, ONE PASS"
        elif spread > AGREE:
            v = "DISAGREES"
        else:
            v = "ESTABLISHED" if failed == 0 else "CONSISTENT, UNRELIABLE"
        verdicts[key] = (len(runs), passed, scores, spread, v, trained)
    if show:
        print("CONFIGURATIONS  reliability = backbone seeds passing / trained; "
              "consistency = passing seeds agree within %.1f in final embedding score" % AGREE)
        print("%-3s %-15s %-9s %-2s %-12s %-22s | %7s  %-22s %6s  %s"
              % ("blk", "loss", "spike", "nl", "generator", "embedding recipe", "passed", "passing seeds", "spread", "verdict"))
        for key in sorted(verdicts):
            nr, passed, scores, spread, v, trained = verdicts[key]
            print("%-3s %-15s %-9s %-2s %-12s %-22s | %7s  %-22s %6s  %s"
                  % (key[0], key[1][:15], key[2][:9], key[3], key[4][:12], key[5][:22],
                     "%d / %d" % (len(passed), len(trained)), ",".join(passed)[:22] or "-",
                     "-" if spread is None else "%.2f" % spread, v))
        print()
    return verdicts


def tag_map(quality, verdicts, match):
    by_tag = collections.defaultdict(list)
    for p in glob.glob("checkpoints/suitesparse_eval_*/**/*_summary.json", recursive=True):
        p = p.replace(os.sep, "/")
        by_tag[re.sub(r"_rhs\d+$", "", p.split("/")[1])].append(p)
    print("EVALUATION TAGS  thermal1 mean over right-hand sides, the run behind it, and its configuration")
    print("%-34s %8s %2s  %-34s | %-6s %s" % ("tag", "thermal1", "n", "run", "usable", "configuration"))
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
        head = "%-34s %8s %2d  " % (short[:34], t1s, len(t1))
        if not ck:
            print(head + "UNRECORDED (C-15)")
            continue
        if ROOT not in ck:
            print(head + "external: " + os.path.basename(ck))
            continue
        emb = os.path.dirname(ROOT + ck.split(ROOT, 1)[1])
        q = quality.get(emb)
        if q is None:
            print(head + "not in census: ..." + emb[-26:])
            continue
        info, bq, eq = q
        run = "%s %s %s nl%s %s/%s" % (info["block"], info["loss"], info["spike"], info["nl"], info["bb"], info["hd"])
        why = "yes" if usable(bq, eq) else "no"
        print(head + "%-34s | %-6s %s" % (run[:34], why, verdicts[config_key(info)][4]))


def _reason(q, tail):
    """One sentence saying why this stage got its verdict."""
    v = q["verdict"]
    if v == "no log":
        return "no held-out evaluations found in stdout.log, so the run cannot be judged"
    if v == "too short":
        return "the rule needs %d evaluations and the log has fewer" % tail
    if v == "INCOMPLETE":
        return "training stopped before 90% of its epochs"
    if v == "FAILURES":
        return "%d of %d held-out samples still fail at the end, above the %d%% limit" % (
            q["fails"], q["total"], round(100 * MAX_FAIL))
    if v == "EARLY CKPT":
        return "model.pth was last written at %s, inside the first tenth of training" % q["saved"]
    gap = q["gap"]
    if v == "PEAK ONLY":
        return ("the saved model is a peak the run passed through: its best sits %.2f above the "
                "median of its last %d evaluations, more than the %.1f allowed" % (gap, tail, GAP))
    return ("the saved model is typical of the plateau training reached: best within %.2f of the "
            "median of its last %d evaluations (%s collapses among them)" % (gap, tail, q["collapses"]))


def check(run_dir):
    """Verdict for one backbone or one embedding directory; the launchers call this between stages."""
    d = os.path.normpath(run_dir).replace(os.sep, "/").rstrip("/")
    if "/embedding/" in d:
        info = describe(d)
        bdir = d.split("/embedding/")[0]
        stages = [("backbone", backbone_quality(parse_log(os.path.join(bdir, "stdout.log"))), TAIL_BB),
                  ("embedding", embedding_quality(parse_log(os.path.join(d, "stdout.log")), d, info["head_ep"]), TAIL_EMB)]
    else:
        stages = [("backbone", backbone_quality(parse_log(os.path.join(d, "stdout.log"))), TAIL_BB)]
    ok = all(q["verdict"] == "plateau" for _, q, _ in stages)
    judged = all(q["verdict"] != "no log" for _, q, _ in stages)
    print("USABILITY CHECK  %s" % d)
    report = {}
    for name, q, tail in stages:
        why = _reason(q, tail)
        print("  %-9s %-11s %s" % (name, q["verdict"], why))
        report[name] = dict(q, reason=why)
    print("  verdict   %s" % ("USABLE" if ok else ("CANNOT JUDGE" if not judged else "NOT USABLE")))
    try:
        with open(os.path.join(d, "usability.json"), "w") as f:
            json.dump(dict(usable=ok, stages=report,
                           rule=dict(tail_backbone=TAIL_BB, tail_embedding=TAIL_EMB, gap=GAP,
                                     max_fail_fraction=MAX_FAIL)), f, indent=2)
    except OSError as err:
        print("  (could not write usability.json: %s)" % err)
    return 0 if ok else (1 if judged else 2)


def main():
    ap = argparse.ArgumentParser(description="Usability screen for every trained model and evaluation tag.")
    ap.add_argument("--check", metavar="RUN_DIR",help="judge one backbone or embedding directory; exit 0 usable, 1 not usable, 2 cannot judge")
    ap.add_argument("--models", action="store_true", help="print the run census")
    ap.add_argument("--configs", action="store_true", help="print the configuration verdicts")
    ap.add_argument("--tags", action="store_true", help="print the tag mapping")
    ap.add_argument("--match", help="only list tags matching this regular expression")
    a = ap.parse_args()
    if a.check:
        raise SystemExit(check(a.check))
    every = not (a.models or a.configs or a.tags)
    quality, refused = census(show=a.models or every)
    verdicts = configurations(quality, refused, show=a.configs or every)
    if a.tags or every:
        tag_map(quality, verdicts, a.match)


if __name__ == "__main__":
    main()
