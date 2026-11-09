"""The usability rule for Phase 1 backbones, decided on 30 October 2026 for the runs after step 1.

The cool-down of the learning-rate schedule is every epoch whose learning rate has fallen below a
tenth of the highest learning rate so far. The plateau is the second half of the cool-down. A run is
usable when no held-out evaluation in its plateau is a collapse (a log ratio below 0). The model kept
is the plateau's median model: the epoch whose evaluation on the selection half of the test set is
the median of the plateau's (the lower median when their number is even). The held-out half only
judges and reports.

It replaces the Phase 0 rule (the best evaluation within 0.5 of the median of the last 300), which
judged the best checkpoint rather than the run, and whose 0.5 was calibrated on linear models. Only
the second half of the cool-down is judged, so that a run which settles early in the cool-down is
kept while a run still collapsing late in it is not. Both halves are defined by the learning rate,
not by a number of epochs, so they follow the schedule when the number of epochs changes.

The take-off condition, added on 7 November 2026 for the quadratic arm (Thomas; the stuck seed 8100 of
phase1_logm/results/step1_stuck_seed.md, which never left the low stage yet had no collapse): the median
model's held-out log ratio must also be above a take-off line, Chebyshev of the same degree on the same
held-out matrices. A run with no line (takeoff=None, the default) is judged by the collapse rule alone,
as before.

Step 2 (9 November 2026, Thomas; phase1_logm/DESIGN_STEP2.md, section 5): a collapse is an evaluation with
more than 1% of the held-out matrices worse than the series s_11. The step 2 trainer passes one flag per
cool-down evaluation (collapsed), which replaces the test "log ratio below 0"; without flags (the
default) the rule is step 1's.
"""

import statistics

COOLDOWN_FRACTION = 0.1


def in_plateau(lrs, fraction=COOLDOWN_FRACTION):
    """Whether the epoch whose learning rate is lrs[-1] lies in the cool-down, given the learning
    rates of every epoch so far."""
    return lrs[-1] < fraction * max(lrs)


def judge(epochs, selection, held_out, takeoff=None, collapsed=None):
    """The verdict on a run, from the epochs of its cool-down and their evaluations on the selection
    and held-out halves of the test set. Only the second half of the cool-down (the plateau) is judged
    and the median model is drawn from it; 'index' is that model's position in the cool-down lists.
    takeoff: the take-off line, or None for the collapse rule alone. 'took_off' is whether the median
    model's held-out log ratio is above the line (None when there is no line); a run is usable when it
    has no collapse and did not fail to take off. collapsed: one flag per cool-down evaluation (step 2), or
    None for step 1's test, a held-out value below 0."""
    start = len(epochs) // 2
    plateau, sel, held = epochs[start:], selection[start:], held_out[start:]
    if not plateau:
        return dict(usable=False, cooldown_first_epoch=-1, first_epoch=-1, last_epoch=-1, evaluations=0, collapses=0,
                    index=-1, median_epoch=-1, median_selection=float('nan'), median_held_out=float('nan'),
                    takeoff_line=takeoff, took_off=None)
    median = statistics.median_low(sel)
    i = sel.index(median)
    collapses = sum(v < 0 for v in held) if collapsed is None else sum(bool(c) for c in collapsed[start:])
    took_off = None if takeoff is None else held[i] > takeoff
    return dict(usable=collapses == 0 and took_off is not False, cooldown_first_epoch=epochs[0], first_epoch=plateau[0],
                last_epoch=plateau[-1], evaluations=len(plateau), collapses=collapses, index=start + i,
                median_epoch=plateau[i], median_selection=median, median_held_out=held[i], takeoff_line=takeoff,
                took_off=took_off)
