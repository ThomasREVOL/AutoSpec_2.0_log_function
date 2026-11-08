# Edits for Thomas, 7 November: the take-off condition (part 1) and a WARMUP variable (part 2, optional)

From Code (`autospec-2-0-log-function-73`), at the head's request after Thomas approved the take-off condition.
Each edit replaces the "before" text, which occurs once in its file, with the "after" text. Part 1 and part 2 are
independent; part 2 changes nothing unless WARMUP is set.

Checked on scratch copies of the edited files:
- the new tests, `src/test/test_plateau_takeoff.py` (11 tests, written directly as a new file), pass; against the
  unedited repository they fail (10 errors), as they should. The rest of the suite is unchanged (36 tests);
- `report_backbones.py` rejudged every run in `job_summary` (81 quadratic, 23 linear): see "Rejudging" below;
- a 12-epoch smoke run of the edited trainer on CPU (5,000 spectra, log input, loss log_ratio_exp_neu_0.3, seed 8100),
  both arms. Both log "Take-off line (Chebyshev of degree 10 on the held-out half): 11.961229" beside the selection
  half's 11.948202. Quadratic: held-out 9.25, `took off: False`, not usable, and `report_backbones.py --check` agrees
  ("take-off line 11.961: NOT passed"). Linear: `takeoff_line` and `took_off` null in plateau.json, usable as before.

## Part 1: the take-off condition (quadratic arm only)

### The line, and why

The trainer's own Chebyshev of degree 10, **on the held-out half of its test set**, computed once at the first
evaluation. The held-out half is what the median model's score is measured on, so the two are on the same matrices.
The trainer already computes Chebyshev on the whole test set and logs only the selection half's mean ("Chebyshev Log
Improvement", 11.97); the edit adds the held-out half's mean and logs it on a new line ("Take-off line ...").

Older logs have only the selection-half value. For them, `report_backbones.py` uses it as the line. The two halves are
640 matrices each from the same generator, so the values should be close; on the 81 quadratic logs the selection-half
line is 11.94 to 11.99 (11.24 to 11.26 for the κ < 1e3 arm, whose test set is filtered). A constant 12 is not used.

### 1a. `src/utils/plateau.py`

Before:
```python
not by a number of epochs, so they follow the schedule when the number of epochs changes.
"""
```
After:
```python
not by a number of epochs, so they follow the schedule when the number of epochs changes.

The take-off condition, added on 7 November 2026 for the quadratic arm (Thomas; the stuck seed 8100 of
phase1_logm/results/step1_stuck_seed.md, which never left the low stage yet had no collapse): the median
model's held-out log ratio must also be above a take-off line, Chebyshev of the same degree on the same
held-out matrices. A run with no line (takeoff=None, the default) is judged by the collapse rule alone,
as before.
"""
```

Before:
```python
def judge(epochs, selection, held_out):
    """The verdict on a run, from the epochs of its cool-down and their evaluations on the selection
    and held-out halves of the test set. Only the second half of the cool-down (the plateau) is judged
    and the median model is drawn from it; 'index' is that model's position in the cool-down lists."""
    start = len(epochs) // 2
    plateau, sel, held = epochs[start:], selection[start:], held_out[start:]
    if not plateau:
        return dict(usable=False, cooldown_first_epoch=-1, first_epoch=-1, last_epoch=-1, evaluations=0, collapses=0,
                    index=-1, median_epoch=-1, median_selection=float('nan'), median_held_out=float('nan'))
    median = statistics.median_low(sel)
    i = sel.index(median)
    collapses = sum(v < 0 for v in held)
    return dict(usable=collapses == 0, cooldown_first_epoch=epochs[0], first_epoch=plateau[0], last_epoch=plateau[-1],
                evaluations=len(plateau), collapses=collapses, index=start + i, median_epoch=plateau[i],
                median_selection=median, median_held_out=held[i])
```
After:
```python
def judge(epochs, selection, held_out, takeoff=None):
    """The verdict on a run, from the epochs of its cool-down and their evaluations on the selection
    and held-out halves of the test set. Only the second half of the cool-down (the plateau) is judged
    and the median model is drawn from it; 'index' is that model's position in the cool-down lists.
    takeoff: the take-off line, or None for the collapse rule alone. 'took_off' is whether the median
    model's held-out log ratio is above the line (None when there is no line); a run is usable when it
    has no collapse and did not fail to take off."""
    start = len(epochs) // 2
    plateau, sel, held = epochs[start:], selection[start:], held_out[start:]
    if not plateau:
        return dict(usable=False, cooldown_first_epoch=-1, first_epoch=-1, last_epoch=-1, evaluations=0, collapses=0,
                    index=-1, median_epoch=-1, median_selection=float('nan'), median_held_out=float('nan'),
                    takeoff_line=takeoff, took_off=None)
    median = statistics.median_low(sel)
    i = sel.index(median)
    collapses = sum(v < 0 for v in held)
    took_off = None if takeoff is None else held[i] > takeoff
    return dict(usable=collapses == 0 and took_off is not False, cooldown_first_epoch=epochs[0], first_epoch=plateau[0],
                last_epoch=plateau[-1], evaluations=len(plateau), collapses=collapses, index=start + i,
                median_epoch=plateau[i], median_selection=median, median_held_out=held[i], takeoff_line=takeoff,
                took_off=took_off)
```

With the default `takeoff=None` the verdict and every old field are unchanged; the dict gains `takeoff_line` and
`took_off` (both None). The other caller, `phase1_logm/tools/step1/plot_step1.py` line 92, needs no change.

### 1b. `src/train_logm_backbone.py` (CRLF line endings; the Edit tool keeps them)

Before:
```python
            if cheb_flag == True:
                cheb_residual_errors = cheb_residual_errors[:n_eval]
                log_cheb_objective = torch.mean(torch.log(cheb_residual_errors) / log_neumann_error)
                cheb_flag = False
            
                print(f"Base-line: Neumann Residual Error Mean: {torch.mean(neumann_residual_error):.6f} | Chebyshev Residual Error Mean: {torch.mean(cheb_residual_errors):.6f} | Chebyshev Log Improvement: {log_cheb_objective.item():.6f}")
```
After:
```python
            if cheb_flag == True:
                # the take-off line of the usability rule (src/utils/plateau.py): Chebyshev on the held-out half,
                # the same matrices as the held-out log ratio it is compared with
                log_neumann_error_takeoff = T * torch.log(1 - torch.abs(test_s_normalized_tmp_report[:, -1]) / torch.abs(test_s_normalized_tmp_report[:, 0]))
                takeoff_line = torch.mean(torch.log(cheb_residual_errors[n_eval:]) / log_neumann_error_takeoff).item()
                cheb_residual_errors = cheb_residual_errors[:n_eval]
                log_cheb_objective = torch.mean(torch.log(cheb_residual_errors) / log_neumann_error)
                cheb_flag = False
            
                print(f"Base-line: Neumann Residual Error Mean: {torch.mean(neumann_residual_error):.6f} | Chebyshev Residual Error Mean: {torch.mean(cheb_residual_errors):.6f} | Chebyshev Log Improvement: {log_cheb_objective.item():.6f}")
                print(f"Take-off line (Chebyshev of degree {T} on the held-out half): {takeoff_line:.6f}")
```
(The blank line between `cheb_flag = False` and `print` holds 12 spaces, as in the file.)

Before:
```python
    verdict = judge_plateau([p[0] for p in plateau], [p[1] for p in plateau], [p[2] for p in plateau])
```
After:
```python
    # and, for the quadratic arm, the take-off condition (7 November): the median model above Chebyshev on the held-out half
    verdict = judge_plateau([p[0] for p in plateau], [p[1] for p in plateau], [p[2] for p in plateau],
                            takeoff=takeoff_line if args.transition == 'quadratic' else None)
```

Before:
```python
          f"median model: epoch {verdict['median_epoch']}, held-out {verdict['median_held_out']:.6f} | usable: {verdict['usable']}")
```
After:
```python
          f"median model: epoch {verdict['median_epoch']}, held-out {verdict['median_held_out']:.6f} | "
          f"take-off line {verdict['takeoff_line']}, took off: {verdict['took_off']} | usable: {verdict['usable']}")
```

`plateau.json` then holds `takeoff_line` and `took_off` as well. Chebyshev's residual is invariant to the spectrum's
scale, so dividing by the norm estimate (done for the model, not for Chebyshev) does not matter.

### 1c. `phase1_logm/tools/report_backbones.py`

Before:
```python
out of seeds trained) and quality (the median models' held-out log ratio) are reported separately.
```
After:
```python
out of seeds trained) and quality (the median models' held-out log ratio) are reported separately.

The take-off condition (7 November 2026, quadratic arm only): the median model's held-out log ratio must
also be above Chebyshev of degree 10 on the run's test set. The line is the trainer's 'Take-off line'
(Chebyshev on the held-out half) when the log has it; a log from before has only the Chebyshev value on
the selection half (the 'Base-line' line), which is used instead. Reliability gives the reasons apart:
collapses, and no take-off.
```

Before:
```python
CHEB = re.compile(r"^Base-line:.*Chebyshev Log Improvement: (\S+)")
```
After:
```python
CHEB = re.compile(r"^Base-line:.*Chebyshev Log Improvement: (\S+)")
TAKEOFF = re.compile(r"^Take-off line.*: (\S+)$")


def arm(path):
    """'quadratic' or 'linear', from the run's path or a copied log's name; None if neither."""
    m = re.search(r'(quadratic|linear)_', path.replace(os.sep, '/'))
    return m.group(1) if m else None
```

Before:
```python
    selection, held_out, lr, cheb = {}, {}, {}, float('nan')
```
After:
```python
    selection, held_out, lr, cheb, takeoff_held = {}, {}, {}, float('nan'), None
```

Before:
```python
            m = CHEB.search(line)
            if m and cheb != cheb:
                cheb = float(m.group(1))
```
After:
```python
            m = CHEB.search(line)
            if m and cheb != cheb:
                cheb = float(m.group(1))
                continue
            m = TAKEOFF.search(line)
            if m and takeoff_held is None:
                takeoff_held = float(m.group(1))
```

Before:
```python
    verdict = judge(plateau, [selection[e] for e in plateau], [held_out[e] for e in plateau])
```
After:
```python
    # the take-off line, quadratic arm only: Chebyshev on the held-out half, or on the selection half in older logs
    takeoff = (takeoff_held if takeoff_held is not None else cheb) if arm(path) == 'quadratic' else None
    verdict = judge(plateau, [selection[e] for e in plateau], [held_out[e] for e in plateau],
                    takeoff=takeoff if takeoff == takeoff else None)
```

Before:
```python
        verdict['agrees'] = trainer['usable'] == verdict['usable'] and trainer['median_epoch'] == verdict['median_epoch']
```
After:
```python
        # a plateau.json from before the take-off condition holds the collapse rule's verdict alone
        rule = verdict['usable'] if 'took_off' in trainer else verdict['collapses'] == 0
        verdict['agrees'] = trainer['usable'] == rule and trainer['median_epoch'] == verdict['median_epoch']
```

Before:
```python
def check(run_dir):
```
After:
```python
def verdict_text(v):
    """'usable', or 'NOT usable' with its reasons."""
    if v['usable']:
        return 'usable'
    why = (['%d collapses' % v['collapses']] if v['collapses'] else []) + (['no take-off'] if v['took_off'] is False else [])
    return 'NOT usable (%s)' % ', '.join(why) if why else 'NOT usable'


def reasons(done):
    """The reasons the configuration's finished runs are not usable, counted apart (a run may have both)."""
    collapsed = sum(1 for v in done if v['collapses'])
    grounded = sum(1 for v in done if v['took_off'] is False)
    why = (['%d with collapses' % collapsed] if collapsed else []) + (['%d did not take off' % grounded] if grounded else [])
    return '   (%s)' % '; '.join(why) if why else ''


def check(run_dir):
```

Before:
```python
    print("  verdict   %s" % ('USABLE' if v['usable'] else 'NOT USABLE'))
```
After:
```python
    if v['took_off'] is not None:
        print("  take-off line %.3f (Chebyshev of degree 10): %s" % (v['takeoff_line'], 'passed' if v['took_off'] else 'NOT passed'))
    print("  verdict   %s" % ('USABLE' if v['usable'] else 'NOT USABLE'))
```

Before:
```python
            v['median_held_out'], v['final'], v['median_held_out'] / v['cheb'], 'usable' if v['usable'] else 'NOT usable', agree))
```
After:
```python
            v['median_held_out'], v['final'], v['median_held_out'] / v['cheb'], verdict_text(v), agree))
```

Before:
```python
        usable = sorted(v['median_held_out'] for v in done if v['usable'])
        waiting = '   (%d unfinished, not counted)' % (len(vs) - len(done)) if len(done) < len(vs) else ''
        print("%-40s %5d of %-4d   %s%s" % (config, len(usable), len(done), ', '.join('%.2f' % x for x in usable) or '-', waiting))
```
After:
```python
        usable = sorted(v['median_held_out'] for v in done if v['usable'])
        waiting = '   (%d unfinished, not counted)' % (len(vs) - len(done)) if len(done) < len(vs) else ''
        print("%-40s %5d of %-4d   %s%s%s" % (config, len(usable), len(done), ', '.join('%.2f' % x for x in usable) or '-',
                                            reasons(done), waiting))
```

### Rejudging (`report_backbones.py --root job_summary`, old against new)

- 81 quadratic runs, all with a line (11.24 to 11.99). **Only combined seed 8100 changes**, both copies
  (`2026-11-06/q1300_inlog_neu03` and `2026-11-07/q1300_inlog_neu03`): usable becomes "NOT usable (no take-off)", held-out
  7.23 against its line. Its configurations read "3 of 4 (1 did not take off)" and "6 of 7 (1 did not take off)".
- Seed 6000 at 1300 epochs (D116, held-out 9.67) was already not usable; it now reads "NOT usable (7 collapses, no
  take-off)", and its configuration "1 of 2 (1 with collapses; 1 did not take off)".
- Every other quadratic run's held-out median is above 100, so far above the line.
- The 23 linear runs keep the old rule; only their text gains the reason ("NOT usable (6 collapses)").
- No "DISAGREES with plateau.json": the old `plateau.json` files are compared with the collapse rule they recorded.

## Part 2 (optional, Thomas's decision): a WARMUP variable

For a test without the warm-up. The log-input runs use `phase1_logm/slurm/backbone_loss.sbatch` (it is the job script
with INPUT_TRANSFORM), so the variable goes there and in the launcher; `backbone.sbatch` is left as it is.

### What `--warmup` does in the trainer

| WARMUP | scheduler | epoch 0 | epoch 1 | cool-down from | plateau | lr in the plateau |
|---|---|---|---|---|---|---|
| 0.1 (now) | warm-up, then cosine; eta_min 1e-5 as a fraction of the peak | 0 | 3.8e-6 | 1061 | 1180 to 1299 | 1.3e-5 to 5.9e-9 |
| 0.001 | the same, 1 warm-up epoch | 0 | 5e-4 | 1034 | 1167 to 1299 | 1.3e-5 to 5.7e-9 |
| 0.0 | CosineAnnealingLR, eta_min 1e-5 absolute | 5e-4 | 5e-4 | 1061 | 1180 to 1299 | 2.0e-5 to 1.0e-5 |

- **0.0 changes two things**: no warm-up, and a learning rate that ends at 1e-5 (2% of the peak) instead of about 0, so
  the plateau keeps training at 2 to 4% of the peak. The plateau definition still works (the learning rate falls below a
  tenth of the peak at epoch 1061, as now), but the plateau models move more, so collapses there are more likely for a
  reason that has nothing to do with the warm-up.
- **0.001 changes one thing**: `int(1300 * 0.001) = 1` warm-up epoch, so epoch 0 has learning rate 0 (as now) and
  epoch 1 the peak; the cosine and its fractional floor are as now. **Code recommends WARMUP=0.001** for "without the
  warm-up".
- Paths: the checkpoint folder has `_warmup_<value>_wd_` in its name, so the runs are separate from the 0.1 runs. The
  spectra cache (DATA_DIR) has no warm-up in its name, and the job script deletes its DATA_DIR at the start, so two jobs
  with the same seed and different warm-ups running at once would share and delete one cache. The edit adds `_w<value>`
  to the name when WARMUP is not 0.1. The spectra are the same either way (the seed decides them).
- WARMUP must be written as Python prints the float (0.001, 0.0; not 1e-3 or 0), since the job script finds the run's
  folder by that text.

### 2a. `src/scripts/train_logm_backbone.sh`

Before:
```bash
input_transform="${INPUT_TRANSFORM:-none}"   # log: the network reads the logs of the eigenvalues
```
After:
```bash
input_transform="${INPUT_TRANSFORM:-none}"   # log: the network reads the logs of the eigenvalues
warmup="${WARMUP:-0.1}"                      # the warm-up's share of the epochs (0.1: 130 of 1300)
```

Before:
```bash
    --warmup 0.1 \
```
After:
```bash
    --warmup ${warmup} \
```

### 2b. `phase1_logm/slurm/backbone_loss.sbatch`

Before:
```bash
[ "$COEFF_BASE" != none ] && ARM=${ARM}_${COEFF_BASE}; [ "$INPUT_TRANSFORM" != none ] && ARM=${ARM}_in${INPUT_TRANSFORM}
echo "########## ${TR} arm, seed ${BS}, ${BACKBONE_EPOCHS} epochs, loss ${BACKBONE_LOSS}, max kappa ${MAX_KAPPA:-none}, hid_dim ${HID_DIM}, coeff base ${COEFF_BASE}, input ${INPUT_TRANSFORM} ##########"
```
After:
```bash
[ "$COEFF_BASE" != none ] && ARM=${ARM}_${COEFF_BASE}; [ "$INPUT_TRANSFORM" != none ] && ARM=${ARM}_in${INPUT_TRANSFORM}
# the warm-up's share of the epochs, 0.1 by default; written as Python prints it (0.001, 0.0), since the run's folder
# name carries it (_warmup_<value>_wd_)
export WARMUP=${WARMUP:-0.1}
[ "$WARMUP" != 0.1 ] && ARM=${ARM}_w${WARMUP}
echo "########## ${TR} arm, seed ${BS}, ${BACKBONE_EPOCHS} epochs, loss ${BACKBONE_LOSS}, max kappa ${MAX_KAPPA:-none}, hid_dim ${HID_DIM}, coeff base ${COEFF_BASE}, input ${INPUT_TRANSFORM}, warmup ${WARMUP} ##########"
```

Before:
```bash
RUN=$(dirname "$(find checkpoints/randnla/logm_backbone -path "*/${SHIFT}/*" -path "*iter_10_${TR}_${STATE_NORM}_*" -path "*_epochs_${BACKBONE_EPOCHS}/*" -path "*/loss_${BACKBONE_LOSS}/*" -path "*/hid_dim_${HID_DIM}/*" -path "*/seed_${BS}/*" -name stdout.log | head -1)")
```
After:
```bash
RUN=$(dirname "$(find checkpoints/randnla/logm_backbone -path "*/${SHIFT}/*" -path "*iter_10_${TR}_${STATE_NORM}_*" -path "*_epochs_${BACKBONE_EPOCHS}/*" -path "*/loss_${BACKBONE_LOSS}/*" -path "*_warmup_${WARMUP}_wd_*" -path "*/hid_dim_${HID_DIM}/*" -path "*/seed_${BS}/*" -name stdout.log | head -1)")
```

A launch, for example (paired with `q1300_inlog`):
```bash
sbatch --time=12:00:00 --export=ALL,TRANSITION=quadratic,BACKBONE_SEED=8000,BACKBONE_LOSS=log_ratio_exp,STATE_NORM=exact,INPUT_TRANSFORM=log,WARMUP=0.001 phase1_logm/slurm/backbone_loss.sbatch
```
