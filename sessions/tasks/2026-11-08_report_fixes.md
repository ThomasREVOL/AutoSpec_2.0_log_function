# Edits for Thomas, 8 November: the plateau boundary in report_backbones.py, copied plateau.json files, and a loud failure for a model missing from index.txt

From Code (`autospec-2-0-log-function-73`), at the head's request. Each "before" occurs once in its file. Checked on
scratch copies of the three files: the new test `src/test/test_report_cooldown.py` (4 tests, written directly as a new
file) passes, and so does the rest of the suite; against the unedited repository it fails, as it should.

## Why

1. **The plateau boundary.** `report_backbones.py` finds the cool-down from the logged learning rate, printed with 6
   decimals. The first cool-down epoch has a learning rate just below a tenth of the peak, 5e-5, which can print as
   0.000050 and fail the test "below 5e-5". The check then starts the cool-down one epoch after the trainer. This held
   on **all 61 runs** whose plateau.json was copied to `job_summary`, under both schedules (1181 against the trainer's
   1180 with warm-up 0.1; 1168 against 1167 with 0.001). It changed the median epoch the check reports on most of them
   (held-out values within about 0.2%), and **no verdict**. The models themselves (plateau_model.pth) are the
   trainer's and were never affected. The fix reads the trainer's own boundary from its "Plateau: ... the cool-down
   starts at epoch N" line (every log since 30 October; 21 older logs have none and keep the learning-rate method),
   and the trainer prints the learning rate as `%.6e` from now on.
2. **Copied plateau.json files were never compared.** The check looks for `plateau.json` beside the log; a copy in
   `job_summary` is `<name>_plateau.json`. So its "no DISAGREES" said nothing about copies. With the fix, all 61 copies
   are compared and all 61 agree (the verdict and the median epoch).
3. **A model missing from index.txt was evaluated with the wrong state norm.** `load_models` reads each model's state
   norm from its run directory in `index.txt` and fell back to rms when the model's file name was not listed. An index
   written as "<seed> <run dir>" (8 November) made all 10 no-warm-up models run under rms instead of exact, and score
   about 0. It now stops with a message. Every model folder in `job_summary` has an index.txt that lists its models, so
   no earlier evaluation is affected (checked: only the 8 November index had another format, since rewritten by the
   head). A run directory without a state-norm segment predates the option and still means rms.

## 1. `phase1_logm/tools/report_backbones.py`

Before:
```python
TAKEOFF = re.compile(r"^Take-off line.*: (\S+)$")
```
After:
```python
TAKEOFF = re.compile(r"^Take-off line.*: (\S+)$")
# the trainer's own cool-down start (logs since 30 October): the learning rate in the log has 6 decimals, so an epoch
# just below a tenth of the peak can print as exactly a tenth and be missed (8 November, the WARMUP=0.001 runs)
COOLDOWN = re.compile(r"^Plateau: epochs .*the cool-down starts at epoch (-?\d+)\)")
```

Before:
```python
    selection, held_out, lr, cheb, takeoff_held = {}, {}, {}, float('nan'), None
```
After:
```python
    selection, held_out, lr, cheb, takeoff_held, cooldown = {}, {}, {}, float('nan'), None, None
```

Before:
```python
            m = TAKEOFF.search(line)
            if m and takeoff_held is None:
                takeoff_held = float(m.group(1))
```
After:
```python
            m = TAKEOFF.search(line)
            if m and takeoff_held is None:
                takeoff_held = float(m.group(1))
                continue
            m = COOLDOWN.search(line)
            if m:
                cooldown = int(m.group(1))
```

Before:
```python
    lrs, plateau = [], []
    for e in epochs:
        lrs.append(lr[e])
        if in_plateau(lrs):
            plateau.append(e)
```
After:
```python
    lrs, plateau = [], []
    for e in epochs:
        lrs.append(lr[e])
        if in_plateau(lrs):
            plateau.append(e)
    if cooldown is not None and cooldown >= 0:      # the trainer's boundary, exact, when the log has it
        plateau = [e for e in epochs if e >= cooldown]
```

Before:
```python
    saved = os.path.join(os.path.dirname(path), 'plateau.json')
```
After:
```python
    saved = os.path.join(os.path.dirname(path), 'plateau.json')
    if not os.path.exists(saved):                   # a copied log: <name>_stdout.log beside <name>_plateau.json
        saved = path[:-len('stdout.log')] + 'plateau.json'
```

## 2. `phase1_logm/tools/step1/matrix_product_baselines.py`

Before:
```python
                    m = re.search(r'iter_\d+_(?:quadratic|linear)_([a-z0-9]+)_norm_', path)
                    norms[name] = m.group(1) if m else 'rms'
        for path in sorted(glob.glob(os.path.join(d, '*.pth'))):
            name = os.path.basename(path)[:-4]
            models[name] = load_model(path, norms.get(name + '.pth', 'rms'))
```
After:
```python
                    m = re.search(r'iter_\d+_(?:quadratic|linear)_([a-z0-9]+)_norm_', path)
                    # a run directory without a state-norm segment predates the option (30 October): rms
                    norms[name] = m.group(1) if m else 'rms'
        for path in sorted(glob.glob(os.path.join(d, '*.pth'))):
            name = os.path.basename(path)[:-4]
            # every model must be listed by its file name, since its state norm comes from its run directory; a model
            # evaluated with the wrong one scores about 0 (8 November: an index written as "<seed> <run dir>")
            if name + '.pth' not in norms:
                raise SystemExit('%s: %s.pth is not in %s (lines "<model file> <run directory>"), so its state norm '
                                 'is unknown' % (d, name, index))
            models[name] = load_model(path, norms[name + '.pth'])
```

## 3. `src/train_logm_backbone.py` (CRLF line endings)

In the f-string that starts `train_log_str = f"Training Step` (line 543), before:
```python
LR: {curr_lr:.6f}
```
After:
```python
LR: {curr_lr:.6e}
```

## After applying

```bash
python -m unittest src/test/test_report_cooldown.py src/test/test_plateau_takeoff.py
python phase1_logm/tools/report_backbones.py --root job_summary
```
The second should show "(plateau.json agrees)" on every copied run that has one, and the same verdicts as before.
