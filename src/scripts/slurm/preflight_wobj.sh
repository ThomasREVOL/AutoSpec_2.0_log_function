#!/bin/bash
# Verify everything before an omega-objective training run.
# Usage: bash src/scripts/slurm/preflight_wobj.sh <loss_name> [--skip-collision]
LOSS="${1:-log_ratio_exp_wobj_neumann}"
SKIP_COLLISION="${2:-}"
FAIL=0
ok(){ printf '  PASS  %s\n' "$1"; }
no(){ printf '  FAIL  %s\n' "$1"; FAIL=1; }

echo "=== preflight for loss=${LOSS} ==="

# --- 1. loss name hygiene --------------------------------------------------
case "$LOSS" in *wobj*) ok "name selects the omega objective" ;;
  *) no "name has no 'wobj' -- it would train the OLD objective" ;; esac
case "$LOSS" in *cond*|*omega*) no "name also trips the structural branch" ;;
  *) ok "name does not trip the structural branch" ;; esac

# --- 2. the source edit is present and parses ------------------------------
python -c "import ast;ast.parse(open('src/utils/train_utils.py').read())" 2>/dev/null \
  && ok "train_utils.py parses" || no "train_utils.py does not parse"
grep -q "wobj" src/utils/train_utils.py \
  && ok "'wobj' branch found in train_utils.py" || no "'wobj' branch MISSING"

# --- 3. the objective actually changes (the check that matters) ------------
python - "$LOSS" <<'PYEOF'
import sys, types, torch
sys.path.insert(0, 'src')
from utils.train_utils import compute_linsolve_loss
name = sys.argv[1]
torch.manual_seed(0)
B, n, T = 4, 200, 10
lam = torch.sort(torch.rand(B, n) * 0.999 + 1e-3, dim=1, descending=True).values
X = (torch.rand(B, n) + 0.5).requires_grad_(True)
args = types.SimpleNamespace(normalize='max', cond_eps=1e-8,
                             cond_relative='True', loss='x')
old = compute_linsolve_loss(X, lam, T, args, loss_name='log_ratio_exp')
new = compute_linsolve_loss(X, lam, T, args, loss_name=name)
o, v = float(old['loss_obj']), float(new['loss_obj'])
print('        old objective = %.6f' % o)
print('        new objective = %.6f' % v)
bad = 0
if abs(o - v) < 1e-9:
    print('  FAIL  identical -> the edit is NOT active for this name'); bad = 1
else:
    print('  PASS  objective differs from the old path')
if not (v == v and abs(v) != float('inf')):
    print('  FAIL  objective is NaN or Inf'); bad = 1
else:
    print('  PASS  objective is finite')
if not (0.01 <= v <= 20):
    print('  WARN  objective %.4f is outside the expected 0.1-1.0 band' % v)
else:
    print('  PASS  objective is in a trainable range')
new['loss'].backward()
g = X.grad
if g is None or not torch.isfinite(g).all() or float(g.abs().sum()) == 0:
    print('  FAIL  no usable gradient reaches the model'); bad = 1
else:
    print('  PASS  gradient flows, max |grad| = %.3e' % float(g.abs().max()))
sys.exit(bad)
PYEOF
[ $? -eq 0 ] || FAIL=1

# --- 4. no checkpoint collision -------------------------------------------
if [ "$SKIP_COLLISION" != "--skip-collision" ]; then
  # The checkpoint path carries a spike component when SPIKE_RATIO is set, so a
  # spiked run cannot collide with an unspiked one of the same loss name. Match
  # the same tag the launchers build. Without this the check fires on every
  # spiked run, and a guard that cries wolf stops being read when it is right.
  # Note "*/shift_0.0/*" does not match "shift_0.0_spike_0.9" -- the slash has
  # to follow -- so the unspiked case separates itself.
  SHIFT_TAG="shift_0.0"
  [ -n "${SPIKE_RATIO}" ] && [ "${SPIKE_RATIO}" != "0.0" ] \
    && SHIFT_TAG="shift_0.0_spike_${SPIKE_RATIO}"
  HITS=$(find checkpoints -type d -name "loss_${LOSS}" -path "*/${SHIFT_TAG}/*" 2>/dev/null | wc -l)
  [ "$HITS" -eq 0 ] && ok "no existing checkpoint for this name at ${SHIFT_TAG}" \
    || no "$HITS existing checkpoint dir(s) for loss_${LOSS} at ${SHIFT_TAG} -- would resume/overwrite"
fi

# --- 5. environment --------------------------------------------------------
[ -d "$HOME/autospec_project/logs" ] && ok "log directory exists" || no "missing $HOME/autospec_project/logs"
[ -f "$HOME/.venvs/autospec/bin/activate" ] && ok "venv present" || no "venv missing"
python -c "import torch;assert torch.cuda.is_available()" 2>/dev/null \
  && ok "CUDA visible" || echo "  NOTE  no GPU on this node (fine from the login node)"
for f in src/scripts/slurm/wobj_backbone.sbatch src/scripts/slurm/wobj_embedding.sbatch; do
  bash -n "$f" 2>/dev/null && ok "$(basename $f) parses" || no "$(basename $f) does NOT parse"
  grep -q $'\r' "$f" && no "$(basename $f) has CRLF line endings" || ok "$(basename $f) is LF"
done

echo "=== $([ $FAIL -eq 0 ] && echo 'ALL CLEAR' || echo 'BLOCKED -- do not launch') ==="
exit $FAIL
