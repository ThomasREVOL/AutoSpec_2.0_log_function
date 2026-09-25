#!/bin/bash
#SBATCH --job-name=autospec-embed-only
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/embedonly_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/embedonly_%j.err

# Retrain ONLY the embedding on an existing frozen backbone.
#
# Why this exists: the embedding stage collapses on roughly one run in ten,
# independently of the block type and of the loss name. When it does, the
# backbone underneath is usually healthy, so repeating the full retrain throws
# away two and a half good hours. This repeats only the short half.
#
# The BACKBONE_* variables configure nothing here. Together they rebuild the
# backbone's checkpoint path, so each must match the backbone run exactly or a
# different model is frozen. train_linsolve_embedding.sh defaults to T=15,
# lr=0.0002, epochs=1500, loss=cond_16 -- none of which are our settings -- so
# every one is set below rather than relied upon.

set -u
source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export PYTHONUNBUFFERED=1

LOSS="${LOSS:-log_ratio_exp_cond_8}"
export MLP_BLOCK="${MLP_BLOCK:-relu_mlp_norm}"
export BACKBONE_LAYERS="${BB_LAYERS:-10}"
export BACKBONE_LR="0.0005"
export BACKBONE_EPOCHS="1300"
export BACKBONE_SEED="${BB_SEED:?set BB_SEED}"
export BACKBONE_LOSS="${LOSS}"
export BACKBONE_CKPT="best"
export HEAD_SEED="${HD_SEED:?set HD_SEED}"
export HEAD_LR="0.001"
export HEAD_EPOCHS="500"
export HEAD_INPUT_DIM="20"
export HEAD_LOSS="${LOSS}"

# Fail in one second with a clear message rather than nine with a stack trace.
BB_DIR=$(find checkpoints/randnla -type d -path "*/${MLP_BLOCK}/*" \
              -path "*loss_${LOSS}/*" -path "*epochs_${BACKBONE_EPOCHS}/*" \
              -path "*nlayers_${BACKBONE_LAYERS}/*" \
              -name "seed_${BACKBONE_SEED}")
if [ "$(echo "$BB_DIR" | grep -c .)" -ne 1 ]; then
  echo "ABORT: expected exactly 1 backbone for ${MLP_BLOCK} / loss_${LOSS} / seed_${BACKBONE_SEED}, got:"
  echo "$BB_DIR"
  exit 1
fi
echo "backbone : ${BB_DIR}"
[ -f "${BB_DIR}/curr_best_model.pth" ] \
  || { echo "ABORT: no curr_best_model.pth in the backbone directory"; exit 1; }

echo "===== embedding | loss=${LOSS} | block=${MLP_BLOCK} | seeds ${BACKBONE_SEED}/${HEAD_SEED} ====="
bash ./src/scripts/train_linsolve_embedding.sh || exit 1

# Did it work? loss_reg = mean exp(15(e-1)) drops below 1 only once the
# embedding reaches a preconditioner better than none, so a run whose minimum
# over its whole history stays above 1 never worked at any epoch and is not
# worth evaluating. This is the check that would have caught seed 6100 before
# an evaluation job was submitted for it.
HD_DIR=$(find "${BB_DIR}/embedding" -type d -path "*head_epochs_${HEAD_EPOCHS}/*" \
              -name "seed_${HEAD_SEED}" | head -1)
echo "embedding: ${HD_DIR}"
python -c "
import numpy as np, re, sys
d = np.load('${HD_DIR}/all_loss_dict.npy', allow_pickle=True).item()
o = np.asarray(d['loss_obj']).ravel(); r = np.asarray(d['loss_reg']).ravel()
print('loss_obj  last=%.4g  median last 100=%.4g' % (o[-1], np.median(o[-100:])))
print('loss_reg  min =%.4g  last=%.4g' % (r.min(), r[-1]))
# Crossing e = 1 once is not the same as arriving. A healthy run reaches zero
# held-out failures and stays there; a late escaper can finish far short of the
# reference while still passing a min(loss_reg) < 1 test.
fails, imp = None, None
for line in open('${HD_DIR}/stdout.log', errors='ignore'):
    m = re.search(r'Held-out Evaluation.*Log Improvement: *([-0-9.]+).*Failure samples: *([0-9]+)/([0-9]+)', line)
    if m: imp, fails = float(m.group(1)), int(m.group(2))
print('held-out  failures=%s  log improvement=%s' % (fails, imp))
ok = (r.min() < 1.0) and (fails == 0) and (imp is not None and imp > 8.0)
print('VERDICT: ' + ('usable' if ok else 'NOT USABLE -- do not evaluate'))
sys.exit(0 if ok else 1)
" || { echo '===== embedding rejected ====='; exit 1; }

echo "===== done ====="

