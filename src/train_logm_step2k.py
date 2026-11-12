"""Step 2 on the realistic mix with the generator's condition numbers, and/or a wider network (arms K, W, WK, W0 of
phase1_logm/results/step2_mix_and_width.md, 12 November): train_logm_step2r.py run unchanged, with one more option.

  --kappa_match   the realistic half of the training spectra keeps its shapes but takes the generator's kappa
                  distribution at each size (src/utils/realistic_spectra_matched.py), instead of a target log-uniform in
                  [1e1, 1e6]. Only the realistic generator (seed + 2) is used for it, so with the same width a run is
                  paired with its arm B run (same starting network, same generator subset, same batch order).
  The width is train_logm_step2r.py's own --hid_dim (16 in step 2; it is part of the run's folder name).

train_logm_step2r.py is imported, not edited: with --kappa_match, its generate_realistic becomes
generate_realistic_matched and its run name's segment real_<share>_in_<mode> gains _kmatch. The Arguments line of the
log carries "kappa_match".

    python train_logm_step2k.py <the options of train_logm_step2r.py> [--kappa_match]
"""
import sys

import train_logm_step2r as R
from utils.realistic_spectra_matched import generate_realistic_matched

KMATCH = '--kappa_match' in sys.argv
if KMATCH:
    sys.argv.remove('--kappa_match')
_parse_args, _run_name = R.parse_args, R.run_name


def parse_args():
    a = _parse_args()
    a.kappa_match = KMATCH
    return a


def run_name(a):
    parts = _run_name(a).split('/')
    if a.kappa_match:
        i = next(k for k, p in enumerate(parts) if p.startswith('real_'))
        parts[i] += '_kmatch'
    return '/'.join(parts)


R.parse_args = parse_args
R.run_name = run_name
if KMATCH:
    R.generate_realistic = generate_realistic_matched

if __name__ == '__main__':
    R.train_model()
