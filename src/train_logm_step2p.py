"""Step 2 with per-step Ritz values (arm P of phase1_logm/results/step2_next_inputs.md; src/model/logm_perstep.py):
train_logm_step2k.py (and so train_logm_step2r.py) run unchanged, with the backbone replaced.

  --moments K       the number of Ritz values (of A, and of the state at each step); must be > 0.
  --kappa_match     as in train_logm_step2k.py.

The model class for --moments > 0 becomes PerStepRitzBackbone; the run name's segment _mom<K> becomes _psritz<K>, so
these runs do not share folders with the moment runs; the Arguments line of the log carries "features": "perstep_ritz".

    python train_logm_step2p.py <the options of train_logm_step2r.py> --moments 8 [--kappa_match]
"""
import train_logm_step2k as K  # noqa: F401  (patches train_logm_step2r for --kappa_match)
import train_logm_step2r as R
from model.logm_perstep import PerStepRitzBackbone

_parse_args, _run_name = R.parse_args, R.run_name


def parse_args():
    a = _parse_args()
    if a.moments <= 0:
        raise SystemExit('arm P needs --moments K > 0 (the number of Ritz values)')
    a.features = 'perstep_ritz'
    return a


def run_name(a):
    seg = '_mom%d' % a.moments
    name = _run_name(a)
    assert seg in name
    return name.replace(seg, '_psritz%d' % a.moments)


R.parse_args = parse_args
R.run_name = run_name
R.MomentBackbone = PerStepRitzBackbone

if __name__ == '__main__':
    R.train_model()
