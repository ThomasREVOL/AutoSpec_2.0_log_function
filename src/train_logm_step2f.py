"""Step 2 with a spectral feature input (log-spectrum quantiles or Lanczos Ritz values; src/model/logm_features.py),
on the realistic-shape mix: train_logm_step2r.py run unchanged, with one more option.

  --features moments | quantiles | ritz   which K extra numbers the network reads (K = --moments, which must be > 0).

train_logm_step2r.py is imported, not edited (jobs of arms C1 and C2 use it): its parse_args gains --features, its
model class for --moments > 0 becomes the chosen backbone, and its run name's segment _mom<K> becomes _<features><K>,
so these runs do not share folders with the moment runs. The Arguments line of the log carries "features".

    python train_logm_step2f.py <the options of train_logm_step2r.py> --moments 8 --features quantiles
"""
import sys

import train_logm_step2r as R
from model.logm_features import FEATURES


def _features_from_argv():
    feat = 'moments'
    if '--features' in sys.argv:
        i = sys.argv.index('--features')
        feat = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    if feat not in FEATURES:
        raise SystemExit('--features must be one of %s' % ', '.join(FEATURES))
    return feat


FEAT = _features_from_argv()
_parse_args, _run_name = R.parse_args, R.run_name


def parse_args():
    a = _parse_args()
    if a.moments <= 0:
        raise SystemExit('--features needs --moments K > 0 (the number of features)')
    a.features = FEAT
    return a


def run_name(a):
    seg = '_mom%d' % a.moments
    name = _run_name(a)
    assert seg in name
    return name.replace(seg, '_%s%d' % (a.features, a.moments)) if a.features != 'moments' else name


R.parse_args = parse_args
R.run_name = run_name
R.MomentBackbone = FEATURES[FEAT]

if __name__ == '__main__':
    R.train_model()
