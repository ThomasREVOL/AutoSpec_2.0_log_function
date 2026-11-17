"""Plan B network arms (task sessions/tasks/2026-11-17_network_arms.md; results phase1_logm/results/step2_plan_b.md,
"Network arms"): train_logm_step2k.py (and so train_logm_step2r.py) run unchanged, with WK's recipe, and one of two
changes to the network. Nothing here edits those trainers: they are imported and two of their names replaced.

  --spread      arm S-random: after the usual construction (the same calls and random draws as WK, so the output layer
                is WK's starting one for that seed), every step's first layer is set by model/logm_planb.spread_first_layer
                at the knots of phase1_logm/plan_b/spread_knots.json (64, one per hidden unit; sigma --spread_sigma, 1 by
                default: pre-activation sigma (log10 kappa - k_j)). Requires --hid_dim 64 (the number of knots) and
                --scale_eps 0 (A rescaled with its true lambda_max, as the table, so the network reads kappa alone).
                The run name's block segment gains _spread.
  --hid2 N      arm D: each step's network has two hidden layers, --hid_dim then N units (model/logm_planb.DeepBackbone);
                use with --mlp_block relu_mlp2_hid. The run name's block segment reads relu_mlp2_hid_hid_<hid_dim>x<N>.
The Arguments line of the log carries "spread" (the knots and sigma) or "hid2".

    python train_logm_step2n.py <the options of train_logm_step2k.py> --spread --scale_eps 0 --hid_dim 64
    python train_logm_step2n.py <the options of train_logm_step2k.py> --hid2 64 --hid_dim 64 --mlp_block relu_mlp2_hid
"""
import sys


def _pop(flag, has_value):
    if flag not in sys.argv:
        return None
    i = sys.argv.index(flag)
    v = sys.argv[i + 1] if has_value else True
    del sys.argv[i:i + (2 if has_value else 1)]
    return v


SPREAD = bool(_pop('--spread', False))
SIGMA = float(_pop('--spread_sigma', True) or 1.0)
HID2 = _pop('--hid2', True)
HID2 = int(HID2) if HID2 is not None else None

import train_logm_step2k as K  # noqa: E402  (patches train_logm_step2r: --kappa_match)
import train_logm_step2r as R  # noqa: E402
from model.logm_model import QuadraticBackbone  # noqa: E402
from model.logm_planb import DeepBackbone, load_knots, spread_first_layer  # noqa: E402

KNOTS, KNOTS_REC = load_knots() if SPREAD else (None, None)
_parse_args, _run_name = R.parse_args, R.run_name      # train_logm_step2k's


def parse_args():
    a = _parse_args()
    if SPREAD:
        if a.hid_dim != len(KNOTS) or a.scale_eps != 0 or a.input_mode != 'interval':
            raise SystemExit('--spread needs --hid_dim %d, --scale_eps 0 and the interval input' % len(KNOTS))
        a.spread = dict(knots=len(KNOTS), sigma=SIGMA, lk=[round(float(k), 4) for k in KNOTS], family_of_knots=KNOTS_REC['family'],
                        file='phase1_logm/plan_b/spread_knots.json')
    if HID2 is not None:
        if a.mlp_block != 'relu_mlp2_hid':
            raise SystemExit('--hid2 needs --mlp_block relu_mlp2_hid')
        a.hid2 = HID2
    elif a.mlp_block == 'relu_mlp2_hid':
        raise SystemExit('--mlp_block relu_mlp2_hid needs --hid2')
    return a


def run_name(a):
    parts = _run_name(a).split('/')
    if HID2 is not None:
        parts[1] = '%s_hid_%dx%d' % (a.mlp_block, a.hid_dim, HID2)
    if SPREAD:
        parts[1] += '_spread'
    return '/'.join(parts)


def backbone(**kw):
    """train_logm_step2r.py builds its model with QuadraticBackbone(T=..., hid_dim=..., ...): this replaces it."""
    if kw.get('mlp_block') == 'relu_mlp2_hid':
        return DeepBackbone(hid2=HID2, **kw)
    model = QuadraticBackbone(**kw)
    if SPREAD:
        spread_first_layer(model, KNOTS, SIGMA)
    return model


R.parse_args = parse_args
R.run_name = run_name
R.QuadraticBackbone = backbone

if __name__ == '__main__':
    R.train_model()
