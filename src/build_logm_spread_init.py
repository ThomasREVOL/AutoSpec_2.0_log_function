"""Arm S-table's start (task sessions/tasks/2026-11-17_network_arms.md; results phase1_logm/results/step2_plan_b.md,
"Network arms"): a step 2 network of WK's shape (64 units per step, relu_mlp_norm_hid, interval input, log transform)
that computes, at lambda_max = 0.5, stage 1's coefficient table resampled at 64 knots, exactly.

  - First layer (model/logm_planb.spread_first_layer): unit j of every step switches at log10 kappa = k_j, 64 knots
    over the table's range 0.1 to 6.2: by default the table rows kept by phase1_logm/tools/step2/spread_check.py
    (phase1_logm/plan_b/spread_knots.json, chosen on the choice pool; denser where the coefficients bend), or
    --knots_file even for 64 evenly spaced (10.3 per decade); pre-activation sigma (log10 kappa - k_j), on above the
    knot. Unit 0 (k = 0.1) is on over the whole range: it carries the linear term; unit 63 (k = 6.2) is on only above
    the range: it makes the line constant there, as the table's clamp.
  - Output layer (set_to_broken_line): the broken line through the table's values at the 64 knots; constant below 0.1.
  - One family throughout (--family, default WK s8100): the chosen table switches family at kappa = 28 and coefficients
    interpolated across families diverge, so no segment may join the two; the family is chosen on the choice pool
    (phase1_logm/tools/step2/spread_check.py), never on test matrices.
The start does not depend on the seed: every weight is set. The seed of the fine-tuning run (train_logm_step2ft.py)
picks WK's training spectra of that seed (its data_dir) and the batch order.

Writes <out>/plateau_model.pth and <out>/stdout.log, whose Arguments line is WK's (step2k, 64 wide, kappa-matched
mix) with this seed, its data_dir, scale_eps 0 and the start's description, so train_logm_step2ft.py --init_dir <out>
fine-tunes it as it fine-tuned WK.

    cd src; python build_logm_spread_init.py --seed 8000 --out ../checkpoints/randnla/logm_step2_planb/S_table_init/seed_8000
"""
import argparse
import json
import os

import numpy as np
import torch

from model.logm_model import QuadraticBackbone
from model.logm_planb import (KNOTS_PATH, TABLE_PATH, CoeffTable, interval_input, load_knots, set_to_broken_line,
                              spread_first_layer, spread_knots)

WK_ARGS = {"eval_dim": 1000, "T": 10, "sketch_dim": 10, "dataset_size": 10000, "bs": 500, "epochs": 1300, "lr": 0.0005,
           "weight_decay": 0.01, "warmup": 0.1, "seed": 8000, "hid_dim": 64, "input_dim": 5, "mlp_block": "relu_mlp_norm_hid",
           "transition": "quadratic", "input_transform": "log",
           "data_dir": "../data/logm_step2k_runs/quadratic_T10_hid64_real0.5_interval_kmatch_w0.3_e1300_seed_8000",
           "dtype": "single", "scale_eps": 0.5, "penalty_weight": 0.3, "collapse_share": 0.01, "takeoff_epoch": 150,
           "range_tau": 12.0, "range_quantile": 0.1, "range_hinge_weight": 0.0, "stop_after": 0, "realistic_share": 0.5,
           "input_mode": "interval", "moments": 0, "kappa_match": True}          # WK seed 8000's Arguments line


def build(family='WK s8100', K=64, sigma=1.0, table=TABLE_PATH, dtype=torch.float64, knots=None):
    """knots: (K,) log10 kappa, increasing; None for K evenly spaced over the table's range."""
    knots = spread_knots(K) if knots is None else torch.as_tensor(knots, dtype=torch.float64)
    K = len(knots)
    model = QuadraticBackbone(T=10, hid_dim=K, input_dim=5, mlp_block='relu_mlp_norm_hid', transition='quadratic',
                              state_norm='exact', input_transform='log').to(dtype)
    values = CoeffTable(table, family=family)(10 ** knots)                     # (K, T, 13)
    spread_first_layer(model, knots, sigma)
    set_to_broken_line(model, knots, values, sigma)
    return model.eval(), knots, values


def check(model, knots, values):
    """Max |network - broken line| over 20,001 kappa from 10^0 to 10^6.5 (lambda_max 0.5), float64; the broken line by
    numpy's interp (clamped at the ends), independently of the network."""
    lk = np.linspace(0.0, 6.5, 20001)
    lam = torch.cat([torch.full((len(lk), 5), 0.5, dtype=torch.float64), torch.tensor(0.5 / 10 ** lk)[:, None].repeat(1, 5)], 1)
    with torch.no_grad():
        C = torch.stack(model.double()(lam, model_input=interval_input(lam), coeff_only=True)[1], 1).numpy()
    v = values.numpy()
    ref = np.stack([np.stack([np.interp(lk, knots.numpy(), v[:, t, c]) for c in range(v.shape[2])], 1)
                    for t in range(v.shape[1])], 1)                             # (L, T, 13)
    return float(np.abs(C - ref).max()), float(np.abs(ref).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--family', default='WK s8100')
    ap.add_argument('--K', type=int, default=64)
    ap.add_argument('--sigma', type=float, default=1.0)
    ap.add_argument('--table', default=TABLE_PATH)
    ap.add_argument('--data_dir', default=None, help="default: WK's spectra cache for this seed (step2k.sbatch's DATA_DIR)")
    ap.add_argument('--knots_file', default=KNOTS_PATH, help='the switch points (spread_check.py); "even" for --K evenly spaced')
    a = ap.parse_args()
    knots, rule = None, 'even'
    if a.knots_file != 'even':
        knots, rec = load_knots(a.knots_file)
        if rec['family'] != a.family:
            raise SystemExit('the knots were chosen for %s, not %s' % (rec['family'], a.family))
        rule = os.path.relpath(a.knots_file)
    model, knots, values = build(a.family, a.K, a.sigma, a.table, knots=knots)
    a.K = len(knots)
    err, scale = check(model, knots, values)
    print('S-table start: %d knots (%s) over log10 kappa %.2f to %.2f, family %s; max |network - broken line| %.2e (values up to %.2e)' % (
        a.K, rule, knots[0], knots[-1], a.family, err, scale))
    if err > 1e-9 * max(1.0, scale):
        raise SystemExit('the network does not reproduce the broken line')
    os.makedirs(a.out, exist_ok=True)
    torch.save({k: v.float() for k, v in model.state_dict().items()}, os.path.join(a.out, 'plateau_model.pth'))
    args = dict(WK_ARGS, seed=a.seed, scale_eps=0.0,
                data_dir=a.data_dir or WK_ARGS['data_dir'].replace('seed_8000', 'seed_%d' % a.seed),
                spread=dict(knots=a.K, rule=rule, lk_lo=float(knots[0]), lk_hi=float(knots[-1]), sigma=a.sigma, start='table',
                            family=a.family, table=os.path.relpath(a.table)))
    with open(os.path.join(a.out, 'stdout.log'), 'w') as f:
        f.write('=====> Step 2 trainer (build_logm_spread_init.py: arm S-table start, the table at %d knots, family %s; '
                'not trained)\n' % (a.K, a.family))
        f.write('=====> Arguments: %s\n' % json.dumps(args))
        f.write('=====> max |network - broken line| %.3e over log10 kappa 0 to 6.5\n' % err)
    print('wrote %s (plateau_model.pth, stdout.log; data_dir %s)' % (a.out, args['data_dir']))


if __name__ == '__main__':
    main()
