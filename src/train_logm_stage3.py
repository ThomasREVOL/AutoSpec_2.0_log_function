"""Plan B stage 3 trainer (task sessions/tasks/2026-11-17_stage3.md; results phase1_logm/results/step2_plan_b.md,
"Stage 3"): the table plus a correction network (model/logm_stage3.TableCorrection), trained end to end with

    loss = the step 2 loss (log r + 0.3 max(0, log r)^2, r against s_1024 floored at float32 precision)
           + mu * mean over the batch of |(c - c_table) / sigma|^2  (= |s * correction|^2, summed over the T x 13).

Data, as train_logm_step2ft.py builds it for a WK seed (WK's step2k configuration, src/build_logm_spread_init.WK_ARGS):
the generator spectra from WK's cache of that seed (--data_dir; drawn anew with a warning if missing), the realistic
half redrawn with WK's generator (seed + 2, kappa matched), every spectrum divided by 2 lambda_max (exact scaling; the
table's lambda_max = 0.5). The test set is WK's (its cache), with the same scaling. Stage 2's precision regime: batches of
--bs, linear warm-up to --lr over --warmup_epochs then cosine to --lr_min, no weight decay; then an optional full-batch
L-BFGS finish on --lbfgs_spectra training spectra (the round with the best selection-half objective).

Logged per epoch, in train_logm_step2r.py's format (report_backbones.py reads it): the selection and held-out halves
of the test set (generator spectra only, dimension 1000); and a validation pool of realistic shapes (640 kappa-matched
spectra of the mix's realistic generator, dimension 1000, generator seed + 5), reported beside the generator part (the
selection half), so that mu > 0 can be chosen on the part where training on the mix loses (S_table lost on realistic
test shapes while gaining on generator spectra; head's addendum). Before any step:
the table's own errors on the same sets and the model's (they must agree to rounding: the correction starts at zero).
The usability rule as every step 2 run (src/utils/plateau.py).

    cd src; python train_logm_stage3.py --seed 8000 --features M --mu 0 [--epochs 400 --bs 2000 --lr 1e-5 ...]
"""
import argparse
import json
import math
import os
import sys

import torch
import torch.optim as optim

from build_logm_spread_init import WK_ARGS
from model.logm_model import run_exact
from model.logm_stage3 import SCALES_PATH, TableCorrection
from model.logm_planb import TABLE_PATH
from utils.generate_eigenspectrum import generate_linsolve
from utils.realistic_spectra_matched import generate_realistic_matched
from utils.train_utils import set_seed
from utils.logm_utils import pad_to, padding_mask
from utils.plateau import in_plateau, judge as judge_plateau
from utils.logm_loss import (DELTA_F, MATCHED_TERMS, REFERENCE_TERMS, compute_logm_loss, log_rec_error,
                             log_reference_error, scale_factor)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LN10 = math.log(10)


def parse_args():
    p = argparse.ArgumentParser(description='Plan B stage 3: the table plus a correction network')
    p.add_argument('--seed', type=int, required=True, help="a WK seed: its training spectra (cache) and test set")
    p.add_argument('--features', default='M', choices=['M', 'P', 'K'], help='M moments, P per-step Ritz values, K log kappa only')
    p.add_argument('--mu', type=float, default=0.0)
    p.add_argument('--hid', type=int, default=64)
    p.add_argument('--n_ritz', type=int, default=8)
    p.add_argument('--epochs', type=int, default=400)
    p.add_argument('--bs', type=int, default=2000)
    p.add_argument('--lr', type=float, default=1e-5, help='peak; 1e-4 threw the pilot back and did not recover (step2_plan_b.md)')
    p.add_argument('--lr_min', type=float, default=1e-7)
    p.add_argument('--warmup_epochs', type=int, default=20)
    p.add_argument('--weight_decay', type=float, default=0.0)
    p.add_argument('--lbfgs_rounds', type=int, default=10)
    p.add_argument('--lbfgs_iters', type=int, default=50)
    p.add_argument('--lbfgs_spectra', type=int, default=20000)
    p.add_argument('--lbfgs_chunk', type=int, default=2000)
    p.add_argument('--num_copies', type=int, default=20, help="WK's copies of each kept batch (smoke runs: fewer)")
    p.add_argument('--data_dir', default=None, help="default: WK's cache for the seed (step2k.sbatch's DATA_DIR)")
    p.add_argument('--scales', default=SCALES_PATH)
    p.add_argument('--table', default=TABLE_PATH)
    p.add_argument('--stop_after', type=int, default=0, help='smoke runs: stop the Adam phase after this many epochs')
    return p.parse_args()


def run_name(a):
    lb = '_lbfgs_%dx%d_%d' % (a.lbfgs_rounds, a.lbfgs_iters, a.lbfgs_spectra) if a.lbfgs_rounds else ''
    return (f"stage3/{a.features}_mu_{a.mu:g}_hid_{a.hid}/bs_{a.bs}_lr_{a.lr:g}_to_{a.lr_min:g}_wd_{a.weight_decay:g}_epochs_{a.epochs}"
            f"{lb}{'_stop%d' % a.stop_after if a.stop_after else ''}/seed_{a.seed}")


def train_model():
    a = parse_args()
    ia = dict(WK_ARGS, seed=a.seed)
    ia['data_dir'] = a.data_dir or ia['data_dir'].replace('seed_8000', 'seed_%d' % a.seed)
    set_seed(a.seed)
    dtype = torch.float32
    bs0, steps_per_epoch = ia['bs'], ia['dataset_size'] // ia['bs']
    ckpt_root = os.environ.get('CKPT_SRC_DIR', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'checkpoints', 'randnla', 'logm_step2_planb')))
    save_dir = os.path.join(ckpt_root, run_name(a))
    os.makedirs(save_dir, exist_ok=True)
    stdout_file = open(os.path.join(save_dir, 'stdout.log'), 'w')
    stderr_file = open(os.path.join(save_dir, 'stderr.log'), 'w')
    sys.stdout, sys.stderr = stdout_file, stderr_file
    scales = json.load(open(a.scales))
    args = dict(ia, epochs=a.epochs, bs=a.bs, lr=a.lr, warmup=a.warmup_epochs / a.epochs, weight_decay=a.weight_decay,
                scale_eps=0.0, stop_after=a.stop_after, hid_dim=a.hid, mlp_block='stage3_correction', input_mode='interval',
                stage3=dict(features=a.features, mu=a.mu, hid=a.hid, n_ritz=a.n_ritz, lr_min=a.lr_min, scales=os.path.relpath(a.scales),
                            s=scales['s'], table=os.path.relpath(a.table), lbfgs_rounds=a.lbfgs_rounds, lbfgs_iters=a.lbfgs_iters,
                            lbfgs_spectra=a.lbfgs_spectra, num_copies=a.num_copies, data_bs=bs0))
    print(f"=====> Step 2 trainer (train_logm_stage3.py: the table plus a correction, features {a.features}, mu {a.mu:g}). "
          f"Saving logs and models to {save_dir}")
    print(f"=====> Arguments: {json.dumps(args)}")
    print(f"=====> delta_f = {DELTA_F:.6g}, reference s_{REFERENCE_TERMS}, cost-matched series s_{MATCHED_TERMS}")

    model = TableCorrection(T=ia['T'], features=a.features, hid=a.hid, n_ritz=a.n_ritz, scales_path=a.scales,
                            table_path=a.table).to(device)
    print(model)
    print(f"Scales: s = {model.s.item():.4f}; sigma per step (median over the 13): "
          + ', '.join('%.2e' % v for v in model.sigma.median(1).values.tolist()))
    optimizer = optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    W = min(a.warmup_epochs, a.epochs - 1)

    def lr_factor(e):
        if e < W:
            return 0.01 + 0.99 * e / W
        t = (e - W) / max(1, a.epochs - 1 - W)
        return (a.lr_min + (a.lr - a.lr_min) * 0.5 * (1 + math.cos(math.pi * t))) / a.lr
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    # ---------------------------------------------------------------- training spectra, as train_logm_step2ft.py
    dims = [100, 200, 500, 1000, 2000]
    target_dim, subset_factor = dims[-1], 10
    u_gen = torch.Generator().manual_seed(a.seed + 1)
    real_gen = torch.Generator().manual_seed(a.seed + 2)

    def spectra_for(dim):
        path = os.path.join(ia['data_dir'], f"train/dtype_{ia['dtype']}/shift_0.0/dim_{dim}_dataset_size_{ia['dataset_size']}_bs_{bs0}.pt")
        if os.path.exists(path):
            return torch.load(path, map_location=device).to(dtype)
        print(f"WARNING: {path} not found; generating new spectra (not WK's)")
        return generate_linsolve(num_batches=steps_per_epoch, batch_size=bs0, dim=dim, device=device, shift_ratio=0.0, dtype=dtype)

    rows = []
    for dim in dims:
        s = spectra_for(dim)
        nb = s.shape[0]
        s = s.reshape(-1, s.shape[-1])
        s = s[torch.randperm(s.shape[0], device=device)].view(nb, bs0, -1)[: nb // subset_factor]
        n_realistic = int(round(ia['realistic_share'] * s.shape[0]))
        for _ in range(a.num_copies):
            for bi, batch in enumerate(s):
                if bi >= s.shape[0] - n_realistic:
                    batch = generate_realistic_matched(1, bs0, dim, real_gen, device=device, dtype=dtype)[0]
                torch.randn(dim, ia['sketch_dim'], device=device, dtype=dtype)          # step 1's draws, discarded
                torch.randn(dim, ia['sketch_dim'] * 4, device=device, dtype=dtype)
                torch.rand(bs0, device=device, dtype=dtype)
                torch.rand(bs0, device=device, dtype=dtype)
                scale = scale_factor(batch[:, :1].cpu().double(), 0.0, u_gen).to(device)
                lam = (batch.double() / scale)
                mask = torch.ones_like(lam)
                log_e_ser = log_reference_error(lam, mask, REFERENCE_TERMS)
                n_real = torch.full((bs0, 1), float(dim), device=device, dtype=torch.float64)
                rows.append(torch.cat([pad_to(lam, target_dim), n_real, log_e_ser[:, None]], dim=1).to(dtype))
    flat = torch.cat(rows)
    del rows
    print(f"Training set: {tuple(flat.shape)} spectra (scaled eigenvalues padded to {target_dim}, real dimension, log e_ser), "
          f"in batches of {a.bs}")

    # ---------------------------------------------------------------- test set (WK's) and the validation pool of the mix
    test_path = os.path.join(ia['data_dir'], f"eval/dtype_{ia['dtype']}/shift_0.0/dim_{ia['eval_dim']}_dataset_size_80.pt")
    if os.path.exists(test_path):
        test = torch.load(test_path, map_location=device)
    else:
        print(f"WARNING: {test_path} not found; generating a new test set (not WK's)")
        test = generate_linsolve(num_batches=40, batch_size=32, dim=ia['eval_dim'], device=device, shift_ratio=0.0, dtype=dtype)
    test = test.reshape(-1, ia['eval_dim']).double()
    n_eval = test.shape[0] // 2
    real_val = generate_realistic_matched(1, n_eval, ia['eval_dim'], torch.Generator().manual_seed(a.seed + 5),
                                          device=device, dtype=torch.float64)[0].double()
    sets = {'selection': test[:n_eval], 'held-out': test[n_eval:], 'validation': real_val}   # validation: realistic shapes
    ev = {}
    for name, x in sets.items():
        lam = x / (2 * x[:, :1])                                                   # exact scaling
        mask = torch.ones_like(lam)
        ev[name] = dict(lam=lam.to(dtype), mask=mask.to(dtype), ser=log_reference_error(lam, mask, REFERENCE_TERMS),
                        e11=log_reference_error(lam, mask, MATCHED_TERMS))
    h = ev['held-out']
    takeoff_line = (-(h['e11'] - h['ser']) / LN10).mean().item()
    print(f"Take-off line (the series s_11 on the held-out half): {takeoff_line:.6f}")

    def evaluate(table_only=False):
        model.eval()
        res = {}
        with torch.no_grad():
            for name, d in ev.items():
                if table_only:
                    base = model.base(d['lam'])
                    coeffs = [base[:, t].to(dtype) for t in range(base.shape[1])]
                else:
                    coeffs, _ = model(d['lam'], d['mask'])
                q1, l1, _ = run_exact(d['lam'], coeffs, d['mask'])
                log_r = log_rec_error(q1, l1, d['lam'], d['mask']).double() - d['ser']
                res[name] = dict(obj=(-log_r / LN10).mean().item(), worse=int((log_r > 0).sum()),
                                 worse_11=int((log_r + d['ser'] > d['e11']).sum()), n=d['lam'].shape[0], log_r=log_r)
        return res

    def report(tag, res, extra=''):
        print(f"{tag} | Digits over s_{REFERENCE_TERMS} (objective): " + ', '.join(
            f"{k} {v['obj']:.6f}" for k, v in res.items()) + f" | worse than s_{REFERENCE_TERMS}: " + ', '.join(
            f"{v['worse']}/{v['n']}" for v in res.values()) + extra, flush=True)

    def batch_loss(batch):
        lam, n_real, log_e_ser = batch[:, :target_dim], batch[:, target_dim], batch[:, target_dim + 1]
        mask = padding_mask(n_real, target_dim, dtype=batch.dtype)
        coeffs, corr = model(lam, mask)
        q1, l1, _ = run_exact(lam, coeffs, mask)
        out = compute_logm_loss(q1, l1, lam, mask, log_e_ser, ia['penalty_weight'])
        dist = (corr ** 2).sum((1, 2)).mean()
        out['accuracy'] = out['loss']
        out['distance'] = dist
        out['loss'] = out['loss'] + a.mu * dist.to(out['loss'].dtype)
        return out

    tab_res = evaluate(table_only=True)
    report('The table', tab_res)
    init_res = evaluate()
    report('Initial evaluation (the model; the correction is zero)', init_res,
           ' | largest |log r - the table\'s| ' + ', '.join('%s %.2e' % (k, (init_res[k]['log_r'] - tab_res[k]['log_r']).abs().max().item())
                                                          for k in ev))

    # ---------------------------------------------------------------- Adam phase
    epoch_lrs, plateau, collapsed_flags = [], [], []
    nb = flat.shape[0] // a.bs
    for epoch in range(a.epochs):
        model.train()
        perm = torch.randperm(flat.shape[0], device=flat.device)[: nb * a.bs]
        sums = {'loss': 0.0, 'acc': 0.0, 'dist': 0.0, 'worse': 0, 'n': 0, 'steps': 0}
        lr_now = scheduler.get_last_lr()[0]
        for step in range(nb):
            batch = flat[perm[step * a.bs:(step + 1) * a.bs]]
            optimizer.zero_grad()
            out = batch_loss(batch)
            out['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            sums['loss'] += out['loss'].item()
            sums['acc'] += out['accuracy'].item()
            sums['dist'] += out['distance'].item()
            sums['worse'] += int((out['log_r'] > 0).sum())
            sums['n'] += batch.shape[0]
            sums['steps'] += 1
            if step == 0:
                print(f"Training Step {epoch * nb} | Epoch {epoch:4d} | Loss: {out['loss'].item():.6f} | digits over "
                      f"s_{REFERENCE_TERMS} {(-out['log_r'] / LN10).mean().item():.4f} | distance {out['distance'].item():.4g} | LR: {lr_now:.6e}")
        res = evaluate()
        s, h, v = res['selection'], res['held-out'], res['validation']
        print(f"Evaluation: Epoch {epoch:4d} | Loss: {sums['loss'] / sums['steps']:.6f} | Digits over s_{REFERENCE_TERMS} "
              f"(objective): {s['obj']:.6f} # worse than s_{REFERENCE_TERMS}: {s['worse']}/{s['n']} | worse than s_11: "
              f"{s['worse_11']}/{s['n']} | training: accuracy loss {sums['acc'] / sums['steps']:.6f}, distance "
              f"{sums['dist'] / sums['steps']:.4g}, worse than s_{REFERENCE_TERMS} {sums['worse']}/{sums['n']}")
        print(f"Held-out Evaluation: Epoch {epoch:4d} | Digits over s_{REFERENCE_TERMS} (objective): {h['obj']:.6f} # worse "
              f"than s_{REFERENCE_TERMS}: {h['worse']}/{h['n']} | worse than s_11: {h['worse_11']}/{h['n']}")
        print(f"Validation (realistic shapes): Epoch {epoch:4d} | Digits over s_{REFERENCE_TERMS} (objective): {v['obj']:.6f} | "
              f"the table's {tab_res['validation']['obj']:.6f} # worse than s_{REFERENCE_TERMS}: {v['worse']}/{v['n']} | generator "
              f"part (selection half): {s['obj']:.6f}, the table's {tab_res['selection']['obj']:.6f}")
        epoch_lrs.append(lr_now)
        if in_plateau(epoch_lrs):
            plateau.append((epoch, s['obj'], h['obj'], {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}, v['obj']))
            collapsed_flags.append(h['worse_11'] > ia['collapse_share'] * h['n'])
        scheduler.step()
        stdout_file.flush()
        stderr_file.flush()
        if a.stop_after and epoch + 1 >= a.stop_after:
            print(f"Stopped after {a.stop_after} epochs (smoke run)")
            break
    torch.save(model.state_dict(), os.path.join(save_dir, 'final_model.pth'))
    verdict = judge_plateau([p[0] for p in plateau], [p[1] for p in plateau], [p[2] for p in plateau],
                            takeoff=takeoff_line, collapsed=collapsed_flags)
    if verdict['evaluations']:
        torch.save(plateau[verdict['index']][3], os.path.join(save_dir, 'plateau_model.pth'))
        verdict['median_validation'] = plateau[verdict['index']][4]
    print(f"Plateau: epochs {verdict['first_epoch']} to {verdict['last_epoch']} ({verdict['evaluations']} evaluations; "
          f"the cool-down starts at epoch {verdict['cooldown_first_epoch']}), {verdict['collapses']} collapses | "
          f"median model: epoch {verdict['median_epoch']}, held-out {verdict['median_held_out']:.6f} | "
          f"take-off line {verdict['takeoff_line']}, took off: {verdict['took_off']} | usable: {verdict['usable']}")
    print(f"Gain over the table (digits over s_{REFERENCE_TERMS}): held-out (generator) {tab_res['held-out']['obj']:.6f} to "
          f"{verdict['median_held_out']:.6f}; validation (realistic shapes) {tab_res['validation']['obj']:.6f} to "
          f"{verdict.get('median_validation', float('nan')):.6f}")
    with open(os.path.join(save_dir, 'plateau.json'), 'w') as f:
        json.dump(dict(verdict, table={k: v['obj'] for k, v in tab_res.items()}), f, indent=2)

    # ---------------------------------------------------------------- optional L-BFGS finish, from the plateau median model
    if a.lbfgs_rounds and verdict['evaluations']:
        model.load_state_dict(plateau[verdict['index']][3])
        g = torch.Generator(device='cpu').manual_seed(a.seed + 3)
        sample = flat[torch.randperm(flat.shape[0], generator=g)[: a.lbfgs_spectra].to(flat.device)]
        model.train()
        model._train_gen = torch.Generator().manual_seed(model.TRAIN_SEED + 1)
        opt = optim.LBFGS(model.parameters(), lr=1, max_iter=a.lbfgs_iters, history_size=50, line_search_fn='strong_wolfe',
                          tolerance_grad=1e-12, tolerance_change=1e-14)
        fixed = a.features == 'P'

        def closure():
            if fixed:                                          # the same probe vectors at every evaluation (a fixed objective)
                model._train_gen = torch.Generator().manual_seed(model.TRAIN_SEED + 1)
            opt.zero_grad()
            total = torch.zeros((), device=device, dtype=dtype)
            for c in sample.split(a.lbfgs_chunk):
                loss = batch_loss(c)['loss'] * (c.shape[0] / sample.shape[0])
                if torch.isfinite(loss):
                    loss.backward()
                total = total + loss.detach()
            return total

        best = (verdict['median_selection'], -1, {k: x.clone() for k, x in plateau[verdict['index']][3].items()}, None)
        for r in range(a.lbfgs_rounds):
            try:
                loss = opt.step(closure)
            except RuntimeError as e:
                print(f"L-BFGS round {r}: stopped ({e})")
                break
            res = evaluate()
            report(f"L-BFGS round {r:3d}", res, f" | sample loss {float(loss):.6f}")
            if not math.isfinite(res['selection']['obj']):
                break
            if res['selection']['obj'] > best[0]:
                best = (res['selection']['obj'], r, {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}, res)
            stdout_file.flush()
        if best[1] >= 0:
            torch.save(best[2], os.path.join(save_dir, 'lbfgs_model.pth'))
            h = best[3]['held-out']
            ok = h['worse_11'] <= ia['collapse_share'] * h['n'] and h['obj'] > takeoff_line
            print(f"L-BFGS: best round {best[1]} (selection {best[0]:.6f}), held-out {h['obj']:.6f}, validation "
                  f"{best[3]['validation']['obj']:.6f}, worse than s_11 {h['worse_11']}/{h['n']} | usable: {ok}")
        else:
            print("L-BFGS: no round improved the selection half; lbfgs_model.pth not written")


if __name__ == '__main__':
    train_model()
