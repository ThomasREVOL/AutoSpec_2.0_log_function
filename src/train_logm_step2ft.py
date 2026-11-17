"""Plan B, stage 2 (task sessions/tasks/2026-11-16_plan_b.md; results phase1_logm/results/step2_plan_b.md): fine-tune a
trained step 2 network for precision, with the same loss and the same training spectra.

The oracle check (phase1_logm/results/step2_oracle.md) found WK's coefficients within 0.1 to 6% of the best interval-only
ones, yet 5 times less accurate: the error is very sensitive to the coefficients, and WK ends its schedule still
imprecise. This trainer starts from a finished run's plateau model and continues with:
  - the same loss (src/utils/logm_loss.py, log r + w max(0, log r)^2), the same training spectra and the same test set:
    the init run's options (read from its stdout.log) rebuild them with the same calls in the same order as
    train_logm_step2r.py / train_logm_step2k.py (same seed, same generator subset, same realistic batches, same u);
  - a lower learning rate: a linear warm-up from --lr / 100 to --lr over --warmup_epochs, then cosine to --lr_min;
    larger batches (--bs, from the same spectra);
    and no weight decay by default (less gradient noise, no pull away from the optimum);
  - optionally (--lbfgs_rounds > 0) a final full-batch L-BFGS phase (strong Wolfe) from the plateau median model, on a
    fixed sample of --lbfgs_spectra training spectra: deterministic steps, the usual finish when a small network must be
    precise;
  - --dtype double to run the network and the recurrence in float64 (gradients of errors near the float32 floor);
  - --scale_eps 0 for the exact scaling (each spectrum divided by 2 lambda_max, so lambda_max = 0.5 always, as the
    coefficient table of stage 1); the default is the init run's (0.5). The test set follows the same scaling.
The usability rule is unchanged (src/utils/plateau.py: the plateau is the second half of the cool-down, LR below a tenth
of the highest; no collapse; take-off line s_11); plateau_model.pth is the plateau's median model. The L-BFGS model
(lbfgs_model.pth) is the round with the best selection-half objective, usable if its held-out evaluation is no collapse
and above the take-off line. Before any step the init model is evaluated on the same test set ("Initial evaluation").

The log's first line keeps the step 2 prefix and its Arguments line carries the init run's options updated with this
run's, so step2r_eval.load and report_backbones.py read it as a step 2 run.

    python train_logm_step2ft.py --init_dir <run folder with stdout.log and plateau_model.pth> [--epochs 400] [--bs 2000]
        [--lr 1e-5] [--lr_min 1e-7] [--warmup_epochs 20] [--weight_decay 0] [--dtype single|double] [--scale_eps 0.5|0]
        [--lbfgs_rounds 10 --lbfgs_iters 50 --lbfgs_spectra 20000]
"""
import argparse
import json
import math
import os
import re
import sys

import torch
import torch.optim as optim

from utils.generate_eigenspectrum import generate_linsolve
from utils.realistic_spectra import generate_realistic
from utils.realistic_spectra_matched import generate_realistic_matched
from utils.train_utils import set_seed
from model.logm_model import QuadraticBackbone, run_exact
from utils.logm_utils import pad_to, padding_mask
from utils.plateau import in_plateau, judge as judge_plateau
from utils.logm_loss import (DELTA_F, MATCHED_TERMS, REFERENCE_TERMS, compute_logm_loss, log_rec_error,
                             log_reference_error, scale_factor)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LN10 = math.log(10)


def parse_args():
    p = argparse.ArgumentParser(description='Step 2, Plan B stage 2: fine-tuning for precision')
    p.add_argument('--init_dir', required=True, help='the run to start from: its stdout.log and plateau_model.pth')
    p.add_argument('--init_model', default='plateau_model.pth', help='file name in --init_dir')
    p.add_argument('--epochs', type=int, default=400)
    p.add_argument('--bs', type=int, default=2000, help='fine-tuning batch size (the spectra are built in the init run\'s batches)')
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--lr_min', type=float, default=1e-7)
    p.add_argument('--warmup_epochs', type=int, default=20)
    p.add_argument('--weight_decay', type=float, default=0.0)
    p.add_argument('--dtype', default=None, choices=['single', 'double'], help="default: the init run's")
    p.add_argument('--scale_eps', type=float, default=None, help="default: the init run's; 0 is the exact scaling")
    p.add_argument('--lbfgs_rounds', type=int, default=0)
    p.add_argument('--lbfgs_iters', type=int, default=50)
    p.add_argument('--lbfgs_spectra', type=int, default=20000)
    p.add_argument('--lbfgs_chunk', type=int, default=2000)
    p.add_argument('--num_copies', type=int, default=20, help="the init trainer's copies of each kept batch (smoke runs: fewer)")
    p.add_argument('--stop_after', type=int, default=0, help='smoke runs: stop the Adam phase after this many epochs')
    return p.parse_args()


def init_args(folder):
    with open(os.path.join(folder, 'stdout.log')) as f:
        head = [next(f) for _ in range(3)]
    if not head[0].startswith('=====> Step 2 trainer'):
        raise SystemExit('%s is not a step 2 run' % folder)
    return json.loads(re.search(r'Arguments: (\{.*\})', head[1]).group(1))


def run_name(a, ia):
    init = '%s_T%d_hid%d_real%g_in_%s%s_seed_%d' % (ia['transition'], ia['T'], ia['hid_dim'], ia.get('realistic_share', 0),
                                                   ia.get('input_mode', 'extremes'), '_kmatch' if ia.get('kappa_match') else '',
                                                   ia['seed'])
    lb = '_lbfgs_%dx%d_%d' % (a.lbfgs_rounds, a.lbfgs_iters, a.lbfgs_spectra) if a.lbfgs_rounds else ''
    return (f"finetune/from_{init}/bs_{a.bs}_lr_{a.lr:g}_to_{a.lr_min:g}_wd_{a.weight_decay:g}_epochs_{a.epochs}"
            f"/eps_{a.scale_eps:g}_dtype_{a.dtype}{lb}{'_stop%d' % a.stop_after if a.stop_after else ''}")


def network_input(lam, mode):
    if mode == 'extremes':
        return lam
    x = lam.clone()
    x[:, :5] = lam[:, :1]
    x[:, -5:] = lam[:, -1:]
    return x


def train_model():
    a = parse_args()
    ia = init_args(a.init_dir)
    if ia.get('moments') or ia.get('features') or ia['transition'] != 'quadratic':
        raise SystemExit('only the quadratic step 2 networks without moments or features are supported')
    a.dtype = a.dtype or ia['dtype']
    a.scale_eps = ia['scale_eps'] if a.scale_eps is None else a.scale_eps
    mode, seed, T, bs0 = ia.get('input_mode', 'extremes'), ia['seed'], ia['T'], ia['bs']
    set_seed(seed)
    dtype = torch.float32 if a.dtype == 'single' else torch.float64
    steps_per_epoch = ia['dataset_size'] // bs0

    ckpt_root = os.environ.get('CKPT_SRC_DIR', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'checkpoints', 'randnla', 'logm_step2')))
    save_dir = os.path.join(ckpt_root, run_name(a, ia))
    os.makedirs(save_dir, exist_ok=True)
    stdout_file = open(os.path.join(save_dir, 'stdout.log'), 'w')
    stderr_file = open(os.path.join(save_dir, 'stderr.log'), 'w')
    sys.stdout, sys.stderr = stdout_file, stderr_file
    args = dict(ia)
    args.update(epochs=a.epochs, bs=a.bs, lr=a.lr, warmup=a.warmup_epochs / a.epochs, weight_decay=a.weight_decay, dtype=a.dtype,
                scale_eps=a.scale_eps, stop_after=a.stop_after,
                fine_tune=dict(init_dir=os.path.abspath(a.init_dir), init_model=a.init_model, lr_min=a.lr_min,
                               lbfgs_rounds=a.lbfgs_rounds, lbfgs_iters=a.lbfgs_iters, lbfgs_spectra=a.lbfgs_spectra,
                               num_copies=a.num_copies, data_bs=bs0))
    print(f"=====> Step 2 trainer (train_logm_step2ft.py: fine-tuning {os.path.abspath(a.init_dir)}/{a.init_model}). "
          f"Saving logs and models to {save_dir}")
    print(f"=====> Arguments: {json.dumps(args)}")
    print(f"=====> delta_f = {DELTA_F:.6g}, reference s_{REFERENCE_TERMS}, cost-matched series s_{MATCHED_TERMS}")

    # the same model construction as the init run (same global random draws), then the init weights
    model = QuadraticBackbone(T=T, hid_dim=ia['hid_dim'], input_dim=ia['input_dim'], mlp_block=ia['mlp_block'],
                              transition=ia['transition'], state_norm='exact', input_transform=ia['input_transform']).to(device=device, dtype=dtype)
    model.load_state_dict(torch.load(os.path.join(a.init_dir, a.init_model), map_location=device))
    model = model.to(device=device, dtype=dtype)
    print(model)
    optimizer = optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    W = min(a.warmup_epochs, a.epochs - 1)

    def lr_factor(e):
        """Linear warm-up from lr / 100 over W epochs (a fresh Adam has no averaged moments: its first steps move
        every parameter by about the learning rate, which threw the smoke run back half a digit), then cosine to lr_min."""
        if e < W:
            return 0.01 + 0.99 * e / W
        t = (e - W) / max(1, a.epochs - 1 - W)
        return (a.lr_min + (a.lr - a.lr_min) * 0.5 * (1 + math.cos(math.pi * t))) / a.lr
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    # ---------------------------------------------------------------- training spectra, as the init run drew them
    dims = [100, 200, 500, 1000, 2000]
    target_dim, subset_factor = dims[-1], 10
    u_gen = torch.Generator().manual_seed(seed + 1)
    real_gen = torch.Generator().manual_seed(seed + 2)
    realistic = generate_realistic_matched if ia.get('kappa_match') else generate_realistic

    def spectra_for(dim):
        path = os.path.join(ia['data_dir'], f"train/dtype_{ia['dtype']}/shift_0.0/dim_{dim}_dataset_size_{ia['dataset_size']}_bs_{bs0}.pt")
        if os.path.exists(path):
            return torch.load(path, map_location=device).to(dtype)
        print(f"WARNING: {path} not found; generating new spectra (not the init run's)")
        return generate_linsolve(num_batches=steps_per_epoch, batch_size=bs0, dim=dim, device=device, shift_ratio=0.0, dtype=dtype)

    rows = []
    for dim in dims:
        s = spectra_for(dim)
        nb = s.shape[0]
        s = s.reshape(-1, s.shape[-1])
        s = s[torch.randperm(s.shape[0], device=device)].view(nb, bs0, -1)[: nb // subset_factor]
        kappa = s[..., 0] / s[..., -1]
        print(f"Dimension {dim}: {tuple(s.shape)}, condition numbers {kappa.min().item():.3g} to {kappa.max().item():.3g}, median {kappa.median().item():.3g}")
        n_realistic = int(round(ia.get('realistic_share', 0) * s.shape[0]))
        for _ in range(a.num_copies):
            for bi, batch in enumerate(s):
                if bi >= s.shape[0] - n_realistic:
                    batch = realistic(1, bs0, dim, real_gen, device=device, dtype=dtype)[0]
                dt0 = torch.float32 if ia['dtype'] == 'single' else torch.float64   # the init run's, so the draws match
                torch.randn(dim, ia['sketch_dim'], device=device, dtype=dt0)         # step 1's draws, discarded
                torch.randn(dim, ia['sketch_dim'] * 4, device=device, dtype=dt0)
                torch.rand(bs0, device=device, dtype=dt0)
                torch.rand(bs0, device=device, dtype=dt0)
                scale = scale_factor(batch[:, :1].cpu().double(), a.scale_eps, u_gen).to(device)
                lam = (batch.double() / scale)
                mask = torch.ones_like(lam)
                log_e_ser = log_reference_error(lam, mask, REFERENCE_TERMS)
                log_e_11 = log_reference_error(lam, mask, MATCHED_TERMS)
                n_real = torch.full((bs0, 1), float(dim), device=device, dtype=torch.float64)
                rows.append(torch.cat([pad_to(lam, target_dim), n_real, log_e_ser[:, None], log_e_11[:, None]], dim=1).to(dtype))
    flat = torch.cat(rows)                                          # (spectra, target_dim + 3)
    del rows
    print(f"Training set: {tuple(flat.shape)} spectra (scaled eigenvalues padded to {target_dim}, real dimension, log e_ser, "
          f"log e_11), in batches of {a.bs}")

    # ---------------------------------------------------------------- test set: the init run's (its data_dir), same scaling rule
    test_path = os.path.join(ia['data_dir'], f"eval/dtype_{ia['dtype']}/shift_0.0/dim_{ia['eval_dim']}_dataset_size_80.pt")
    if os.path.exists(test_path):
        test = torch.load(test_path, map_location=device)
    else:
        print(f"WARNING: {test_path} not found; generating a new test set (not the init run's)")
        test = generate_linsolve(num_batches=40, batch_size=32, dim=ia['eval_dim'], device=device, shift_ratio=0.0, dtype=dtype)
    test = test.reshape(-1, ia['eval_dim']).double()
    test_lam = test / scale_factor(test[:, :1].cpu(), a.scale_eps, torch.Generator().manual_seed(12345)).to(device)
    test_mask = torch.ones_like(test_lam)
    test_log_ser = log_reference_error(test_lam, test_mask, REFERENCE_TERMS)
    test_log_11 = log_reference_error(test_lam, test_mask, MATCHED_TERMS)
    n_eval = test_lam.shape[0] // 2
    halves = {'selection': slice(0, n_eval), 'held-out': slice(n_eval, None)}
    takeoff_line = (-(test_log_11 - test_log_ser)[halves['held-out']] / LN10).mean().item()
    print(f"Take-off line (the series s_11 on the held-out half): {takeoff_line:.6f}")
    test_lam, test_mask = test_lam.to(dtype), test_mask.to(dtype)

    def forward(lam, mask):
        _, coeffs, _ = model(lam, model_input=network_input(lam, mode), coeff_only=True, mask=mask)
        return run_exact(lam, coeffs, mask)

    def evaluate():
        model.eval()
        res = {}
        with torch.no_grad():
            for half, sl in halves.items():
                lam, mask = test_lam[sl], test_mask[sl]
                q1, l1, _ = forward(lam, mask)
                log_r = log_rec_error(q1, l1, lam, mask).double() - test_log_ser[sl]
                res[half] = dict(obj=(-log_r / LN10).mean().item(), worse=int((log_r > 0).sum()),
                                 worse_11=int((log_r + test_log_ser[sl] > test_log_11[sl]).sum()), n=lam.shape[0])
        return res

    def report(tag, res, extra=''):
        s, h = res['selection'], res['held-out']
        print(f"{tag} | Digits over s_{REFERENCE_TERMS} (objective): selection {s['obj']:.6f}, held-out {h['obj']:.6f} | worse "
              f"than s_{REFERENCE_TERMS}: {s['worse']}/{s['n']}, {h['worse']}/{h['n']} | worse than s_11: {s['worse_11']}/{s['n']}, "
              f"{h['worse_11']}/{h['n']}{extra}", flush=True)

    def batch_loss(batch):
        lam, n_real, log_e_ser = batch[:, :target_dim], batch[:, target_dim], batch[:, target_dim + 1]
        mask = padding_mask(n_real, target_dim, dtype=batch.dtype)
        q1, l1, _ = forward(lam, mask)
        return compute_logm_loss(q1, l1, lam, mask, log_e_ser, ia['penalty_weight'])

    init_res = evaluate()
    report('Initial evaluation (the init model)', init_res)

    # ---------------------------------------------------------------- Adam phase
    epoch_lrs, plateau, collapsed_flags = [], [], []
    nb = flat.shape[0] // a.bs
    for epoch in range(a.epochs):
        model.train()
        perm = torch.randperm(flat.shape[0], device=flat.device)[: nb * a.bs]
        sums = {'loss': 0.0, 'worse': 0, 'n': 0, 'steps': 0}
        lr_now = scheduler.get_last_lr()[0]
        for step in range(nb):
            batch = flat[perm[step * a.bs:(step + 1) * a.bs]]
            optimizer.zero_grad()
            out = batch_loss(batch)
            out['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            sums['loss'] += out['loss'].item()
            sums['worse'] += int((out['log_r'] > 0).sum())
            sums['n'] += batch.shape[0]
            sums['steps'] += 1
            if step == 0:            # the line report_backbones.py reads the schedule from
                print(f"Training Step {epoch * nb} | Epoch {epoch:4d} | Loss: {out['loss'].item():.6f} | digits over "
                      f"s_{REFERENCE_TERMS} {(-out['log_r'] / LN10).mean().item():.4f} | LR: {lr_now:.6e}")
        res = evaluate()
        s, h = res['selection'], res['held-out']
        # the two lines of train_logm_step2r.py, which report_backbones.py parses
        print(f"Evaluation: Epoch {epoch:4d} | Loss: {sums['loss'] / sums['steps']:.6f} | Digits over s_{REFERENCE_TERMS} "
              f"(objective): {s['obj']:.6f} # worse than s_{REFERENCE_TERMS}: {s['worse']}/{s['n']} | worse than s_11: "
              f"{s['worse_11']}/{s['n']} | training: worse than s_{REFERENCE_TERMS} {sums['worse']}/{sums['n']}")
        print(f"Held-out Evaluation: Epoch {epoch:4d} | Digits over s_{REFERENCE_TERMS} (objective): {h['obj']:.6f} # worse "
              f"than s_{REFERENCE_TERMS}: {h['worse']}/{h['n']} | worse than s_11: {h['worse_11']}/{h['n']}")
        epoch_lrs.append(lr_now)
        if in_plateau(epoch_lrs):
            plateau.append((epoch, res['selection']['obj'], res['held-out']['obj'],
                            {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}))
            collapsed_flags.append(res['held-out']['worse_11'] > ia['collapse_share'] * res['held-out']['n'])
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
    print(f"Plateau: epochs {verdict['first_epoch']} to {verdict['last_epoch']} ({verdict['evaluations']} evaluations; "
          f"the cool-down starts at epoch {verdict['cooldown_first_epoch']}), {verdict['collapses']} collapses | "
          f"median model: epoch {verdict['median_epoch']}, held-out {verdict['median_held_out']:.6f} | "
          f"take-off line {verdict['takeoff_line']}, took off: {verdict['took_off']} | usable: {verdict['usable']}")
    print(f"Fine-tuning gain on the held-out half (digits over s_{REFERENCE_TERMS}): init {init_res['held-out']['obj']:.6f}, "
          f"plateau median model {verdict['median_held_out']:.6f}")
    with open(os.path.join(save_dir, 'plateau.json'), 'w') as f:
        json.dump(dict(verdict, init_held_out=init_res['held-out']['obj'], init_selection=init_res['selection']['obj']), f, indent=2)

    # ---------------------------------------------------------------- optional L-BFGS phase, from the plateau median model
    if a.lbfgs_rounds and verdict['evaluations']:
        model.load_state_dict(plateau[verdict['index']][3])
        g = torch.Generator(device='cpu').manual_seed(seed + 3)
        sample = flat[torch.randperm(flat.shape[0], generator=g)[: a.lbfgs_spectra].to(flat.device)]
        opt = optim.LBFGS(model.parameters(), lr=1, max_iter=a.lbfgs_iters, history_size=50, line_search_fn='strong_wolfe',
                          tolerance_grad=1e-12, tolerance_change=1e-14)

        def closure():
            opt.zero_grad()
            total = torch.zeros((), device=device, dtype=dtype)
            for c in sample.split(a.lbfgs_chunk):
                loss = batch_loss(c)['loss'] * (c.shape[0] / sample.shape[0])
                if torch.isfinite(loss):
                    loss.backward()
                total = total + loss.detach()
            return total

        best = (verdict['median_selection'], -1, {k: v.clone() for k, v in plateau[verdict['index']][3].items()}, None)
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
                best = (res['selection']['obj'], r, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, res)
            stdout_file.flush()
        if best[1] >= 0:
            torch.save(best[2], os.path.join(save_dir, 'lbfgs_model.pth'))
            h = best[3]['held-out']
            ok = h['worse_11'] <= ia['collapse_share'] * h['n'] and h['obj'] > takeoff_line
            print(f"L-BFGS: best round {best[1]} (selection {best[0]:.6f}), held-out {h['obj']:.6f}, worse than s_11 "
                  f"{h['worse_11']}/{h['n']} | usable: {ok}")
        else:
            print("L-BFGS: no round improved the selection half; lbfgs_model.pth not written")


if __name__ == '__main__':
    train_model()
