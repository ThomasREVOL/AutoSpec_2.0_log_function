#!/usr/bin/env python
"""Plan B side check (task sessions/tasks/2026-11-16_plan_b.md; results phase1_logm/results/step2_plan_b.md): with the
per-matrix oracle, does depth let the recurrence beat s_1024 below kappa = 1e2? A DIAGNOSTIC (coefficients fitted on each
spectrum's own eigenvalues).

Spectra: Part 1's built sample below kappa = 1e2 (job_summary/2026-11-15/oracle/oracle_built.json; 60 spectra of
kappa_bands.py's set, dimension 1000, kappa 4 to 100), scaled as every built evaluation (lambda / (2 est), u from
Generator 12345).

For T = 10, 15 and 20, the oracle of each spectrum:
  - starts: the trained models with that T, both seeds (T = 10: WK and method 1, Part 1's starts; T = 15: the depth runs of
    job_summary/2026-11-11/s2_T15_w0.3; T = 20: the depth runs s2_T20_w0.3 and WK20);
  - Adam on every start (--adam_steps, as Part 1), the best start per spectrum, then L-BFGS run separately for every
    spectrum (coeff_table.lbfgs_batched: one history and one step per spectrum, evaluated together; --lbfgs_iterations).
    Part 1 used one L-BFGS on the summed objective of 64 spectra, which on the coefficient table (16 November) stopped
    4 to 5 times short of separate runs; T = 10 is therefore refitted here, so the three depths are fitted alike;
  - scored as Part 1: float32 and float64 diagonal errors; worse than s_1024 if the floored error (n delta_f^2) exceeds
    s_1024's.
--device cpu runs it beside a GPU job.

    python phase1_logm/tools/step2/oracle_depth.py [--depths 10 15 20] [--device cpu] [--threads 6]
    python phase1_logm/tools/step2/oracle_depth.py --depths 10 --sample all --part1_in oracle_built_joint.json         --part1_out job_summary/2026-11-15/oracle/oracle_built.json      (the refit of Part 1's whole built sample)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import oracle_coeffs as O  # noqa: E402
import coeff_table as T  # noqa: E402
from condition_number import draw  # noqa: E402
from utils.logm_loss import DELTA_F  # noqa: E402

E, KB = O.E, O.KB
F64, F32 = torch.float64, torch.float32
J = os.path.join(E.ROOT, 'job_summary')
FOLDERS = {15: [os.path.join(J, '2026-11-11', 's2_T15_w0.3')],
           20: [os.path.join(J, '2026-11-11', 's2_T20_w0.3'), os.path.join(J, '2026-11-16', 's2s_WK20')]}


def start_models(depth):
    if depth == 10:
        return O.load_models()
    out = {}
    for folder in FOLDERS[depth]:
        for tag, v in E.load([folder], seeds=[8000, 8100]).items():
            out['%s %s' % (os.path.basename(folder), tag)] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--depths', type=int, nargs='+', default=[10, 15, 20])
    ap.add_argument('--adam_steps', type=int, default=2000)
    ap.add_argument('--adam_lr', type=float, default=3e-3)
    ap.add_argument('--lbfgs_iterations', type=int, default=1000)
    ap.add_argument('--device', default=None, help='cpu to run beside a GPU job')
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--out', default=T.OUT)
    ap.add_argument('--part1_in', default='oracle_built.json', help="Part 1's built records (job_summary/2026-11-15/oracle/)")
    ap.add_argument('--sample', default='below_1e2', choices=['below_1e2', 'all'],
                    help="Part 1's built spectra below kappa = 1e2 (60), or all of Part 1's built sample (366)")
    ap.add_argument('--part1_out', default=None, help="with T = 10: also write the records in oracle_built.json's format here "
                    "(the refit of Part 1's built sample, 17 November), for oracle_report.py")
    a = ap.parse_args()
    if a.device:
        O.device = T.device = torch.device(a.device)
        torch.set_num_threads(a.threads)
    dev = O.device
    p1 = json.load(open(os.path.join(J, '2026-11-15', 'oracle', a.part1_in)))['records']
    p1 = [r for r in p1 if a.sample == 'all' or r['kappa'] < 1e2]
    idx = [r['index'] for r in p1]
    lam_raw = draw(KB.SEED, KB.LARGE, 1000).to(F64)
    lam_s = KB.scaled(lam_raw).to(F64)[idx]
    lam_raw = lam_raw[idx]
    logn = torch.log(lam_raw).norm(dim=1)
    floor = math.log(lam_s.shape[1] * DELTA_F ** 2)
    ser = KB.series_log_e(lam_s, 1024)                     # s_1024's floored log error (kappa_bands' device; one call)
    B = lam_s.shape[0]
    lam = lam_s.to(dev)
    res = {}
    for depth in a.depths:
        t0 = time.time()
        models = start_models(depth)
        if dev.type == 'cpu':
            for v in models.values():
                v[0].to('cpu')
        st = O.starts(models, lam_s)
        tags = list(st)
        C0 = torch.cat([st[t].to(dev) for t in tags])                                  # (S B, depth, 13)
        lamS = lam.repeat(len(tags), 1)
        Ca, va = O.adam(C0, lamS, a.adam_steps, a.adam_lr)
        pick = [min([k * B + i for k in range(len(tags))], key=lambda r: va[r].item()) for i in range(B)]
        t_adam = time.time() - t0
        ones = torch.ones(B, device=dev, dtype=F64)        # lbfgs_batched's objective subtracts 2 log logn: logn = 1
        C, hist = T.lbfgs_batched(Ca[pick], va[pick], lam, ones, a.lbfgs_iterations)
        with torch.no_grad():
            le64 = O.objective(C, lam).cpu()
            le32 = O.objective(C.to(F32), lam.to(F32)).double().cpu()
            starts64 = O.objective(C0, lamS).cpu().view(len(tags), B)
        e32, e64 = torch.exp(0.5 * le32) / logn, torch.exp(0.5 * le64) / logn
        w32 = (torch.maximum(le32, torch.full_like(le32, floor)) > ser).tolist()
        w64 = (torch.maximum(le64, torch.full_like(le64, floor)) > ser).tolist()
        res[depth] = dict(starts=tags, err32=e32.tolist(), err64=e64.tolist(), worse32=w32, worse64=w64,
                          best_start_err64=(torch.exp(0.5 * starts64.min(0).values) / logn).tolist(), seconds=time.time() - t0)
        print('T = %d (%d starts): worse than s_1024 on %d / %d (float32), %d / %d (float64) | median error f32 %.2e, f64 %.2e | '
              'best start %.2e | Adam %.0f s, total %.0f s' % (
                  depth, len(tags), sum(w32), B, sum(w64), B, e32.median().item(), e64.median().item(),
                  float(np.median(res[depth]['best_start_err64'])), t_adam, time.time() - t0), flush=True)
        if depth == 10 and a.part1_out:
            cfg_i = torch.load(O.RD.ISS_CONFIGS)['cfg_i']
            recs = []
            for i, r in enumerate(p1):
                q = json.loads(json.dumps(r))
                q['err32']['oracle'], q['err64']['oracle'] = e32[i].item(), e64[i].item()
                q['worse_than_s1024']['oracle f32'], q['worse_than_s1024']['oracle f64'] = bool(w32[i]), bool(w64[i])
                q['products']['oracle'] = O.RD.products(lam_s[i], lam_raw[i], logn[i].item(), cfg_i, [e32[i].item()])[0][:2]
                q['source'] = 'optimized (one L-BFGS per spectrum; refit of 17 November)'
                h = hist[i]
                q['last_fifth_digits'] = (h[-5] - h[-1]) / (2 * math.log(10)) if len(h) > 5 else float('nan')
                recs.append(q)
            json.dump(dict(args=vars(a), records=recs), open(a.part1_out, 'w'))
            print("wrote %d records in Part 1's format to %s" % (len(recs), a.part1_out), flush=True)
    part1 = dict(err32=[r['err32']['oracle'] for r in p1], worse32=[r['worse_than_s1024']['oracle f32'] for r in p1],
                 worse64=[r['worse_than_s1024']['oracle f64'] for r in p1], WK=[r['WK'] for r in p1])
    print("Part 1 (T = 10, joint L-BFGS): worse than s_1024 on %d / %d (float32), %d (float64) | median error %.2e | WK %.2e" % (
        sum(part1['worse32']), B, sum(part1['worse64']), float(np.median(part1['err32'])), float(np.median(part1['WK']))))
    if 10 in res:
        q = [x / y for x, y in zip(res[10]['err32'], part1['err32'])]
        print('T = 10 refitted / Part 1, per spectrum: median %.2f, range %.2f to %.2f' % (float(np.median(q)), min(q), max(q)))
    json.dump(dict(args=vars(a), indices=idx, kappa=[r['kappa'] for r in p1], series_log_e=ser.tolist(), floor=floor,
                   part1=part1, results={str(k): v for k, v in res.items()}),
              open(os.path.join(a.out, 'oracle_depth_%s_T%s.json' % (a.sample, '-'.join(map(str, a.depths)))), 'w'))


if __name__ == '__main__':
    main()
