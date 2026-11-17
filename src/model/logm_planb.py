"""Plan B models (phase1_logm/results/step2_plan_b.md; tasks sessions/tasks/2026-11-17_network_arms.md and
2026-11-17_stage3.md). New module: nothing here changes logm_model.py or what the step2k runs import.

  CoeffTable          stage 1's coefficient table (phase1_logm/plan_b/table.json, a copy of
                      job_summary/2026-11-16/plan_b/table.json), with no dependence on the evaluation tools, so the
                      cluster can read it: coefficients for lambda_max = 0.5, linear in log10 kappa between the rows of
                      kappa's interval, both from that interval's family (the chosen assignment) or from one family
                      throughout; clamped outside the table.
  spread_first_layer  arm S: every hidden unit of every step reads sigma (log10 kappa - k_j), with the switch points k_j
                      given (evenly spread over the table's range); kappa = lambda_max / lambda_min from the interval
                      input, so the pre-activations do not depend on the scale.
  set_to_broken_line  arm S-table: the output layer that makes each step's network, on top of spread_first_layer, equal
                      to the broken line through given values at the switch points (linear in between, constant
                      outside), exactly.
  DeepBackbone        arm D: each step's network with two hidden layers (TwoHiddenReluMLP).
"""
import json
import math
import os

import torch
import torch.nn as nn

from .logm_model import COEFF_NAMES, NUM_LINEAR, QuadraticBackbone

F64 = torch.float64
TABLE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'phase1_logm', 'plan_b', 'table.json'))
LAM_MAX = 0.5


class CoeffTable:
    """kappa (B,) -> (B, T, 13) float64, as phase1_logm/tools/step2/coeff_table.py's Table."""

    def __init__(self, path=TABLE_PATH, family=None):
        t = json.load(open(path))
        self.families = t['families']
        self.lk = torch.tensor(t['lk'], dtype=F64)
        self.fam = torch.tensor(t['interval_family']) if family is None else \
            torch.full((len(t['lk']) - 1,), t['families'].index(family), dtype=torch.long)
        self.C = torch.stack([torch.tensor(t['C'][f], dtype=F64) for f in t['families']])   # (2, N, T, 13)
        self.switches = t['switches']

    def to(self, device):
        self.lk, self.fam, self.C = self.lk.to(device), self.fam.to(device), self.C.to(device)
        return self

    def __call__(self, kappa):
        lk = torch.log10(torch.as_tensor(kappa, dtype=F64, device=self.lk.device))
        i = (torch.searchsorted(self.lk, lk.contiguous()) - 1).clamp(0, len(self.lk) - 2)
        w = ((lk - self.lk[i]) / (self.lk[i + 1] - self.lk[i])).clamp(0, 1)[:, None, None]
        f = self.fam[i]
        return (1 - w) * self.C[f, i] + w * self.C[f, i + 1]


KNOTS_PATH = os.path.join(os.path.dirname(TABLE_PATH), 'spread_knots.json')


def spread_knots(K=64, lo=0.1, hi=6.2):
    """K switch points evenly spaced in log10 kappa over the table's range, ends included."""
    return torch.linspace(lo, hi, K, dtype=F64)


def load_knots(path=KNOTS_PATH):
    """The switch points of arm S (phase1_logm/plan_b/spread_knots.json, chosen by
    phase1_logm/tools/step2/spread_check.py on the choice pool): (K,) float64, increasing; and the file's record."""
    rec = json.load(open(path))
    return torch.tensor(rec['knots'], dtype=F64), rec


def first_linears(model):
    """Each step's first Linear (the block's mlp[0])."""
    return [mlp.mlp[0] for mlp in model.iterative_mlps]


def spread_first_layer(model, knots, sigma=1.0):
    """Unit j of every step: pre-activation sigma (log10 kappa - k_j), kappa read from the interval input (the block's
    inputs are ln of lambda_max five times, ln of lambda_min five times, then 1): weights +sigma / (5 ln 10) on the five
    lambda_max entries, -sigma / (5 ln 10) on the five lambda_min entries, 0 on the constant, bias -sigma k_j. The unit
    is on for kappa above 10^k_j. Needs as many units as knots."""
    with torch.no_grad():
        for lin in first_linears(model):
            H, D = lin.weight.shape
            assert H == len(knots) and D == 11, 'the spread layer needs %d units and the 11 inputs (got %d, %d)' % (len(knots), H, D)
            w = torch.zeros(H, D, dtype=F64)
            w[:, :5] = sigma / (5 * math.log(10))
            w[:, 5:10] = -sigma / (5 * math.log(10))
            lin.weight.copy_(w.to(lin.weight))
            lin.bias.copy_((-sigma * knots).to(lin.bias))


def set_to_broken_line(model, knots, values, sigma=1.0):
    """values (K, T, 13): each step's 13 outputs at the K knots. Output layer of step t: f(x) = v_0 +
    sum_j d_j relu(x - k_j), d_0 = s_0, d_j = s_j - s_(j-1), d_(K-1) = -s_(K-2), s_j the slope on [k_j, k_(j+1)]; so f
    is the broken line through the values, constant below k_0 and above k_(K-1) (the table's clamps). With
    spread_first_layer's hidden units sigma relu(x - k_j), the weights are d_j / sigma."""
    K = len(knots)
    dk = (knots[1:] - knots[:-1])[:, None, None]
    s = (values[1:] - values[:-1]) / dk                              # (K - 1, T, 13)
    d = torch.zeros_like(values)
    d[0] = s[0]
    d[1:K - 1] = s[1:] - s[:-1]
    d[K - 1] = -s[-1]
    with torch.no_grad():
        for t, mlp in enumerate(model.iterative_mlps):
            out = mlp.mlp[-1]
            out.weight.copy_((d[:, t, :].T / sigma).to(out.weight))     # (13, K)
            out.bias.copy_(values[0, t, :].to(out.bias))


class TwoHiddenReluMLP(nn.Module):
    """Arm D's block (Oleg's suggestion, 17 November): Linear, ReLU, Linear, ReLU, Linear; num_coeffs + 1 outputs as
    TwoLayerReluMLPwithNormHid, with that block's initialization (Kaiming uniform with a = sqrt(5), bias uniform in
    +-1/sqrt(fan_in)). The last Linear is mlp[-1], so QuadraticBackbone's zeroing of the new coefficients applies."""

    def __init__(self, state_dim, hid_dim, hid2, num_coeffs):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(state_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, hid2), nn.ReLU(),
                                 nn.Linear(hid2, num_coeffs + 1))
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                nn.init.uniform_(layer.bias, -1 / math.sqrt(layer.weight.shape[1]), 1 / math.sqrt(layer.weight.shape[1]))

    def forward(self, x):
        return self.mlp(x)


class DeepBackbone(QuadraticBackbone):
    """QuadraticBackbone with arm D's blocks: built as QuadraticBackbone (the same calls, so the same random draws as WK
    up to there), then each step's block replaced by TwoHiddenReluMLP(11, hid_dim, hid2) and the new coefficients' rows
    of its last layer zeroed (the model starts linear, as every step 2 network). A buffer records hid2."""

    def __init__(self, T, hid_dim, hid2, input_dim=5, transition='quadratic', state_norm='exact', input_transform='log', **_):
        super().__init__(T=T, hid_dim=hid_dim, input_dim=input_dim, mlp_block='relu_mlp_norm_hid', transition=transition,
                         state_norm=state_norm, input_transform=input_transform)
        self.iterative_mlps = nn.ModuleList([TwoHiddenReluMLP(self.state_dim, hid_dim, hid2, len(COEFF_NAMES) - 1) for _ in range(T)])
        with torch.no_grad():
            for mlp in self.iterative_mlps:
                mlp.mlp[-1].weight[NUM_LINEAR:].zero_()
                mlp.mlp[-1].bias[NUM_LINEAR:].zero_()
        self.register_buffer('hid2', torch.tensor(float(hid2)))


def interval_input(lam):
    """The interval input of train_logm_step2r.py (lambda_max and lambda_min five times each), for (B, n) eigenvalues
    sorted in decreasing order."""
    x = lam.clone()
    x[:, :5] = lam[:, :1]
    x[:, -5:] = lam[:, -1:]
    return x
