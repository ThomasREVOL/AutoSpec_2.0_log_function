"""Per-step Ritz values (arm P of phase1_logm/results/step2_next_inputs.md; Oleg, 12 November: "at each iteration you
could enrich the spectral probe with few additional Ritz values of the state matrix at that iteration").

Step t's coefficient network reads
    [log of the 10 extremes (as model_input gives them), log of the K Ritz values of A,
     the K Ritz values of the main block q1 after step t - 1, its log scale l1, 1].
- q1 is the current approximation X = q1 exp(l1) of the exact state (state_norm 'exact'), divided by its own rms, so
  its values are O(1) and may be of either sign: they are fed as they are, not as logs. At step 0, q1 = A.
- The Ritz values come from K Lanczos steps from one Gaussian start vector, the same for A and for every step of a
  forward pass. In training, a fresh vector per spectrum from the model's own generator (torch's global random stream
  is untouched); in eval mode, a fixed one.
- The A part is arm R's input, so P against R isolates the per-step refresh.
- At inference on a dense matrix this costs K matrix-vector products with A and K with each step's X, about
  K (T + 1) n^2 operations, against T n^3 for the products. On a diagonal matrix with a Gaussian vector it is exactly
  what this module computes (A's eigenbasis turns a Gaussian vector into a Gaussian vector).

The features are computed without gradient: the network learns to react to the state, but the effect of a step's
coefficients on later features is not differentiated through (Lanczos and eigvalsh would make the gradient fragile).
To get them, the forward pass runs the exact recurrence once on the eigenvalues; the trainer's run_exact then runs it
again with gradient, with the same coefficients and the same result.

The constructor takes MomentBackbone's arguments (n_moments = K), so train_logm_step2r.py builds it in its place.
"""
import torch
import torch.nn as nn

from .logm_model import COEFF_NAMES, NUM_LINEAR, QuadraticBackbone, block_rms, exact_step, rescale_blocks, unpack
from .model import mlp_block_dict


def lanczos_ritz(x, v0, K):
    """The K Ritz values, descending, of diag(x) from the start vector v0 (zero on the padding). x, v0: (batch, n)."""
    x = x.double()
    v = v0 / v0.norm(dim=1, keepdim=True)
    v_prev = torch.zeros_like(v)
    beta = torch.zeros(x.shape[0], device=x.device, dtype=torch.float64)
    alphas, betas = [], []
    for j in range(K):
        w = x * v
        alpha = (v * w).sum(dim=1)
        w = w - alpha[:, None] * v - beta[:, None] * v_prev
        alphas.append(alpha)
        if j < K - 1:
            beta = w.norm(dim=1).clamp_min(1e-300)
            betas.append(beta)
            v_prev, v = v, w / beta[:, None]
    Tm = torch.diag_embed(torch.stack(alphas, dim=1))
    if K > 1:
        b = torch.stack(betas, dim=1)
        Tm = Tm + torch.diag_embed(b, offset=1) + torch.diag_embed(b, offset=-1)
    Tm = torch.nan_to_num(Tm, nan=0.0, posinf=0.0, neginf=0.0)       # a breakdown (beta about 0) gives no NaN
    return torch.linalg.eigvalsh(Tm).flip(1)


class PerStepRitzBackbone(QuadraticBackbone):
    feature_name = 'perstep_ritz'
    TRAIN_SEED, EVAL_SEED = 20261112, 12345

    def __init__(self, T, n_moments=8, hid_dim=64, input_dim=5, mlp_block='relu_mlp_norm', transition='quadratic',
                 state_norm='exact', input_transform='log'):
        super().__init__(T, hid_dim=hid_dim, input_dim=input_dim, mlp_block=mlp_block, transition=transition,
                         state_norm=state_norm, coeff_base='none', input_transform=input_transform)
        assert input_transform == 'log' and state_norm == 'exact', 'built for the log input and the exact state'
        self.n_moments = K = n_moments
        self.state_dim = input_dim * 2 + K + K + 1 + 1
        self.iterative_mlps = nn.ModuleList([mlp_block_dict[mlp_block](self.state_dim, hid_dim, len(COEFF_NAMES) - 1)
                                             for _ in range(T)])
        with torch.no_grad():
            for mlp in self.iterative_mlps:
                mlp.mlp[-1].weight[NUM_LINEAR:].zero_()
                mlp.mlp[-1].bias[NUM_LINEAR:].zero_()
        self.register_buffer('perstep_ritz_%d' % K, torch.ones(()))
        self._train_gen = torch.Generator().manual_seed(self.TRAIN_SEED)

    def _probe(self, lam, mask):
        gen = self._train_gen if self.training else torch.Generator().manual_seed(self.EVAL_SEED)
        v = torch.randn(lam.shape, generator=gen, dtype=torch.float64).to(lam.device)
        return v if mask is None else v * mask.double()

    def forward(self, A, model_input=None, coeff_only=False, actual_iters=None, normalize=True, mask=None):
        assert coeff_only, 'PerStepRitzBackbone gives the coefficients; run_exact runs the recurrence'
        num_iters = actual_iters if actual_iters is not None else self.T
        input_x = model_input if model_input is not None else A
        tiny = torch.finfo(A.dtype).tiny
        x10 = torch.cat([input_x[:, :self.input_dim], input_x[:, -self.input_dim:]], dim=1)
        ones = torch.ones(A.shape[0], 1, device=A.device, dtype=A.dtype)
        v0 = self._probe(A, mask)
        with torch.no_grad():
            ritz_A = torch.log(lanczos_ritz(A, v0, self.n_moments).clamp_min(tiny)).to(A.dtype)
        base = torch.cat([torch.log(x10.clamp_min(tiny)), ritz_A], dim=1)
        q = (A.detach(), torch.ones_like(A), torch.ones_like(A))
        logs = (torch.zeros_like(A[:, :1]),) * 3
        coeffs_list = []
        for t in range(num_iters):
            with torch.no_grad():
                feat = torch.cat([lanczos_ritz(q[0], v0, self.n_moments).to(A.dtype), logs[0]], dim=1)
            coeffs = self.iterative_mlps[t](torch.cat([base, feat, ones], dim=1))
            if self.transition == 'linear':
                coeffs = torch.cat([coeffs[:, :NUM_LINEAR], torch.zeros_like(coeffs[:, NUM_LINEAR:])], dim=1)
            coeffs_list.append(coeffs)
            with torch.no_grad():
                q, logs = exact_step(A.detach(), q, logs, unpack(coeffs.detach()), 1.0, torch.mul)
                q, logs = rescale_blocks(q, logs, lambda x: block_rms(x, mask))
        return None, coeffs_list, None
