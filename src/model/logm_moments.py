"""QuadraticBackbone whose coefficient networks also read spectral moments (arms C1 and C2 of
sessions/tasks/2026-11-11_realistic_training.md; Thomas, 11 November).

The input of each step's network is [log of the 5 largest and 5 smallest eigenvalues, log m_1, ..., log m_K, 1], with
m_k = tr(A^k) / n of the scaled matrix (the mean of lambda^k over the real eigenvalues, mask-aware). At inference m_k can
be estimated from A alone by Hutchinson's estimator (z^T A^k z, k matrix-vector products per probe), so the input stays
available without the spectrum (Oleg's condition). In training and evaluation they are computed from the eigenvalues.

A new file, so src/model/logm_model.py is unchanged: the subclass rebuilds the step networks with K more inputs, and the
same initialisation rule (the seven new coefficients start at zero). The extra construction consumes torch's global
random stream, so a run with moments is not paired with a run without (different starting network and batch order).
Only the log input transform and coeff_base 'none' are supported.
"""
import torch
import torch.nn as nn

from .logm_model import COEFF_NAMES, NUM_LINEAR, QuadraticBackbone, run_recurrence
from .model import mlp_block_dict


class MomentBackbone(QuadraticBackbone):
    def __init__(self, T, n_moments=4, hid_dim=64, input_dim=5, mlp_block='relu_mlp_norm', transition='quadratic',
                 state_norm='exact', input_transform='log'):
        super().__init__(T, hid_dim=hid_dim, input_dim=input_dim, mlp_block=mlp_block, transition=transition,
                         state_norm=state_norm, coeff_base='none', input_transform=input_transform)
        assert input_transform == 'log', 'the moment input is built for the log input'
        self.n_moments = n_moments
        self.state_dim = input_dim * 2 + 1 + n_moments
        self.iterative_mlps = nn.ModuleList([mlp_block_dict[mlp_block](self.state_dim, hid_dim, len(COEFF_NAMES) - 1)
                                             for _ in range(T)])
        with torch.no_grad():
            for mlp in self.iterative_mlps:
                mlp.mlp[-1].weight[NUM_LINEAR:].zero_()
                mlp.mlp[-1].bias[NUM_LINEAR:].zero_()
        self.register_buffer('moments_%d' % n_moments, torch.ones(()))

    def moments(self, lam, mask=None):
        """log(tr(A^k) / n), k = 1..K, from the eigenvalues (mask: 1 on the real ones). Shape (batch, K)."""
        m = torch.ones_like(lam) if mask is None else mask
        n = m.sum(dim=1, keepdim=True)
        x = lam.clamp_min(torch.finfo(lam.dtype).tiny)
        out = [torch.log(((x ** k) * m).sum(dim=1, keepdim=True) / n) for k in range(1, self.n_moments + 1)]
        return torch.cat(out, dim=1)

    def forward(self, A, model_input=None, coeff_only=False, actual_iters=None, normalize=True, mask=None, moments=None):
        """As QuadraticBackbone.forward. The moments come from `moments` (batch, K) if given (inference, for example
        Hutchinson estimates), otherwise from A taken as the spectrum, with mask."""
        num_iters = actual_iters if actual_iters is not None else self.T
        input_x = model_input if model_input is not None else A
        ones = torch.ones(A.shape[0], 1, device=A.device, dtype=A.dtype)
        x10 = torch.cat([input_x[:, :self.input_dim], input_x[:, -self.input_dim:]], dim=1)
        mom = moments if moments is not None else self.moments(A, mask)
        input = torch.cat([torch.log(x10.clamp_min(torch.finfo(x10.dtype).tiny)), mom.to(A.dtype), ones], dim=1)
        coeffs_list = []
        for t in range(num_iters):
            coeffs = self.iterative_mlps[t](input)
            if self.transition == 'linear':
                coeffs = torch.cat([coeffs[:, :NUM_LINEAR], torch.zeros_like(coeffs[:, NUM_LINEAR:])], dim=1)
            coeffs_list.append(coeffs)
        if coeff_only:
            return None, coeffs_list, None
        P, all_X = run_recurrence(A, coeffs_list, self.state_norm, normalize, mask)
        return P, coeffs_list, torch.stack(all_X)
