import torch
import torch.nn as nn

from .model import mlp_block_dict

# Coefficients of one step (phase1_logm/DESIGN_T57.md, section 2): 0 to 5 as in LinsolveBackbone,
# then the weights of the product's two factors, L on (I, p1, p2, p3) and R on (I, p2, p3).
COEFF_NAMES = ['gamma', 'eta', 'alpha', 'beta', 'c4', 'rho', 'a0', 'a1', 'a2', 'a3', 'b0', 'b2', 'b3']
NUM_LINEAR = 6


def unpack(coeffs):
    """Name the columns of one step's coefficients, shape (batch, 13), each kept as (batch, 1)."""
    return {name: coeffs[:, i:i + 1] for i, name in enumerate(COEFF_NAMES)}


def quadratic_step(A, p1, p2, p3, k, one, mul):
    """One step of the recurrence. On eigenvalues, A and the blocks are (batch, n) vectors, one is 1
    and mul the entrywise product; on a dense matrix they are n x n matrices, one is I and mul the
    matrix product. mul is called once: it is the step's only matrix product."""
    L = k['beta'] * A + k['a0'] * one + k['a1'] * p1 + k['a2'] * p2 + k['a3'] * p3
    R = p1 + k['b0'] * one + k['b2'] * p2 + k['b3'] * p3
    new_p1 = (k['gamma'] * p3 + k['eta'] * p2 + k['alpha'] * p1 + mul(L, R)) / (torch.abs(k['c4']) + 1e-8)
    return new_p1, p1, p3 + k['rho'] * p1


def state_scale(p1, p2, p3, state_norm, mask=None):
    """The number the state is divided by after each step. 'l2': the 2-norm of the whole state, as
    in LinsolveBackbone. 'rms': the root mean square over the real eigenvalues (mask 1), which on a
    dense matrix is sqrt((|p1|_F^2 + |p2|_F^2 + |p3|_F^2) / 3n)."""
    sq = p1 ** 2 + p2 ** 2 + p3 ** 2
    if state_norm == 'l2':
        return torch.sqrt(sq.sum(dim=1, keepdim=True))
    if mask is None:
        mask = torch.ones_like(sq)
    n = mask.sum(dim=1, keepdim=True)
    return torch.sqrt((sq * mask).sum(dim=1, keepdim=True) / (3 * n)).clamp_min(1e-30)


def run_recurrence(A, coeffs_list, state_norm='rms', normalize=True, mask=None):
    """Run the recurrence on a batch of eigenvalue vectors A, shape (batch, n), from the state
    (A, 1, 1). Returns P, the last p1, and the list of every step's p1."""
    p1, p2, p3 = A, torch.ones_like(A), torch.ones_like(A)
    all_X = []
    for coeffs in coeffs_list:
        p1, p2, p3 = quadratic_step(A, p1, p2, p3, unpack(coeffs), 1.0, torch.mul)
        if normalize and state_norm != 'none':
            s = state_scale(p1, p2, p3, state_norm, mask)
            p1, p2, p3 = p1 / s, p2 / s, p3 / s
        all_X.append(p1)
    return p1, all_X


class QuadraticBackbone(nn.Module):
    def __init__(self, T, hid_dim=64, input_dim=5, mlp_block='relu_mlp_norm', transition='quadratic', state_norm='rms'):
        """
        LinsolveBackbone's recurrence plus one rank-one product per step (phase1_logm/DESIGN_T57.md).
        One coefficient network per step. transition='linear' fixes the seven new coefficients at
        zero, which gives LinsolveBackbone's step.
        """
        super(QuadraticBackbone, self).__init__()
        assert mlp_block in ('relu_mlp_norm', 'linear_norm'), "the block must output num_coeffs + 1 values"
        assert transition in ('quadratic', 'linear')
        assert state_norm in ('rms', 'l2', 'none')
        self.T = T
        self.input_dim = input_dim
        self.transition = transition
        self.state_norm = state_norm
        self.state_dim = input_dim * 2 + 1
        self.iterative_mlps = nn.ModuleList([mlp_block_dict[mlp_block](self.state_dim, hid_dim, len(COEFF_NAMES) - 1) for _ in range(T)])
        # the new coefficients start at zero, so the model starts as a linear one
        with torch.no_grad():
            for mlp in self.iterative_mlps:
                mlp.mlp[-1].weight[NUM_LINEAR:].zero_()
                mlp.mlp[-1].bias[NUM_LINEAR:].zero_()

    def forward(self, A, model_input=None, coeff_only=False, actual_iters=None, normalize=True, mask=None):
        """
        Args as in LinsolveBackbone.forward, plus:
            mask: (batch, n), 1 on the real eigenvalues and 0 on the padding; None when there is no padding.
        """
        num_iters = actual_iters if actual_iters is not None else self.T
        input_x = model_input if model_input is not None else A
        ones = torch.ones(A.shape[0], 1, device=A.device, dtype=A.dtype)
        input = torch.cat([input_x[:, :self.input_dim], input_x[:, -self.input_dim:], ones], dim=1)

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
