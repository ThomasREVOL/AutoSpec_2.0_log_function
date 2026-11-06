import torch
import torch.nn as nn

from .model import mlp_block_dict
from .logm_composition import composition_2x6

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


def exact_step(A, q, logs, k, one, mul):
    """quadratic_step without rescaling, on blocks kept as p_i = q_i exp(l_i) so that nothing overflows.
    The step's terms are put on the scale exp(m), m = max(0, l_1, l_2, l_3), where every factor exp(l_i - m)
    and exp(-m) is at most 1 (A and one are not rescaled): L = L_true / exp(m), R = R_true / exp(m), and the
    new p1 is (lin + L R) exp(2m) / |c4|. On eigenvalues the l_i are (batch, 1); on a dense matrix, scalars.
    mul is called once. Returns the new blocks and their log scales, before the blocks are rescaled."""
    (q1, q2, q3), (l1, l2, l3) = q, logs
    m = torch.clamp(torch.maximum(torch.maximum(l1, l2), l3), min=0)
    w0, w1, w2, w3 = torch.exp(-m), torch.exp(l1 - m), torch.exp(l2 - m), torch.exp(l3 - m)
    # the per-spectrum factors are multiplied together first, so that each block is multiplied once
    L = (w0 * k['beta']) * A + (w0 * k['a0']) * one + (w1 * k['a1']) * q1 + (w2 * k['a2']) * q2 + (w3 * k['a3']) * q3
    R = w1 * q1 + (w0 * k['b0']) * one + (w2 * k['b2']) * q2 + (w3 * k['b3']) * q3
    lin = (w0 * w1 * k['alpha']) * q1 + (w0 * w2 * k['eta']) * q2 + (w0 * w3 * k['gamma']) * q3
    h = torch.maximum(l1, l3)
    new_q3 = torch.exp(l3 - h) * q3 + (k['rho'] * torch.exp(l1 - h)) * q1
    return (lin + mul(L, R), q1, new_q3), (2 * m - torch.log(torch.abs(k['c4']) + 1e-8), l1, h)


def rescale_blocks(q, logs, rms):
    """Divide each block by its own root mean square, rms(block), and add its log to the block's scale: the
    values q_i change, the blocks p_i = q_i exp(l_i) do not."""
    r = [rms(x) for x in q]
    return tuple(x / s for x, s in zip(q, r)), tuple(l + torch.log(s) for l, s in zip(logs, r))


def block_rms(x, mask=None):
    """The root mean square of one block over the real eigenvalues (mask 1), shape (batch, 1)."""
    if mask is None:
        sq = (x ** 2).mean(dim=1, keepdim=True)
    else:
        sq = (x ** 2 * mask).sum(dim=1, keepdim=True) / mask.sum(dim=1, keepdim=True)
    return torch.sqrt(sq.clamp_min(torch.finfo(x.dtype).tiny))


def run_exact(A, coeffs_list, mask=None):
    """The recurrence with state_norm='exact': the P of state_norm='none', which the coefficients alone
    decide, computed as P = q1 exp(l1) with every block divided by its own rms after each step (exact_step,
    rescale_blocks), which changes only rounding. Returns q1 and l1 after the last step, and every step's q1."""
    q = (A, torch.ones_like(A), torch.ones_like(A))
    logs = (torch.zeros_like(A[:, :1]),) * 3
    all_q = []
    for coeffs in coeffs_list:
        q, logs = exact_step(A, q, logs, unpack(coeffs), 1.0, torch.mul)
        q, logs = rescale_blocks(q, logs, lambda x: block_rms(x, mask))
        all_q.append(q[0])
    return q[0], logs[0], all_q


def run_recurrence(A, coeffs_list, state_norm='rms', normalize=True, mask=None):
    """Run the recurrence on a batch of eigenvalue vectors A, shape (batch, n), from the state
    (A, 1, 1). Returns P, the last p1, and the list of every step's p1. With state_norm='exact', P is
    state_norm='none''s P divided by a positive number per spectrum (run_exact), whatever normalize."""
    if state_norm == 'exact':
        P, _, all_X = run_exact(A, coeffs_list, mask)
        return P, all_X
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
    def __init__(self, T, hid_dim=64, input_dim=5, mlp_block='relu_mlp_norm', transition='quadratic', state_norm='rms',
                 coeff_base='none', input_transform='none'):
        """
        LinsolveBackbone's recurrence plus one rank-one product per step (phase1_logm/DESIGN_T57.md).
        One coefficient network per step. transition='linear' fixes the seven new coefficients at
        zero, which gives LinsolveBackbone's step. state_norm='exact' gives the polynomial of 'none'
        without its overflow (run_exact).
        coeff_base='comp_2x6': each step's coefficients are the hand-set 2 x 6 composition's for the
        input's lambda_min and lambda_max (logm_composition.py) plus the network's output, whose last
        layer starts at zero, so the model starts as the composition. input_transform='log': the
        network reads the logs of the 10 input eigenvalues (the 1 is kept). An option that is on is
        also a buffer of the state dict, so that a checkpoint says how to rebuild its model.
        """
        super(QuadraticBackbone, self).__init__()
        assert mlp_block in ('relu_mlp_norm', 'relu_mlp_norm_hid', 'linear_norm'), "the block must output num_coeffs + 1 values"
        assert transition in ('quadratic', 'linear')
        assert state_norm in ('rms', 'l2', 'none', 'exact')
        assert coeff_base in ('none', 'comp_2x6') and input_transform in ('none', 'log')
        assert coeff_base == 'none' or (transition == 'quadratic' and state_norm in ('exact', 'none') and T % 2 == 0), \
            "the composition needs the quadratic step, the unrescaled polynomial (exact or none) and an even T"
        self.T = T
        self.input_dim = input_dim
        self.transition = transition
        self.state_norm = state_norm
        self.coeff_base = coeff_base
        self.input_transform = input_transform
        self.state_dim = input_dim * 2 + 1
        self.iterative_mlps = nn.ModuleList([mlp_block_dict[mlp_block](self.state_dim, hid_dim, len(COEFF_NAMES) - 1) for _ in range(T)])
        # the new coefficients start at zero, so the model starts as a linear one; with a base, every
        # coefficient does, so the model starts as the base
        first = 0 if coeff_base != 'none' else NUM_LINEAR
        with torch.no_grad():
            for mlp in self.iterative_mlps:
                mlp.mlp[-1].weight[first:].zero_()
                mlp.mlp[-1].bias[first:].zero_()
        for option, value in (('coeff_base', coeff_base), ('input_transform', input_transform)):
            if value != 'none':
                self.register_buffer(f'{option}_{value}', torch.ones(()))

    def forward(self, A, model_input=None, coeff_only=False, actual_iters=None, normalize=True, mask=None):
        """
        Args as in LinsolveBackbone.forward, plus:
            mask: (batch, n), 1 on the real eigenvalues and 0 on the padding; None when there is no padding.
        """
        num_iters = actual_iters if actual_iters is not None else self.T
        input_x = model_input if model_input is not None else A
        ones = torch.ones(A.shape[0], 1, device=A.device, dtype=A.dtype)
        x10 = torch.cat([input_x[:, :self.input_dim], input_x[:, -self.input_dim:]], dim=1)
        if self.input_transform == 'log':
            input = torch.cat([torch.log(x10.clamp_min(torch.finfo(x10.dtype).tiny)), ones], dim=1)
        else:
            input = torch.cat([x10, ones], dim=1)
        if self.coeff_base == 'comp_2x6':
            # from the input's extreme eigenvalues, computed in float64
            lo, hi = x10.min(dim=1, keepdim=True).values, x10.max(dim=1, keepdim=True).values
            base = [c.to(A.dtype) for c in composition_2x6(lo.double(), hi.double(), self.T)]

        coeffs_list = []
        for t in range(num_iters):
            coeffs = self.iterative_mlps[t](input)
            if self.coeff_base != 'none':
                coeffs = coeffs + base[t]
            if self.transition == 'linear':
                coeffs = torch.cat([coeffs[:, :NUM_LINEAR], torch.zeros_like(coeffs[:, NUM_LINEAR:])], dim=1)
            coeffs_list.append(coeffs)
        if coeff_only:
            return None, coeffs_list, None

        P, all_X = run_recurrence(A, coeffs_list, self.state_norm, normalize, mask)
        return P, coeffs_list, torch.stack(all_X)
