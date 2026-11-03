"""Usage, from the repository root: python phase1_logm/tools/step1/composition_in_quadratic_step.py

Can AutoSpec's quadratic step express the optimal Chebyshev composition for the inverse?

Hand-set coefficients in quadratic_step (src/model/logm_model.py): two steps per doubling (one computes
A X, the next X (a I + b A X)), X kept in p2 or p3. 10 steps -> X6, degree 63. Compared with
chebyshev_iteration at degree 63. Three versions: no rescaling; rms rescaling with the same coefficients;
rms rescaling with coefficients corrected by the true scale s (which the network cannot see).
"""
import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
from utils.generate_eigenspectrum import generate_linsolve
from utils.cheb_utils import chebyshev_iteration
from model.logm_model import quadratic_step, state_scale

torch.manual_seed(0)
lam = generate_linsolve(num_batches=40, batch_size=32, dim=1000, shift_ratio=0.0, dtype=torch.float64).view(-1, 1000)[640:]
lam = lam / lam.max(1, keepdim=True).values
log_neu = 10 * torch.log(1 - lam.min(1).values / lam.max(1).values)

def score(P):
    pa = P * lam
    pa = pa / pa.abs().max(1, keepdim=True).values
    res = (1 - pa).abs().max(1).values
    return (torch.log(res) / log_neu).mean().item(), res.mean().item()

def opt_step(l, u):
    """Best x -> x (a + b t x) on the interval [l, u] of t = lambda x: shifted T_2."""
    c0, c1 = (u + l) / (u - l), 2 / (u - l)
    D = 2 * c0 ** 2 - 1
    a, b = 4 * c0 * c1 / D, -2 * c1 ** 2 / D
    delta = 1 / D
    return a, b, 1 - delta, 1 + delta

Z = torch.zeros(lam.shape[0], 1, dtype=torch.float64)
def K(**kw):
    k = {n: Z.clone() for n in ('beta', 'a0', 'a1', 'a2', 'a3', 'b0', 'b2', 'b3', 'gamma', 'eta', 'alpha', 'rho')}
    k['c4'] = Z + 1.0
    for n, v in kw.items():
        k[n] = v if torch.is_tensor(v) else Z + v
    return k

def run(norm, correct):
    l, u = lam.min(1, keepdim=True).values, lam.max(1, keepdim=True).values
    p1, p2, p3 = lam, torch.ones_like(lam), torch.ones_like(lam)
    sx = Z + 1.0   # scale carried by the block that holds X (x_true = block * sx)
    sax = Z + 1.0  # scale carried by the block that holds A X
    for step in range(1, 11):
        if step == 1:
            a, b, l, u = opt_step(l, u)                     # X1 = a + b A
            k = K(beta=b, b0=a / b, rho=b / a)              # p1 <- A X1, p3 <- I + (b/a) A = X1 / a
            p1, p2, p3 = quadratic_step(lam, p1, p2, p3, k, 1.0, torch.mul)
            sx, sax = a + 0 * Z, Z + 1.0
        elif step % 2 == 1:                                 # p1 <- A X, X moves to p2
            p1, p2, p3 = quadratic_step(lam, p1, p2, p3, K(beta=1.0), 1.0, torch.mul)
            sax = sx.clone()
        else:                                               # p1 <- X (a + b A X)
            a, b, l, u = opt_step(l, u)
            # x_true = blockX * sx, ax_true = p1 * sax; want a x + b x (ax) = sx*(a*blockX + b*sax*blockX*p1)
            coef = b * sax * sx
            if step == 2:
                k = K(a3=coef, b0=a / (b * sax))            # X held in p3
            else:
                k = K(a2=coef, b0=a / (b * sax))            # X held in p2
            p1, p2, p3 = quadratic_step(lam, p1, p2, p3, k, 1.0, torch.mul)
            sx = Z + 1.0
        if norm:
            s = state_scale(p1, p2, p3, 'rms')
            p1, p2, p3 = p1 / s, p2 / s, p3 / s
            if correct:
                sx, sax = sx * s, sax * s
    return p1

print("Chebyshev degree 63, chebyshev_iteration: score %.1f, residual %.4f" % score(chebyshev_iteration(lam, 63)))
print("Our quadratic step, hand-set, no rescaling:    score %.1f, residual %.4f" % score(run(False, False)))
print("Our quadratic step, hand-set, rms, scale known: score %.1f, residual %.4f" % score(run(True, True)))
print("Our quadratic step, hand-set, rms, scale ignored: score %.1f, residual %.4f" % score(run(True, False)))
