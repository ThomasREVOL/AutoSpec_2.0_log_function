"""The hand-set 2 x 6 composition (Chebyshev of degree 63) as coefficients of quadratic_step, for QuadraticBackbone's
coeff_base='comp_2x6' (sessions/tasks/2026-11-05_composition_start.md).

The same coefficients as composition_coeffs in phase1_logm/tools/step1/exact_checks.py (check 3: 349.1 under
state_norm exact on Part A's draw), from composition_in_quadratic_step.py: six greedy minimax steps of degree 2,
X_{k+1} = X_k (a + b A X_k), each on the interval that the previous one leaves for the eigenvalues of A X_k.
  - step 1, the first doubling: X1 = a + b A; its product forms A X1 (p1), and p3 = I + (b/a) A = X1 / a;
  - step 2: X2 = X1 (a + b A X1), with X1 read from p3 (scale a);
  - steps 3, 5, 7, 9: A X, which moves X to p2;
  - steps 4, 6, 8, 10: X (a + b A X), with X read from p2.
Ten products, X6 of degree 2^6 - 1 = 63. The polynomial is the one of state_norm 'none' (and 'exact'); under 'rms'
these coefficients are wrong, since they ignore the scale.

The step's formulas are written without the differences u - l and 1 - delta that cancel in float32: on [l, u],
a = 8 (u + l) / s, b = -8 / s, s = u^2 + 6 u l + l^2, and the next interval is [1 - delta, 1 + delta] with
delta = (u - l)^2 / s; on [1 - delta, 1 + delta], a = 4 / (2 - delta^2), b = -2 / (2 - delta^2) and the next delta
is delta^2 / (2 - delta^2). As delta goes to 0 the step goes to Newton-Schulz's (a, b) = (2, -1).
"""
import torch

# logm_model's COEFF_NAMES (repeated to avoid a circular import; src/test/test_logm_composition.py checks they agree)
COEFF_NAMES = ['gamma', 'eta', 'alpha', 'beta', 'c4', 'rho', 'a0', 'a1', 'a2', 'a3', 'b0', 'b2', 'b3']


def first_step(l, u):
    """The first doubling on the eigenvalues [l, u] of A: the best X1 = a + b A (the residual 1 - t (a + b t) is the
    shifted T_2 on [l, u]), and the half-width delta of the interval [1 - delta, 1 + delta] of the eigenvalues of
    A X1. Returns (a, b, delta)."""
    s = u * u + 6 * u * l + l * l
    return 8 * (u + l) / s, -8 / s, (u - l) ** 2 / s


def later_step(delta):
    """A later doubling, X (a + b A X), when the eigenvalues of A X lie in [1 - delta, 1 + delta]: (a, b, the next
    delta)."""
    s = 2 - delta * delta
    return 4 / s, -2 / s, delta * delta / s


def composition_2x6(lmin, lmax, T=10):
    """Coefficients of the 2 x 6 composition for the spectra [lmin, lmax], each of shape (batch, 1): a list of T
    tensors of shape (batch, 13), in lmin's dtype. Any lmax > 0: the composition does not assume lmax = 1."""
    assert T % 2 == 0, "the composition ends on a doubling only for an even number of steps"
    B = lmin.shape[0]

    def K(**kw):
        c = torch.zeros(B, len(COEFF_NAMES), dtype=lmin.dtype, device=lmin.device)
        c[:, COEFF_NAMES.index('c4')] = 1.0
        for name, v in kw.items():
            c[:, COEFF_NAMES.index(name)] = v.reshape(-1) if torch.is_tensor(v) else v
        return c

    a, b, delta = first_step(lmin, lmax)
    out = [K(beta=b, b0=a / b, rho=b / a)]
    sx = a                                     # X1 = a * p3
    for step in range(2, T + 1):
        if step % 2 == 1:
            out.append(K(beta=1.0))            # p1 <- A X, X moves to p2
            continue
        a, b, delta = later_step(delta)
        if step == 2:
            out.append(K(a3=b * sx, b0=a / b))  # X1 in p3, A X1 in p1
        else:
            out.append(K(a2=b, b0=a / b))       # X in p2, A X in p1, both at scale 1
    return out
