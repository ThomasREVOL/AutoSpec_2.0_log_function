import torch
import numpy as np


#-----------------------------------------------------------------------------
# Polynomial preconditioner defined by recurrence coefficients.
#
# The coefficients are assumed to come from the LearningNLA linsolve model
# ahead of time. This class only implements the GNP preconditioner interface:
# initialize with A and coefficients, then call apply(r) to map a vector r
# to the preconditioned vector z.
#
# Expected coefficient layout per iteration:
#   [gamma, eta, alpha, beta]
#
# If normalize_recurrence=True, the internal state is renormalized after each
# recurrence step, which makes the operator nonlinear.
class AutoSpec():

    def __init__(self, A, coeffs, B=None, coeff_dtype=torch.float64,
                 normalize_recurrence=False):
        self.device = A.device
        self.output_dtype = A.dtype
        self.coeff_dtype = coeff_dtype
        self.normalize_recurrence = normalize_recurrence
        self.A = A.to(coeff_dtype)
        self.coeffs = self._prepare_coeffs(coeffs)

        # if B is None it should be an identity, otherwise it should be a linear operator that can be applied to a vector in the same way as A.
        self.B = B

    def _apply_B(self, x):
        if self.B is None:
            return x
        if hasattr(self.B, 'apply'):
            return self.B.apply(x)
        if callable(self.B):
            return self.B(x)
        return self.B @ x

    def _numpy_dtype(self):
        if self.output_dtype == torch.float32:
            return np.float32
        if self.output_dtype == torch.float64:
            return np.float64
        raise TypeError(f'Unsupported AutoSpec output dtype {self.output_dtype}.')

    def _prepare_coeffs(self, coeffs):
        coeffs = torch.as_tensor(coeffs, device=self.device,
                                 dtype=self.coeff_dtype)
        if coeffs.dim() != 2 or coeffs.shape[1] < 4:
            raise ValueError('coeffs must have shape (num_iters, 4) with '
                             'columns [gamma, eta, alpha, beta].')
        return coeffs

    @torch.no_grad()
    def apply(self, r):
        r = r.to(self.device).to(self.coeff_dtype).view(-1)
        precond_r = self._apply_B(r)
        v_p1 = self.A @ precond_r
        v_p2 = r.clone()
        v_p3 = r.clone()

        for coeffs in self.coeffs:
            gamma, eta, alpha, beta = coeffs[0], coeffs[1], coeffs[2], coeffs[3]
            precond_v_p1 = self._apply_B(v_p1)
            new_v_p1 = gamma * v_p3 + eta * v_p2 + alpha * v_p1 + beta * (self.A @ precond_v_p1)
            new_v_p2 = v_p1
            
            if len(coeffs) > 4:
                rho = coeffs[4]
                new_v_p3 = v_p3 + rho * v_p1
            else:
                new_v_p3 = v_p3

            if self.normalize_recurrence:
                v = torch.cat([new_v_p1, new_v_p2, new_v_p3], dim=0)
                v = v / torch.linalg.norm(v).clamp_min(1e-12)
                n = r.numel()
                v_p1 = v[:n]
                v_p2 = v[n:2 * n]
                v_p3 = v[2 * n:]
            else:
                v_p1 = new_v_p1
                v_p2 = new_v_p2
                v_p3 = new_v_p3

        final_precond_v_p1 = self._apply_B(v_p1)
        return final_precond_v_p1.to(self.output_dtype)

    @torch.no_grad()
    def apply_numpy(self, r):
        r = np.asarray(r, dtype=self._numpy_dtype()).reshape(-1)
        r_t = torch.from_numpy(r).to(self.device).to(self.coeff_dtype)
        z = self.apply(r_t)
        return z.detach().cpu().numpy().astype(self._numpy_dtype(), copy=False)

    def as_linear_operator(self):
        from scipy.sparse.linalg import LinearOperator

        n = self.A.shape[0]
        return LinearOperator((n, n), matvec=self.apply_numpy,
                              dtype=self._numpy_dtype())


NNPolynomial = AutoSpec
