import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh


#-----------------------------------------------------------------------------
# Truncated Neumann inverse polynomial.
class Neumann:

    def __init__(self, A, degree=1, lambda_max=None, omega=1.0, B=None):
        if degree < 1:
            raise ValueError('Neumann preconditioner requires degree >= 1.')
        if omega <= 0.0:
            raise ValueError('Neumann damping factor omega must be positive.')

        self.A = A
        self.B = B
        self.device = A.device
        self.output_dtype = A.dtype
        self.degree = int(degree)
        self.omega = float(omega)

        if lambda_max is None:
            lambda_max = self._estimate_lambda_max(A)
        self.lambda_max = float(lambda_max)
        if self.lambda_max <= 0.0:
            raise ValueError('Neumann scaling requires lambda_max > 0.')

        self.beta = self.lambda_max / self.omega

    def _apply_B(self, x):
        if self.B is None:
            return x
        if hasattr(self.B, 'apply'):
            return self.B.apply(x)
        if callable(self.B):
            return self.B(x)
        return self.B @ x

    def _apply_AB(self, x):
        return self.A @ self._apply_B(x)

    def _estimate_lambda_max(self, A):
        A_cpu = A.to('cpu')

        if A_cpu.layout == torch.sparse_csc:
            n = A_cpu.shape[0]
            spA = sparse.csc_array(
                (A_cpu.values().numpy(),
                 A_cpu.row_indices().numpy(),
                 A_cpu.ccol_indices().numpy()),
                shape=(n, n))
            return float(
                eigsh(spA, k=1, which='LA', return_eigenvectors=False)[0]
            )

        if A_cpu.layout == torch.strided:
            eigvals = np.linalg.eigvalsh(A_cpu.numpy())
            return float(eigvals[-1])

        raise NotImplementedError(
            'A must be either torch.sparse_csc_tensor or torch.tensor'
        )

    def _numpy_dtype(self):
        if self.output_dtype == torch.float32:
            return np.float32
        if self.output_dtype == torch.float64:
            return np.float64
        raise TypeError(f'Unsupported Neumann output dtype {self.output_dtype}.')

    @torch.no_grad()
    def apply(self, r):
        r = r.to(self.device).to(self.output_dtype).view(-1)

        term = r / self.beta
        solution = term.clone()
        for _ in range(self.degree):
            term = term - self._apply_AB(term) / self.beta
            solution = solution + term

        return self._apply_B(solution)

    @torch.no_grad()
    def apply_numpy(self, r):
        r = np.asarray(r, dtype=self._numpy_dtype()).reshape(-1)
        r_t = torch.from_numpy(r).to(self.device).to(self.output_dtype)
        z = self.apply(r_t)
        return z.detach().cpu().numpy().astype(
            self._numpy_dtype(), copy=False)

    def as_linear_operator(self):
        n = self.A.shape[0]
        return LinearOperator((n, n), matvec=self.apply_numpy,
                              dtype=self._numpy_dtype())
