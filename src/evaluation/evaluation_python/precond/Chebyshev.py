import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh


class Chebyshev:

    def __init__(self, A, degree=12, lambda_min=None, lambda_max=None, B=None):
        if degree < 2:
            raise ValueError('Chebyshev preconditioner requires degree >= 2.')

        self.A = A
        self.B = B
        self.device = A.device
        self.output_dtype = A.dtype
        self.degree = int(degree)
        self.num_iters = self.degree - 1   # preserve your convention

        if lambda_min is None or lambda_max is None:
            self.lambda_min, self.lambda_max = self._estimate_spectrum(A)
        else:
            self.lambda_min = float(lambda_min)
            self.lambda_max = float(lambda_max)

        if self.lambda_min <= 0 or self.lambda_max <= self.lambda_min:
            raise ValueError(
                'Chebyshev preconditioning requires an SPD matrix with a '
                'strictly positive spectral interval.'
            )

        self.d = 0.5 * (self.lambda_max + self.lambda_min)   # mid
        self.c = 0.5 * (self.lambda_max - self.lambda_min)   # rad

        # rho recurrence coefficients:
        # rho_0 = delta / theta
        # rho_k = 1 / (2*theta/delta - rho_{k-1})
        #
        # We store enough entries so that apply() can use rhos[k] and rhos[k+1]
        # in 0-based Python indexing corresponding to MATLAB rhos(k), rhos(k+1).
        self.rhos = self._build_rhos(self.d, self.c, self.num_iters)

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

    def _estimate_spectrum(self, A):
        A_cpu = A.to('cpu')

        if A_cpu.layout == torch.sparse_csc:
            n = A_cpu.shape[0]
            spA = sparse.csc_array(
                (A_cpu.values().numpy(),
                 A_cpu.row_indices().numpy(),
                 A_cpu.ccol_indices().numpy()),
                shape=(n, n))
            lambda_max = float(
                eigsh(spA, k=1, which='LA', return_eigenvectors=False)[0]
            )
            lambda_min = float(
                eigsh(spA, k=1, which='SA', return_eigenvectors=False)[0]
            )
            return lambda_min, lambda_max

        if A_cpu.layout == torch.strided:
            eigvals = np.linalg.eigvalsh(A_cpu.numpy())
            return float(eigvals[0]), float(eigvals[-1])

        raise NotImplementedError(
            'A must be either torch.sparse_csc_tensor or torch.tensor'
        )

    def _build_rhos(self, mid, rad, num_iters):
        """
        Build rho coefficients for the recurrence.

        MATLAB recurrence uses:
            x_old = r / theta
            x     = (2*rhos(1)/delta) * (2*r - A(x_old))
            for k = 2:cheb_deg
                ...
                x = rhos(k+1) * (2*(theta/delta)*x - rhos(k)*x_old + z)

        So we need rhos[0], ..., rhos[num_iters].
        """
        if rad <= 0 or mid <= rad:
            raise ValueError('Invalid spectral interval for Chebyshev recurrence.')

        gamma = 2.0 * mid / rad

        rhos = [rad / mid]   # this is rho_0 in 0-based indexing
        for _ in range(num_iters):
            rho_next = 1.0 / (gamma - rhos[-1])
            rhos.append(rho_next)

        return rhos

    @torch.no_grad()
    def apply(self, r):
        r = r.to(self.device).to(self.output_dtype).view(-1)

        # Preserve your convention:
        # num_iters = degree - 1
        if self.num_iters == 0:
            return self._apply_B(r / self.d)

        theta = self.d
        delta = self.c
        rhos = self.rhos

        # MATLAB:
        # x_old = r/theta;
        x_old = r / theta

        # MATLAB:
        # x = (2*rhos(1)/delta)*(2*r - A(x_old));
        #
        # Note: since x_old = r/theta, A(x_old) = A(r/theta).
        # This matches the intended recurrence.
        # Bergamaschi & Martinez Algorithm 2, line 3: this step uses rho_1, not
        # rho_0. With rho_0 the recurrence produces a small perturbation of the
        # Chebyshev polynomial rather than the polynomial itself -- 2e-3 off the
        # closed form (3.2), which costs about 3% of kappa(AP) at degree 11.
        x = (2.0 * rhos[1] / delta) * (2.0 * r - self._apply_AB(x_old))


        # MATLAB:
        # for k = 2:cheb_deg
        #     z = (2/delta)*(r-A(x));
        #     r_hat = rhos(k+1)*(2*(theta/delta)*x - rhos(k)*x_old + z);
        #     x_old = x; x = r_hat;
        # end
        #
        # If cheb_deg = num_iters, then MATLAB k=2,...,num_iters
        # corresponds to Python k=1,...,num_iters-1 in 0-based form.
        for k in range(1, self.num_iters):
            z = (2.0 / delta) * (r - self._apply_AB(x))
            x_new = rhos[k + 1] * (
                2.0 * (theta / delta) * x
                - rhos[k] * x_old
                + z
            )
            x_old = x
            x = x_new

        return self._apply_B(x)

    @torch.no_grad()
    def apply_numpy(self, r):
        if self.output_dtype == torch.float32:
            np_dtype = np.float32
        elif self.output_dtype == torch.float64:
            np_dtype = np.float64
        else:
            raise TypeError(
                f'Unsupported Chebyshev output dtype {self.output_dtype}.'
            )

        r = np.asarray(r, dtype=np_dtype).reshape(-1)
        r_t = torch.from_numpy(r).to(self.device).to(self.output_dtype)
        z = self.apply(r_t)
        return z.detach().cpu().numpy().astype(np_dtype, copy=False)

    def as_linear_operator(self):
        n = self.A.shape[0]
        if self.output_dtype == torch.float32:
            dtype = np.float32
        elif self.output_dtype == torch.float64:
            dtype = np.float64
        else:
            raise TypeError(
                f'Unsupported Chebyshev output dtype {self.output_dtype}.'
            )
        return LinearOperator((n, n), matvec=self.apply_numpy, dtype=dtype)

# import numpy as np
# import torch
# from scipy import sparse
# from scipy.sparse.linalg import LinearOperator, eigsh


# #-----------------------------------------------------------------------------
# # Chebyshev polynomial preconditioner for SPD systems.
# #
# # The `degree` argument follows the user's convention in run_suitesparse_evaluation: a degree
# # of 11 corresponds to 10 Chebyshev iterations.
# class Chebyshev():

#     def __init__(self, A, degree=11, lambda_min=None, lambda_max=None):
#         if degree < 2:
#             raise ValueError('Chebyshev preconditioner requires degree >= 2.')

#         self.A = A
#         self.device = A.device
#         self.output_dtype = A.dtype
#         self.degree = int(degree)
#         self.num_iters = self.degree - 1
#         if lambda_min is None or lambda_max is None:
#             self.lambda_min, self.lambda_max = self._estimate_spectrum(A)
#         else:
#             self.lambda_min = float(lambda_min)
#             self.lambda_max = float(lambda_max)

#         if self.lambda_min <= 0 or self.lambda_max <= self.lambda_min:
#             raise ValueError(
#                 'Chebyshev preconditioning requires an SPD matrix with a '
#                 'strictly positive spectral interval.')

#         self.d = 0.5 * (self.lambda_max + self.lambda_min)
#         self.c = 0.5 * (self.lambda_max - self.lambda_min)

#     def _estimate_spectrum(self, A):
#         A_cpu = A.to('cpu')

#         if A_cpu.layout == torch.sparse_csc:
#             n = A_cpu.shape[0]
#             spA = sparse.csc_array(
#                 (A_cpu.values().numpy(),
#                  A_cpu.row_indices().numpy(),
#                  A_cpu.ccol_indices().numpy()),
#                 shape=(n, n))
#             lambda_max = float(
#                 eigsh(spA, k=1, which='LA', return_eigenvectors=False)[0])
#             lambda_min = float(
#                 eigsh(spA, k=1, which='SA', return_eigenvectors=False)[0])
#             return lambda_min, lambda_max

#         if A_cpu.layout == torch.strided:
#             eigvals = np.linalg.eigvalsh(A_cpu.numpy())
#             return float(eigvals[0]), float(eigvals[-1])

#         raise NotImplementedError(
#             'A must be either torch.sparse_csc_tensor or torch.tensor')

#     @torch.no_grad()
#     def apply(self, r):
#         r = r.to(self.device).to(self.output_dtype).view(-1)
#         x = torch.zeros_like(r)
#         p = torch.zeros_like(r)
#         alpha = 0.0

#         for k in range(self.num_iters):
#             residual = r - self.A @ x
#             if k == 0:
#                 alpha = 1.0 / self.d
#                 beta = 0.0
#             else:
#                 beta = (self.c * alpha / 2.0) ** 2
#                 alpha = 1.0 / (self.d - beta)

#             p = alpha * residual + beta * p
#             x = x + p

#         return x

#     @torch.no_grad()
#     def apply_numpy(self, r):
#         if self.output_dtype == torch.float32:
#             np_dtype = np.float32
#         elif self.output_dtype == torch.float64:
#             np_dtype = np.float64
#         else:
#             raise TypeError(
#                 f'Unsupported Chebyshev output dtype {self.output_dtype}.')

#         r = np.asarray(r, dtype=np_dtype).reshape(-1)
#         r_t = torch.from_numpy(r).to(self.device).to(self.output_dtype)
#         z = self.apply(r_t)
#         return z.detach().cpu().numpy().astype(np_dtype, copy=False)

#     def as_linear_operator(self):
#         n = self.A.shape[0]
#         if self.output_dtype == torch.float32:
#             dtype = np.float32
#         elif self.output_dtype == torch.float64:
#             dtype = np.float64
#         else:
#             raise TypeError(
#                 f'Unsupported Chebyshev output dtype {self.output_dtype}.')
#         return LinearOperator((n, n), matvec=self.apply_numpy, dtype=dtype)
