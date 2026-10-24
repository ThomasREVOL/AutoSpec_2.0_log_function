import numpy as np
import torch


class FittedPolynomial:
    """Direct polynomial preconditioner in a selectable coefficient basis.

    ``A`` is the matrix already divided by the fitting scaling factor. Given a
    first-level preconditioner ``B``, this class applies

        B P(A B) r

    Shifted-Chebyshev coefficients use the three-vector Chebyshev recurrence.
    Canonical coefficients represent sum_j c_j lambda**j and use Horner
    evaluation. Both paths use exactly d applications of A for degree d.
    """

    def __init__(
        self,
        A,
        coefficients,
        basis_lower=None,
        basis_upper=None,
        B=None,
        coeff_dtype=torch.float64,
        basis="shifted_chebyshev",
    ):
        self.device = A.device
        self.output_dtype = A.dtype
        self.coeff_dtype = coeff_dtype
        self.A = A.to(coeff_dtype)
        self.B = B
        self.coefficients = torch.as_tensor(
            coefficients,
            device=self.device,
            dtype=self.coeff_dtype,
        ).reshape(-1)
        if self.coefficients.numel() < 1:
            raise ValueError("At least one direct polynomial coefficient is required.")
        if not torch.isfinite(self.coefficients).all():
            raise ValueError("Direct polynomial coefficients must be finite.")

        if basis not in ("shifted_chebyshev", "canonical"):
            raise ValueError(
                "basis must be 'shifted_chebyshev' or 'canonical'."
            )
        self.basis = basis
        self.basis_lower = (
            None if basis_lower is None else float(basis_lower)
        )
        self.basis_upper = (
            None if basis_upper is None else float(basis_upper)
        )
        if self.basis == "canonical":
            self.operator_scale = None
            self.identity_scale = None
            return

        if (
            self.basis_lower is None
            or self.basis_upper is None
            or not np.isfinite(self.basis_lower)
            or not np.isfinite(self.basis_upper)
            or self.basis_upper <= self.basis_lower
        ):
            raise ValueError("The fitted polynomial basis interval is invalid.")

        width = self.basis_upper - self.basis_lower
        self.operator_scale = 2.0 / width
        self.identity_scale = -(
            self.basis_upper + self.basis_lower
        ) / width

    @property
    def degree(self):
        return int(self.coefficients.numel() - 1)

    def _apply_B(self, vector):
        if self.B is None:
            return vector
        if hasattr(self.B, "apply"):
            return self.B.apply(vector)
        if callable(self.B):
            return self.B(vector)
        return self.B @ vector

    def _apply_mapped_operator(self, vector):
        preconditioned = self._apply_B(vector)
        applied = self.A @ preconditioned
        return (
            self.operator_scale * applied
            + self.identity_scale * vector
        )

    def _numpy_dtype(self):
        if self.output_dtype == torch.float32:
            return np.float32
        if self.output_dtype == torch.float64:
            return np.float64
        raise TypeError(
            f"Unsupported fitted-polynomial output dtype {self.output_dtype}."
        )

    @torch.no_grad()
    def apply(self, r):
        r = r.to(self.device).to(self.coeff_dtype).reshape(-1)
        if self.basis == "canonical":
            polynomial_r = self.coefficients[-1] * r
            for coefficient in reversed(self.coefficients[:-1]):
                polynomial_r = (
                    self.A @ self._apply_B(polynomial_r)
                    + coefficient * r
                )
            return self._apply_B(polynomial_r).to(self.output_dtype)

        t_prev = r
        polynomial_r = self.coefficients[0] * t_prev

        if self.degree >= 1:
            t_curr = self._apply_mapped_operator(r)
            polynomial_r = polynomial_r + self.coefficients[1] * t_curr
            for degree_index in range(2, self.degree + 1):
                t_next = (
                    2.0 * self._apply_mapped_operator(t_curr) - t_prev
                )
                polynomial_r = (
                    polynomial_r
                    + self.coefficients[degree_index] * t_next
                )
                t_prev, t_curr = t_curr, t_next

        return self._apply_B(polynomial_r).to(self.output_dtype)

    @torch.no_grad()
    def apply_numpy(self, r):
        numpy_dtype = self._numpy_dtype()
        r = np.asarray(r, dtype=numpy_dtype).reshape(-1)
        r_tensor = torch.from_numpy(r).to(self.device).to(self.coeff_dtype)
        result = self.apply(r_tensor)
        return (
            result.detach()
            .cpu()
            .numpy()
            .astype(numpy_dtype, copy=False)
        )

    def as_linear_operator(self):
        from scipy.sparse.linalg import LinearOperator

        n = self.A.shape[0]
        return LinearOperator(
            (n, n),
            matvec=self.apply_numpy,
            dtype=self._numpy_dtype(),
        )
