import os
import numpy as np
import torch
from scipy import sparse
from scipy import linalg as sla
import scipy.io as sio
from scipy.sparse.linalg import spsolve_triangular


DEFAULT_FACTORS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', 'ichol_factors')
)


def incomplete_cholesky_zero_fill(spA):
    spA = sparse.csr_array(spA)
    n = spA.shape[0]
    lower = sparse.tril(spA, format='csr')

    row_data = []
    for i in range(n):
        start, end = lower.indptr[i], lower.indptr[i + 1]
        cols = lower.indices[start:end]
        vals = lower.data[start:end]
        row_data.append({int(j): float(v) for j, v in zip(cols, vals)})

    L_rows = [dict() for _ in range(n)]
    for i in range(n):
        lower_cols = sorted(j for j in row_data[i] if j < i)
        for j in lower_cols:
            value = row_data[i][j]
            left_row = L_rows[i]
            right_row = L_rows[j]
            if len(left_row) <= len(right_row):
                keys = [k for k in left_row if k < j and k in right_row]
            else:
                keys = [k for k in right_row if k < j and k in left_row]
            for k in keys:
                value -= left_row[k] * right_row[k]

            diag = L_rows[j].get(j)
            if diag is None or diag <= 0:
                raise ValueError(
                    'IChol factorization failed because the intermediate '
                    'factor is not positive definite.')
            L_rows[i][j] = value / diag

        diag_value = row_data[i].get(i, 0.0)
        for k, value in L_rows[i].items():
            if k < i:
                diag_value -= value * value
        if diag_value <= 0:
            raise ValueError(
                'IChol requires an SPD matrix; encountered a non-positive '
                f'pivot at row {i}.')
        L_rows[i][i] = np.sqrt(diag_value)

    indptr = [0]
    indices = []
    data = []
    for row in L_rows:
        cols = sorted(row)
        indices.extend(cols)
        data.extend(row[j] for j in cols)
        indptr.append(len(indices))

    return sparse.csr_array(
        (np.asarray(data, dtype=np.float64),
         np.asarray(indices, dtype=np.int32),
         np.asarray(indptr, dtype=np.int32)),
        shape=spA.shape)


class IChol:

    def __init__(self, A, problem_name=None,
                 factors_dir=DEFAULT_FACTORS_DIR):
        self.device = A.device
        self.output_dtype = A.dtype
        self.factors_dir = factors_dir
        self.problem_name = problem_name
        self.loaded_from_file = None
        self.diagonal_shift = 0.0

        factor_file = self._find_factor_file(problem_name, factors_dir)
        if factor_file is not None:
            self.L = self._load_factor_file(factor_file)
            self.loaded_from_file = factor_file
            return

        A_cpu = A.to('cpu')
        try:
            if A_cpu.layout == torch.sparse_csc:
                n = A_cpu.shape[0]
                spA = sparse.csc_array(
                    (A_cpu.values().numpy(),
                     A_cpu.row_indices().numpy(),
                     A_cpu.ccol_indices().numpy()),
                    shape=(n, n))
                self.L, self.diagonal_shift = self._factorize_sparse(spA)
            elif A_cpu.layout == torch.strided:
                self.L, self.diagonal_shift = self._factorize_dense(
                    A_cpu.numpy())
            else:
                raise NotImplementedError(
                    'A must be either torch.sparse_csc_tensor or torch.tensor')
        except ValueError as exc:
            problem_msg = (
                f' for problem "{self.problem_name}"'
                if self.problem_name is not None else '')
            raise ValueError(
                'Failed to build iChol'
                f'{problem_msg}. No precomputed factor was found in '
                f'{self.factors_dir}, and the online factorization failed. '
                'The matrix may still be SPD, but plain IC(0) broke down even '
                'after adaptive diagonal shifts. '
                f'Original error: {exc}'
            ) from exc

    def _candidate_shifts(self, A_diag_abs_mean):
        scale = max(float(A_diag_abs_mean), 1.0)
        return [0.0] + [scale * s for s in
                        [1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2]]

    def _factorize_sparse(self, spA):
        diag_mean = np.mean(np.abs(spA.diagonal()))
        last_error = None
        identity = sparse.eye(spA.shape[0], format='csc', dtype=np.float64)
        for shift in self._candidate_shifts(diag_mean):
            try:
                shifted = spA if shift == 0.0 else spA + shift * identity
                L = incomplete_cholesky_zero_fill(shifted).toarray()
                return L, float(shift)
            except ValueError as exc:
                last_error = exc
        raise last_error

    def _factorize_dense(self, A_dense):
        diag_mean = np.mean(np.abs(np.diag(A_dense)))
        last_error = None
        identity = np.eye(A_dense.shape[0], dtype=np.float64)
        A_dense = np.asarray(A_dense, dtype=np.float64)
        for shift in self._candidate_shifts(diag_mean):
            try:
                shifted = A_dense if shift == 0.0 else A_dense + shift * identity
                L = np.linalg.cholesky(shifted)
                return L, float(shift)
            except np.linalg.LinAlgError as exc:
                last_error = exc
        raise ValueError(str(last_error))

    def _find_factor_file(self, problem_name, factors_dir):
        if problem_name is None or factors_dir is None:
            return None
        if not os.path.isdir(factors_dir):
            return None

        problem_name = str(problem_name)
        candidates = []
        if '/' in problem_name:
            group, name = problem_name.split('/', 1)
            candidates.extend([
                problem_name.replace('/', '_'),
                name,
                group,
            ])
        else:
            candidates.append(problem_name)

        seen = set()
        for stem in candidates:
            if stem in seen:
                continue
            seen.add(stem)
            path = os.path.join(factors_dir, f'{stem}_iChol.mat')
            if os.path.exists(path):
                return path

        target_names = {f'{stem}_iChol.mat' for stem in seen}
        for entry in os.listdir(factors_dir):
            if entry in target_names:
                return os.path.join(factors_dir, entry)

        return None

    def _load_factor_file(self, factor_file):
        loaded = sio.loadmat(factor_file)
        if 'L' not in loaded:
            raise KeyError(
                f'IChol factor file {factor_file} is missing the "L" matrix.')
        L = loaded['L']
        if sparse.issparse(L):
            return L.tocsr()
        return np.asarray(L, dtype=np.float64)

    def apply(self, r):
        r_np = r.detach().to('cpu').numpy()
        if sparse.issparse(self.L):
            y = spsolve_triangular(self.L, r_np, lower=True)
            z = spsolve_triangular(self.L.T, y, lower=False)
        else:
            y = sla.solve_triangular(
                self.L, r_np, lower=True, check_finite=False)
            z = sla.solve_triangular(
                self.L.T, y, lower=False, check_finite=False)
        return torch.from_numpy(z).to(self.device).to(self.output_dtype)
