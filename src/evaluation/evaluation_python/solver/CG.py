import time
import torch
from tqdm import tqdm
from warnings import warn

# Convention: M \approx inv(A)


#-----------------------------------------------------------------------------
# (Left-)Preconditioned conjugate gradient method for SPD systems.
#
# This solver assumes A is symmetric positive definite. If a
# preconditioner M is supplied, it should also represent an SPD
# operator for standard PCG theory to apply.
#
# Current implementation supports only a single right-hand side.
# If timeout is not None, max_iters is disabled.
class CG():

    def solve(self, A, b, M=None, x0=None, restart=None, max_iters=100,
              timeout=None, rtol=1e-8, progress_bar=True,
              use_autospec=False, check_positive_definite=False,
              cg_restart=1e-6):

        del restart  # kept for API compatibility with GMRES
        has_restarted = False

        if progress_bar:
            if timeout is None:
                pbar = tqdm(total=max_iters, desc='Solve')
                pbar.update()
            else:
                pbar = tqdm(desc='Solve')
                pbar.update()

        if x0 is None:
            x = torch.zeros_like(b)
        else:
            x = x0.clone()

        norm_b = torch.linalg.norm(b)
        hist_abs_res = []
        hist_rel_res = []
        hist_time = []
        tic = time.time()

        r = b - A @ x
        abs_res = torch.linalg.norm(r)
        if norm_b == 0:
            rel_res = torch.tensor(0.0, dtype=abs_res.dtype, device=abs_res.device)
        else:
            rel_res = abs_res / norm_b
        hist_abs_res.append(abs_res.item())
        hist_rel_res.append(rel_res.item())
        hist_time.append(time.time() - tic)

        if rel_res < rtol:
            if progress_bar:
                pbar.close()
            return x, 0, hist_abs_res, hist_rel_res, hist_time

        if M is not None:
            search_vec = M.apply(r)
        else:
            search_vec = r.clone()

        rho = torch.dot(r, search_vec)
        if check_positive_definite and rho <= 0:
            if use_autospec:
                warn('AutoSpec preconditioning produced a non-positive '
                     'residual coupling r^T z. The iterate should not be '
                     'trusted.')
            else:
                warn('CG requires an SPD matrix/preconditioner pair, but the '
                     'initial residual inner product r^T z is not positive.')
            if progress_bar:
                pbar.close()
            return x, 0, hist_abs_res, hist_rel_res, hist_time

        p = search_vec.clone()
        iters = 0

        while 1:
            Ap = A @ p
            curvature = torch.dot(p, Ap)
            if check_positive_definite and curvature <= 0:
                warn('CG requires A to be SPD, but p^T A p is not positive. '
                     'The iterate should not be trusted.')
                break

            alpha = rho / curvature
            x = x + alpha * p
            r = r - alpha * Ap

            abs_res = torch.linalg.norm(r)
            if norm_b == 0:
                rel_res = torch.tensor(0.0, dtype=abs_res.dtype,
                                       device=abs_res.device)
            else:
                rel_res = abs_res / norm_b
            hist_abs_res.append(abs_res.item())
            hist_rel_res.append(rel_res.item())
            hist_time.append(time.time() - tic)
            iters = iters + 1

            if progress_bar:
                pbar.update()

            if (rel_res < rtol) or \
               (timeout is None and iters == max_iters) or \
               (timeout is not None and hist_time[-1] >= timeout):
                break

            if M is not None:
                search_vec = M.apply(r)
            else:
                search_vec = r.clone()

            rho_new = torch.dot(r, search_vec)
            if check_positive_definite and rho_new <= 0:
                if use_autospec:
                    warn(f'AutoSpec preconditioning produced a non-positive '
                         f'residual coupling r^T z = {rho_new.item():.2e} during iteration. The '
                         'iterate should not be trusted.')
                else:
                    warn(f'CG requires an SPD preconditioner, but r^T z is not '
                         f'positive during iteration. The iterate should not be '
                         'trusted.')
                break

            if cg_restart is not None and (not has_restarted) and \
               (rel_res < cg_restart):
                p = search_vec.clone()
                has_restarted = True
            else:
                beta = rho_new / rho
                p = search_vec + beta * p
            rho = rho_new

        if progress_bar:
            pbar.close()

        return x, iters, hist_abs_res, hist_rel_res, hist_time
