"""Two more spectral inputs for step 2, beside the moments of logm_moments.py (Thomas, 11 November: the two input methods
kept for later, run overnight; phase1_logm/results/step2_feature_inputs.md).

Both reuse MomentBackbone: only the K extra numbers change (its `moments` method is overridden), so the network, its
initialisation and the trainer's calls are the same as for arms C1 and C2.

  QuantileBackbone  the log-spectrum quantiles: log lambda at the levels (j + 1/2) / K, j = 0..K-1, over the real
                    eigenvalues (the padding of pad_to excluded with the mask). At inference these would come from a
                    spectral density estimate (stochastic Lanczos quadrature or the kernel polynomial method), with
                    matrix-vector products only.
  RitzBackbone      the Ritz values of K Lanczos steps from a Gaussian start vector: log of the K eigenvalues of the
                    tridiagonal matrix, descending. On a diagonal matrix with a Gaussian vector this is exactly what
                    K matrix-vector products with A give at inference (A's eigenbasis turns a Gaussian vector into a
                    Gaussian vector). In training a fresh start vector per spectrum (its own CPU generator, so torch's
                    global random stream is untouched); in eval mode the same generator seed every call, so the
                    evaluation is deterministic.

The trainer is src/train_logm_step2f.py.
"""
import torch

from .logm_moments import MomentBackbone


class QuantileBackbone(MomentBackbone):
    feature_name = 'quantiles'

    def moments(self, lam, mask=None):
        K = self.n_moments
        x = torch.log(lam.double().clamp_min(torch.finfo(lam.dtype).tiny))
        if mask is not None:
            x = x.masked_fill(mask == 0, float('nan'))
        q = torch.arange(K, device=lam.device, dtype=torch.float64).add_(0.5).div_(K)
        return torch.nanquantile(x, q, dim=1).T.to(lam.dtype)          # (batch, K), ascending


class RitzBackbone(MomentBackbone):
    feature_name = 'ritz'
    TRAIN_SEED, EVAL_SEED = 20261111, 12345

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._train_gen = torch.Generator().manual_seed(self.TRAIN_SEED)

    def moments(self, lam, mask=None):
        K = self.n_moments
        gen = self._train_gen if self.training else torch.Generator().manual_seed(self.EVAL_SEED)
        x = lam.double()
        m = torch.ones_like(x) if mask is None else mask.double()
        v = torch.randn(x.shape, generator=gen, dtype=torch.float64).to(x.device) * m
        v = v / v.norm(dim=1, keepdim=True)
        v_prev = torch.zeros_like(v)
        beta = torch.zeros(x.shape[0], device=x.device, dtype=torch.float64)
        alphas, betas = [], []
        for j in range(K):
            w = x * v
            alpha = (v * w).sum(dim=1)
            w = w - alpha[:, None] * v - beta[:, None] * v_prev
            alphas.append(alpha)
            if j < K - 1:
                beta = w.norm(dim=1).clamp_min(1e-300)
                betas.append(beta)
                v_prev, v = v, w / beta[:, None]
        Tm = torch.diag_embed(torch.stack(alphas, dim=1))
        if K > 1:
            b = torch.stack(betas, dim=1)
            Tm = Tm + torch.diag_embed(b, offset=1) + torch.diag_embed(b, offset=-1)
        ritz = torch.linalg.eigvalsh(Tm).flip(1)                         # descending
        return torch.log(ritz.clamp_min(torch.finfo(lam.dtype).tiny)).to(lam.dtype)


FEATURES = {'moments': MomentBackbone, 'quantiles': QuantileBackbone, 'ritz': RitzBackbone}
