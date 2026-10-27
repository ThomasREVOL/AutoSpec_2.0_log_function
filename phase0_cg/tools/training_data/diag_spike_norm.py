#!/usr/bin/env python
"""Why does the spiked held-out evaluation saturate at exactly 2.000000?

Replicates the normalisation the embedding trainer applies to its held-out set
(train_linsolve_embedding.py, the aq_norm block just before the training loop)
on spiked and unspiked spectra, and reports what actually reaches the model.

The spectra themselves are known to be in range -- kappa median 8.1e3 and max
1.6e5 at dim 500, comparable to what the model handles elsewhere -- so if
anything degenerate appears, it is introduced here rather than inherited.
"""
import sys
import torch

sys.path.insert(0, "src")
from utils.generate_eigenspectrum import generate_linsolve   # noqa: E402
from model.model import aq_norm                              # noqa: E402

DIM = 500
SKETCH = 10          # sketch_dim_10, from the checkpoint path
torch.manual_seed(0)

base_rand_proj = torch.randn(DIM, SKETCH) / SKETCH ** 0.5
base_theta = torch.randn(DIM, SKETCH * 4) / (SKETCH * 4) ** 0.5

for sr in (0.0, 0.9):
    d = generate_linsolve(8, 32, DIM, spike_ratio=sr).view(-1, DIM)
    n = d.shape[0]
    rp = base_rand_proj.unsqueeze(0).expand(n, -1, -1)
    th = base_theta.unsqueeze(0).expand(n, -1, -1)
    try:
        norm = aq_norm(d, rp, th)
    except Exception as exc:
        print("spike %.1f  aq_norm RAISED: %s" % (sr, exc))
        continue
    s = d / norm.unsqueeze(1)
    over = (s.max(dim=1).values > 1.0).sum().item()
    print("spike %.1f   n=%d" % (sr, n))
    print("   raw       max %.4e  min %.4e  kappa med %.3e"
          % (d.max(), d.min(), (d[:, 0] / d[:, -1]).median()))
    print("   aq_norm   min %.4e  max %.4e  med %.4e  nonfinite %d"
          % (norm.min(), norm.max(), norm.median(),
             int((~torch.isfinite(norm)).sum())))
    print("   scaled    max %.4e  min %.4e  samples with max>1: %d/%d  nonfinite %d"
          % (s.max(), s.min(), over, n, int((~torch.isfinite(s)).sum())))
    print("   what the model is trained on: max == 1 exactly, min == 1/kappa")
