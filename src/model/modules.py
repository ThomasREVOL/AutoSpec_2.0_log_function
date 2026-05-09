import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import os
import sys
import argparse
import math
from typing import Optional, Tuple, Sequence, Union

def extend_tensor_rows_nonuniform(vals: torch.Tensor, errors: torch.Tensor, dim2: int, k: int = 10, ori_vals: torch.Tensor = None) -> torch.Tensor:
    batch_size, dim = vals.shape
    # assert dim2 > dim * 2, "dim2 must be > dim * 2"
    assert k < dim, "k must be less than the number of columns in vals"

    extra_count = dim2 - dim
    val_rows = []
    error_rows = []
    ori_val_rows = []
    for i in range(batch_size):
        val_row, error_row = vals[i], errors[i]
        val_cand, error_cand = val_row[k:], error_row[k:]
        # generate random sampling weights
        weights = torch.rand(len(val_cand))
        indices = torch.multinomial(weights, num_samples=extra_count, replacement=True)
        
        vals_sampled, errors_sampled = val_cand[indices], error_cand[indices]
        vals_extended, errors_extended = torch.cat([val_row, vals_sampled]), torch.cat([error_row, errors_sampled])

        vals_extended, sorted_indices = torch.sort(vals_extended, descending=True)
        errors_extended = errors_extended[sorted_indices]

        val_rows.append(vals_extended)
        error_rows.append(errors_extended)

        if ori_vals:
            ori_vals_sampled = ori_vals[i, k:][indices]
            ori_vals_extended = torch.cat([ori_vals[i], ori_vals_sampled])
            ori_vals_extended = ori_vals_extended[sorted_indices]
            ori_val_rows.append(ori_vals_extended)

    if ori_vals:
        return torch.stack(val_rows), torch.stack(error_rows), torch.stack(ori_val_rows)

    return torch.stack(val_rows), torch.stack(error_rows)

class LearnableEmbedding(nn.Module):
    """
    Computes two scalars (a, b) from the whole input sample and applies (x-a)/b.
    Works for any input shape (N, *), keeps the same shape on output.
    """
    def __init__(self, in_features, eps=1e-5, width_mult=2, bound=1.0):
        super().__init__()
        
        self.bound = bound
        self.in_dim = (in_features - 1) // 2

        self.ln_1 = nn.LayerNorm(self.in_dim, eps=eps)
        self.ln_2 = nn.LayerNorm(self.in_dim, eps=eps)

        self.net_1 = nn.Sequential(
            nn.Linear(self.in_dim, self.in_dim * width_mult),
            nn.GELU(),
            nn.Linear(self.in_dim * width_mult, self.in_dim)
        )
        self.net_2 = nn.Sequential(
            nn.Linear(self.in_dim, self.in_dim * width_mult),
            nn.GELU(),
            nn.Linear(self.in_dim * width_mult, self.in_dim)
        )

        self.init_modules()

    def init_modules(self):
        # Make LayerNorm an identity transform at init
        nn.init.ones_(self.ln_1.weight)
        nn.init.zeros_(self.ln_1.bias)
        nn.init.ones_(self.ln_2.weight)
        nn.init.zeros_(self.ln_2.bias)

        # For each MLP branch: reasonable init for the first Linear,
        # and ZERO init for the last Linear so the residual starts at 0.
        for net in (self.net_1, self.net_2):
            first, _, last = net[0], net[1], net[2]

            # Good default for first layer
            nn.init.kaiming_uniform_(first.weight, a=math.sqrt(5))
            if first.bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(first.weight)
                bound = 1 / math.sqrt(fan_in)
                nn.init.uniform_(first.bias, -bound, bound)

            # Zero-init last layer -> h == 0 at start => tanh(h) == 0
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, x):
        assert x.dim() >= 2, "Input tensor must have at least 2 dimensions (N, D, ...)"
        x_1 = x[:, :self.in_dim].clone()
        x_2 = x[:, self.in_dim: 2 * self.in_dim].clone()
        x_3 = x[:, 2 * self.in_dim:].clone()

        h_1 = self.net_1(self.ln_1(x_1))
        h_2 = self.net_2(self.ln_2(x_2))

        # OUT-OF-PLACE residual adds (avoid +=)
        out_1 = x_1 + torch.tanh(h_1) * self.bound
        out_2 = x_2 + torch.tanh(h_2) * self.bound

        return torch.cat([out_1, out_2, x_3], dim=-1)

class LearnableNormalize(nn.Module):
    """
    Computes two scalars (a, b) from the whole input sample and applies (x-a)/b.
    Works for any input shape (N, *), keeps the same shape on output.
    """
    def __init__(self, in_features, eps=1e-12):
        super().__init__()
        # simple MLP to emit two numbers
        self.in_dim = (in_features - 1) // 2
                       
        self.net = nn.Sequential(
            nn.Linear(self.in_dim * 4, self.in_dim * 4),
            nn.ReLU(),
            nn.Linear(self.in_dim * 4, 4)          # -> (a , b_raw)
        )

        # self.net_1 = nn.Sequential(
        #     nn.Linear(self.in_dim, self.in_dim),
        #     nn.ReLU(),
        #     nn.Linear(self.in_dim, 2)          # -> (a , b_raw)
        # )
        # self.net_2 = nn.Sequential(
        #     nn.Linear(self.in_dim, self.in_dim),
        #     nn.ReLU(),
        #     nn.Linear(self.in_dim, 2)          # -> (a , b_raw)
        # )

        self.eps = eps
        self._init_identity()

    def forward(self, x):
        # x = torch.log(x + self.eps)
        N = x.size(0)
        # flatten everything except batch: (N, D)
        flat_1, flat_2 = x[:, :self.in_dim], x[:, self.in_dim: 2 * self.in_dim]

        # processing
        mu_1, s_1 = torch.mean(flat_1, dim=1, keepdim=True), torch.std(flat_1, dim=1, keepdim=True)  # (N, 1)
        z_1 = (flat_1 - mu_1) / (s_1 + self.eps)
        max_1 = torch.max(flat_1, dim=1, keepdim=True)[0]
        scale_1 = max_1 / ((max_1 - mu_1) / s_1 + self.eps)
        r_1 = z_1 * scale_1

        k_2    = torch.mean(flat_2, dim=-1, keepdim=True).clamp_min(self.eps)   # (B,1)
        u_2    = torch.log1p(flat_2 / k_2)                                 # (B,dB)
        mean_u = torch.mean(u_2, dim=-1, keepdim=True)
        std_u  = torch.std(u_2, dim=-1, unbiased=False, keepdim=True).clamp_min(self.eps)
        z_2    = (u_2 - mean_u) / std_u

        min_b, _ = torch.min(flat_2, dim=-1, keepdim=True)                 # (B,1)
        u_at_min = torch.log1p(min_b / k_2)                           # (B,1)
        z_at_min = (u_at_min - mean_u) / std_u                        # (B,1)
        scale_b  = min_b / (z_at_min + self.eps)                           # (B,1)
        m_2      = z_2 * scale_b

        input = torch.cat([z_1, r_1, z_2, m_2], dim=-1)
        a1, b1_raw, a2, b2_raw = self.net(input).unbind(-1)          # each shape (N,)

        b1 = F.softplus(b1_raw) + self.eps
        b2 = F.softplus(b2_raw) + self.eps

        # reshape to broadcast over all remaining dims
        shape = (N,) + (1,)*(x.dim()-1)               # (N,1) or (N,1,1,1,...)
        a1 = a1.view(shape)
        b1 = b1.view(shape)
        a2 = a2.view(shape)
        b2 = b2.view(shape)

        x_dim = (x.shape[-1] - 1) // 2
        x_1, x_2, x_3 = x[:, :x_dim], x[:, x_dim: 2 * x_dim], x[:, 2 * x_dim:]
        x_1 = (x_1 - a1) / b1
        x_2 = (x_2 - a2) / b2

        output = torch.concat((x_1, x_2, x_3), dim=-1)
        assert output.shape == x.shape, f"Output shape {output.shape} does not match input shape {x.shape}"

        return output

    def _init_identity(self):
        for net in [self.net]:
        # for net in [self.net_1, self.net_2]:
            final = net[-1]  # Linear(..., out_features=4)

            # Make outputs independent of input
            nn.init.zeros_(final.weight)

            # We want b = softplus(b_raw) + eps = 1  =>  softplus(b_raw) = 1 - eps
            # => b_raw = log(exp(1 - eps) - 1) = softplus^{-1}(1 - eps)
            with torch.no_grad():
                device = final.bias.device
                dtype = final.bias.dtype
                target = torch.tensor(1.0 - self.eps, device=device, dtype=dtype)
                # guard against numerical issues if eps≈0
                target = torch.clamp(target, min=torch.finfo(dtype).tiny)
                b_raw = torch.log(torch.expm1(target))  # softplus^{-1}(target)

                final.bias.zero_()          # a1=0, a2=0
                final.bias[1] = b_raw       # b1_raw

class LearnableSelector(nn.Module):
    """
    Computes two scalars (a, b) from the whole input sample and applies (x-a)/b.
    Works for any input shape (N, *), keeps the same shape on output.
    """
    def __init__(self, in_features, out_dim=5, eps=1e-5, width_mult=2, bound=1.0):
        super().__init__()
        
        self.bound = bound
        self.in_dim = in_features
        self.out_dim = out_dim

        self.net = nn.Sequential(
            nn.Linear(self.in_dim, self.out_dim),
            nn.GELU(),
            nn.Linear(self.out_dim, self.in_dim)
        )
        self.init_modules()

    def init_modules(self):
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                if layer.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
                    bound = 1 / math.sqrt(fan_in)
                    nn.init.uniform_(layer.bias, -bound, bound)

    def forward(self, x): # x has shape (batch, in_features)
        h = F.relu(self.net(x))  # (batch, in_dim)
        scores = torch.softmax(h, dim=-1)  # (batch, out_dim)
        # get top out_dim indices
        topk_scores, topk_indices = torch.topk(scores, self.out_dim, dim=-1)
        batch_indices = torch.arange(x.size(0)).unsqueeze(1)
        out = x[batch_indices, topk_indices]  # (batch, out_dim)
        return out

class _TriBands(nn.Module):
    """Trainable tridiagonal bands (d, u, l) for one n×n block."""
    def __init__(self, n, symmetric=False, nonneg=False, init_identity=True, device=None, dtype=None, add_dense=False, add_low_rank=False, rank=4):
        super().__init__()
        self.n = n
        self.dense_dim = 20
        self.symmetric = symmetric
        self.nonneg = nonneg
        self.add_low_rank = add_low_rank
        self.rank = rank

        self._d = nn.Parameter(torch.empty(n, device=device, dtype=dtype))
        self._u = nn.Parameter(torch.empty(n-1, device=device, dtype=dtype))
        if symmetric:
            self._l = None
        else:
            self._l = nn.Parameter(torch.empty(n-1, device=device, dtype=dtype))
        self.dense = nn.Parameter(torch.empty(self.dense_dim, self.dense_dim, device=device, dtype=dtype)) if add_dense else None
        if add_low_rank:
            self.l_a = nn.Parameter(torch.empty(n, rank, device=device, dtype=dtype))
            self.l_b = nn.Parameter(torch.empty(n, rank, device=device, dtype=dtype))
        else:
            self.l_a = None
            self.l_b = None

        self.reset_parameters(init_identity)

    def reset_parameters(self, init_identity=True):
        with torch.no_grad():
            if init_identity:
                self._d.fill_(1.0)
                g = 1.0 / (self.n ** 0.5)
                self._u.uniform_(-g, g)
                if self._l is not None:
                    self._l.uniform_(-g, g)
            else:
                std = (2.0 / self.n) ** 0.5
                self._d.normal_(0.0, std)
                self._u.normal_(0.0, std)
                if self._l is not None:
                    self._l.normal_(0.0, std)

            if self.dense is not None:
                std = (2.0 / self.dense_dim) ** 0.5
                self.dense.normal_(0.0, std)

            if self.add_low_rank:
                std = (2.0 / self.rank) ** 0.5
                self.l_a.normal_(0.0, std)
                self.l_b.normal_(0.0, std)

    @property
    def d(self): return F.softplus(self._d) if self.nonneg else self._d
    @property
    def u(self): return F.softplus(self._u) if self.nonneg else self._u
    @property
    def l(self):
        if self.symmetric: return self.u
        return F.softplus(self._l) if (self.nonneg and self._l is not None) else self._l

    def materialize(self):
        n = self.n
        W = torch.diag(self.d)
        if n > 1:
            W = W + torch.diag(self.u, 1)
            W = W + torch.diag(self.l, -1)
        if self.dense is not None:
            W[-self.dense_dim:, -self.dense_dim:].add_(self.dense)
        if self.add_low_rank:
            W.add_(self.l_a @ self.l_b.transpose(-1, -2))
        return W

class SelectedLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.selector = nn.Sequential(
            nn.Linear(in_features, in_features // 2),
            nn.ReLU(),
            nn.Linear(in_features // 2, in_features),
        )

    def forward(self, x):
        eigs, res = x[:, :self.in_features], x[:, self.in_features:]
        scores = torch.softmax(self.selector(x), dim=-1)
        output = x * scores
        return output

class Block2x2TridiagonalLinear(nn.Module):
    """
    y = x @ W^T with W = [[A, B],[C, D]], each of A,B,C,D is n×n tridiagonal.
    Stores only bands for each block; builds dense W in forward and does standard matmul.

    Args:
      n: block size (so in==out==2n)
      bias: add 2n bias vector
      symmetric: bool or 4-tuple of bools for (A,B,C,D)
      nonneg:    bool or 4-tuple of bools for (A,B,C,D)
      init_identity_blocks: if True, initialize A≈I, others small around 0
    """
    def __init__(self, n: int,
                 bias: bool = False,
                 symmetric: Union[bool, Sequence[bool]] = False,
                 nonneg:    Union[bool, Sequence[bool]] = False,
                 init_identity_blocks: bool = False,
                 device=None, dtype=None):
        super().__init__()
        self.n = n

        def as_tuple(x):
            if isinstance(x, (list, tuple)):
                assert len(x) == 4
                return tuple(bool(v) for v in x)
            return (bool(x),)*4

        sym = as_tuple(symmetric)
        nnz = as_tuple(nonneg)

        # A, B, C, D
        self.blocks = nn.ModuleList([
            _TriBands(n, symmetric=sym[i], nonneg=nnz[i],
                      init_identity=(init_identity_blocks and i==0),
                      device=device, dtype=dtype, add_dense=True, add_low_rank=True)
            for i in range(4)
        ])
        self.bias = nn.Parameter(torch.zeros(2*n, device=device, dtype=dtype)) if bias else None

    def _materialize_blocks(self):
        A = self.blocks[0].materialize()
        B = self.blocks[1].materialize()
        C = self.blocks[2].materialize()
        D = self.blocks[3].materialize()
        return A, B, C, D

    def materialize_weight(self):
        """Dense 2n×2n W for inspection/export (detached)."""
        A, B, C, D = self._materialize_blocks()
        top = torch.cat([A, B], dim=1)
        bot = torch.cat([C, D], dim=1)
        W = torch.cat([top, bot], dim=0)
        return W

    def forward(self, x):
        """
        x: (..., 2n) -> y: (..., 2n)
        Standard dense matmul using materialized W.
        """
        two_n = 2*self.n
        assert x.shape[-1] == two_n, f"Expected last dim {two_n}, got {x.shape[-1]}"
        W = self.materialize_weight()                    # 2n×2n
        y = x.matmul(W.transpose(-1, -2))                # like nn.Linear(2n -> 2n)
        if self.bias is not None:
            y = y + self.bias
        return y

    def to_linear(self):
        """Snapshot as a vanilla nn.Linear (useful for export/JIT)."""
        two_n = 2*self.n
        lin = nn.Linear(two_n, two_n, bias=self.bias is not None,
                        device=self.bias.device if self.bias is not None else self.blocks[0].d.device,
                        dtype=self.blocks[0].d.dtype)
        with torch.no_grad():
            lin.weight.copy_(self.materialize_weight())
            if self.bias is not None:
                lin.bias.copy_(self.bias)
        return lin
    
class KPlusLLinear(nn.Module):
    def __init__(self, in_features, k=10):
        super().__init__()
        self.in_dim = in_features * 2
        self.k = k
        self.net = nn.Linear(self.in_dim, self.k + 4, bias=False)

        self.init_modules()

    def init_modules(self):
        layer = self.net
        nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
        if layer.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(layer.bias, -bound, bound)

    def forward(self, x):
        return self.net(x)
    
class KPlusL2Linear(nn.Module):
    def __init__(self, in_features, k=10):
        super().__init__()
        self.in_dim = 2 * (2 * k + 4)
        self.k = k
        # self.net_1 = nn.Linear(self.in_dim, 1, bias=False)
        self.net_1 = nn.Linear(self.in_dim, k, bias=False)
        self.net_2 = nn.Linear(self.in_dim, 4, bias=False)

        self.init_modules()

    def init_modules(self):
        for layer in [self.net_1, self.net_2]:
            nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
            if layer.bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
                bound = 1 / math.sqrt(fan_in)
                nn.init.uniform_(layer.bias, -bound, bound)

    def forward(self, x):
        if x.shape[-1] != self.in_dim:
            half_dim = x.shape[-1] // 2
            x_1, x_2 = x[:, :half_dim], x[:, half_dim:]
            input_l = torch.concat([x_1[:, : self.k], x_1[:, -(self.k + 4):]], dim=-1)
            input_r = torch.concat([x_2[:, : self.k], x_2[:, -(self.k + 4):]], dim=-1)
            input = torch.concat([input_l, input_r], dim=-1)
        else:
            input = x
        assert input.shape[-1] == self.in_dim, f"Input shape {input.shape} does not match expected {self.in_dim}"
        return torch.concat((self.net_1(input), self.net_2(input)), dim=-1)
    
class SlidingWindowAttention(nn.Module):
    def __init__(self, in_features, window_size=10, stride=10, model_dim=8):
        super().__init__()
        self.in_dim = in_features * 2
        self.model_dim = model_dim
        self.window_size = window_size
        self.stride = stride
        self.w_q_1 = nn.Parameter(torch.empty(self.window_size, self.model_dim))
        self.w_q_2 = nn.Parameter(torch.empty(self.window_size, self.model_dim))
        self.w_k_1 = nn.Parameter(torch.empty(self.window_size, self.model_dim))
        self.w_k_2 = nn.Parameter(torch.empty(self.window_size, self.model_dim))
        self.w_v_1 = nn.Parameter(torch.empty(self.window_size, self.model_dim))
        self.w_v_2 = nn.Parameter(torch.empty(self.window_size, self.model_dim))

        self.init_modules()

    def init_modules(self):
        for layer in self.named_modules():
            if isinstance(layer, nn.Parameter):
                nn.init.kaiming_uniform_(layer, a=math.sqrt(5))

    def forward(self, x):
        num_windows = x.shape[-1] // (2 * self.window_size)
        if num_windows * self.window_size < x.shape[-1] // 2:
            num_windows += 1
            padded_len = num_windows * self.window_size
            pad_len = padded_len - x.shape[-1] // 2
            x_1, x_2 = x[:, :x.shape[-1] // 2], x[:, x.shape[-1] // 2:]
            x = torch.concat([x_1, torch.zeros(x.shape[0], padded_len, device=x.device, dtype=x.dtype), x_2, torch.zeros(x.shape[0], pad_len - x_2.shape[-1], device=x.device, dtype=x.dtype)], dim=-1)

        x_1, x_2 = x[:, :x.shape[-1] // 2].reshape(x.shape[0], num_windows, -1), x[:, x.shape[-1] // 2:].reshape(x.shape[0], num_windows, -1)
        assert x_1.shape[-1] == self.window_size, f"Input shape {x_1.shape} does not match expected window size {self.window_size}"
        assert x_2.shape[-1] == self.window_size, f"Input shape {x_2.shape} does not match expected window size {self.window_size}"

        # compute q and k
        q_1 = x_1 @ self.w_q_1  # (batch, num_windows, model_dim)
        k_1 = x_1 @ self.w_k_1  # (batch, num_windows, model_dim)
        q_2 = x_2 @ self.w_q_2  # (batch, num_windows, model_dim)
        k_2 = x_2 @ self.w_k_2  # (batch, num_windows, model_dim)
        q, k = torch.concat([q_1, q_2], dim=-1), torch.concat([k_1, k_2], dim=-1)  # (batch, num_windows, 2 * model_dim)
        attn_scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(2 * self.model_dim)  # (batch, num_windows, num_windows)
        attn_weights = torch.softmax(attn_scores, dim=-1)  # (batch, num_windows, num_windows)
        v_1 = x_1 @ self.w_v_1  # (batch, num_windows, model_dim)
        v_2 = x_2 @ self.w_v_2  # (batch, num_windows, model_dim)
        output_v = torch.concat([v_1, v_2], dim=-1)  # (batch, num_windows, 2 * model_dim)
        output = torch.matmul(attn_weights, output_v)  # (batch, num_windows, 2 * model_dim)
         

class BasisNetwork(nn.Module):
    def __init__(self, num_layers, in_features, width_mult=1.0):
        super().__init__()
        
        self.num_layers = num_layers
        self.in_dim = in_features

        self.net = nn.ModuleList(
            nn.Sequential(
                nn.Linear(self.in_dim, self.in_dim * width_mult),
                nn.GELU(),
                nn.Linear(self.in_dim * width_mult, 1)
            ) for _ in range(self.num_layers)
        )
        self.init_modules()

    def init_modules(self):
        for layer in self.net.named_modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                if layer.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
                    bound = 1 / math.sqrt(fan_in)
                    nn.init.uniform_(layer.bias, -bound, bound)

    def forward(self, x): # x has shape (batch, in_features)
        h = F.relu(self.net(x))  # (batch, out_dim)
        return h



class KPlusL2MLP(nn.Module):
    def __init__(self, in_features, k=10):
        super().__init__()
        self.k = k
        # self.in_features = 3 * k + 4
        self.in_features = in_features
        # self.in_dim = 2 * (2 * k + 4)
        # self.hid_dim = 2 * (2 * k + 4)
        self.in_dim = self.in_features * 2
        self.hid_dim = 2 * (2 * k + 4)
        self.k = k

        self.net_1 = nn.Sequential(
            nn.Linear(self.in_dim, self.hid_dim, bias=False),
            nn.GELU(),
            nn.Linear(self.hid_dim, k, bias=False)
        )
        self.net_2 = nn.Sequential(
            nn.Linear(self.in_dim, self.hid_dim, bias=False),
            nn.GELU(),
            nn.Linear(self.hid_dim, 4, bias=False)
        )

        self.init_modules()

    def init_modules(self):
        for module in [self.net_1, self.net_2]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                    if layer.bias is not None:
                        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
                        bound = 1 / math.sqrt(fan_in)
                        nn.init.uniform_(layer.bias, -bound, bound)

    def init_with_ckpt(self, ckpt):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                for ckpt_name, tensor in ckpt.items():
                    if name in ckpt_name:
                        print(f"Initializing {name} from checkpoint {ckpt_name}...")
                        assert module.weight.shape[0] == tensor.shape[0], f"Shape mismatch for {name}: {module.weight.shape} vs {tensor.shape}"
                        if module.weight.shape[1] != tensor.shape[1]:
                            new_half_dim = module.weight.shape[1] // 2
                            old_half_dim = tensor.shape[1] // 2
                            print(f"Shape mismatch for {name} on dimension 1: {module.weight.shape} vs {tensor.shape}, slicing the matrix...")
                            module.weight.data = torch.zeros_like(module.weight.data)
                            module.weight.data[:, : self.k] = tensor[:, : self.k]
                            module.weight.data[:, new_half_dim - (self.k + 4): new_half_dim] = tensor[:, old_half_dim - (self.k + 4): old_half_dim]

                            module.weight.data[:, new_half_dim: new_half_dim + self.k] = tensor[:, old_half_dim: old_half_dim + self.k]
                            module.weight.data[:, - (self.k + 4): ] = tensor[:, - (self.k + 4): ]
                        else:
                            module.weight.data = tensor.data.clone()
                            module.requires_grad = False
                            print(f"Froze parameter {name} after initialization with checkpoint.")

                        print(f"Parameter {name} after initialization with checkpoint:")
                        print(module.weight)

    def forward(self, x, full_dim=True, pad_method='mid'):
        if x.shape[-1] != self.in_dim:
            half_dim = x.shape[-1] // 2
            approx_eigs, residuals = x[:, :half_dim], x[:, half_dim:]
            if not full_dim:
                input_l = torch.concat([approx_eigs[:, : self.k], approx_eigs[:, -(self.k + 4):]], dim=-1)
                input_r = torch.concat([residuals[:, : self.k], residuals[:, -(self.k + 4):]], dim=-1)
            else:
                if half_dim <= 30:
                    mid_point = -(self.k + 4)
                else:
                    mid_point = half_dim // 2
                
                if 'end' in pad_method:
                    eigs_half, residual_half = approx_eigs[:, -1], residuals[:, -1]
                elif 'zero' in pad_method:
                    eigs_half, residual_half = torch.zeros_like(approx_eigs[:, 0]), torch.zeros_like(residuals[:, 0])
                else:
                    eigs_half, residual_half = approx_eigs[:, mid_point], residuals[:, mid_point]
                eigs_pad, residual_pad = eigs_half.unsqueeze(-1).repeat(1, self.in_features - half_dim), residual_half.unsqueeze(-1).repeat(1, self.in_features - half_dim)
                if 'noise' in pad_method:
                    noise_eigs = torch.randn_like(eigs_pad) * eigs_pad * 0.1
                    noise_residual = torch.randn_like(residual_pad) * residual_pad * 0.1
                    eigs_pad, residual_pad = eigs_pad + noise_eigs, residual_pad + noise_residual

                if 'mid' in pad_method:
                    input_l = torch.concat([approx_eigs[:, : mid_point], eigs_pad, approx_eigs[:, mid_point:]], dim=-1)
                    input_r = torch.concat([residuals[:, : mid_point], residual_pad, residuals[:, mid_point:]], dim=-1)
                elif 'end' in pad_method:
                    input_l = torch.concat([approx_eigs, eigs_pad], dim=-1)
                    input_r = torch.concat([residuals, residual_pad], dim=-1)
                elif 'rand' in pad_method:
                    input_l, input_r = extend_tensor_rows_nonuniform(approx_eigs, residuals, self.in_features, k=self.k)

            input = torch.concat([input_l, input_r], dim=-1)
            assert input.shape[-1] == self.in_dim, f"Input shape {input.shape} does not match expected {self.in_dim}"
        else:
            input = x

        assert input.shape[-1] == self.in_dim, f"Input shape {input.shape} does not match expected {self.in_dim}"
        return torch.concat((self.net_1(input), self.net_2(input)), dim=-1)
    
class EigsEmbeddingLayer(nn.Module):
    def __init__(self, in_features, k=10):
        super().__init__()
        self.k = k
        self.in_features = in_features
        self.in_dim = self.in_features * 2
        self.hid_dim = 2 * (2 * k + 4)

        self.net_1 = nn.Sequential(
            nn.Linear(self.in_dim, self.hid_dim, bias=False),
            nn.GELU(),
            nn.Linear(self.hid_dim, 4, bias=False)
        )
        self.net_2 = nn.Sequential(
            nn.Linear(self.in_dim, self.hid_dim, bias=False),
            nn.GELU(),
            nn.Linear(self.hid_dim, 4, bias=False)
        )

        self.init_modules()

    def init_modules(self):
        for module in [self.net_1, self.net_2]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                    if layer.bias is not None:
                        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
                        bound = 1 / math.sqrt(fan_in)
                        nn.init.uniform_(layer.bias, -bound, bound)

    def init_with_ckpt(self, ckpt):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                for ckpt_name, tensor in ckpt.items():
                    if name in ckpt_name:
                        print(f"Initializing {name} from checkpoint {ckpt_name}...")
                        assert module.weight.shape[0] == tensor.shape[0], f"Shape mismatch for {name}: {module.weight.shape} vs {tensor.shape}"
                        if module.weight.shape[1] != tensor.shape[1]:
                            new_half_dim = module.weight.shape[1] // 2
                            old_half_dim = tensor.shape[1] // 2
                            print(f"Shape mismatch for {name} on dimension 1: {module.weight.shape} vs {tensor.shape}, slicing the matrix...")
                            module.weight.data = torch.zeros_like(module.weight.data)
                            module.weight.data[:, : self.k] = tensor[:, : self.k]
                            module.weight.data[:, new_half_dim - (self.k + 4): new_half_dim] = tensor[:, old_half_dim - (self.k + 4): old_half_dim]

                            module.weight.data[:, new_half_dim: new_half_dim + self.k] = tensor[:, old_half_dim: old_half_dim + self.k]
                            module.weight.data[:, - (self.k + 4): ] = tensor[:, - (self.k + 4): ]
                        else:
                            module.weight.data = tensor.data.clone()
                            module.requires_grad = False
                            print(f"Froze parameter {name} after initialization with checkpoint.")

                        print(f"Parameter {name} after initialization with checkpoint:")
                        print(module.weight)

    def forward(self, x, full_dim=True, pad_method='mid'):
        if x.shape[-1] != self.in_dim:
            half_dim = x.shape[-1] // 2
            approx_eigs, residuals = x[:, :half_dim], x[:, half_dim:]
            if not full_dim:
                input_l = torch.concat([approx_eigs[:, : self.k], approx_eigs[:, -(self.k + 4):]], dim=-1)
                input_r = torch.concat([residuals[:, : self.k], residuals[:, -(self.k + 4):]], dim=-1)
            else:
                if half_dim <= 30:
                    mid_point = -(self.k + 4)
                else:
                    mid_point = half_dim // 2
                
                if 'end' in pad_method:
                    eigs_half, residual_half = approx_eigs[:, -1], residuals[:, -1]
                elif 'zero' in pad_method:
                    eigs_half, residual_half = torch.zeros_like(approx_eigs[:, 0]), torch.zeros_like(residuals[:, 0])
                else:
                    eigs_half, residual_half = approx_eigs[:, mid_point], residuals[:, mid_point]
                eigs_pad, residual_pad = eigs_half.unsqueeze(-1).repeat(1, self.in_features - half_dim), residual_half.unsqueeze(-1).repeat(1, self.in_features - half_dim)
                if 'noise' in pad_method:
                    noise_eigs = torch.randn_like(eigs_pad) * eigs_pad * 0.1
                    noise_residual = torch.randn_like(residual_pad) * residual_pad * 0.1
                    eigs_pad, residual_pad = eigs_pad + noise_eigs, residual_pad + noise_residual

                if 'mid' in pad_method:
                    input_l = torch.concat([approx_eigs[:, : mid_point], eigs_pad, approx_eigs[:, mid_point:]], dim=-1)
                    input_r = torch.concat([residuals[:, : mid_point], residual_pad, residuals[:, mid_point:]], dim=-1)
                elif 'end' in pad_method:
                    input_l = torch.concat([approx_eigs, eigs_pad], dim=-1)
                    input_r = torch.concat([residuals, residual_pad], dim=-1)
                elif 'rand' in pad_method:
                    input_l, input_r = extend_tensor_rows_nonuniform(approx_eigs, residuals, self.in_features, k=self.k)

            input = torch.concat([input_l, input_r], dim=-1)
            assert input.shape[-1] == self.in_dim, f"Input shape {input.shape} does not match expected {self.in_dim}"
        else:
            input = x

        assert input.shape[-1] == self.in_dim, f"Input shape {input.shape} does not match expected {self.in_dim}"
        return torch.concat((self.net_1(input), self.net_2(input)), dim=-1)
    
class EigsApproxMLP(nn.Module):
    def __init__(self, in_features, k=5):
        super().__init__()
        self.k = k
        self.in_features = in_features

        self.in_dim = self.in_features * 2
        self.hid_dim = self.in_features * 2
        self.out_dim = self.k

        self.net_1 = nn.Sequential(
            nn.Linear(self.in_dim, self.hid_dim, bias=False),
            nn.GELU(),
            nn.Linear(self.hid_dim, self.out_dim, bias=False)
        )
        self.net_2 = nn.Sequential(
            nn.Linear(self.in_dim, self.hid_dim, bias=False),
            nn.GELU(),
            nn.Linear(self.hid_dim, self.out_dim, bias=False)
        )

        # self.in_dim = self.in_features * 4
        # self.hid_dim = self.in_features * 4
        # self.out_dim = self.k * 2
        # self.net = nn.Sequential(
        #     nn.Linear(self.in_dim, self.hid_dim, bias=False),
        #     nn.GELU(),
        #     nn.Linear(self.hid_dim, self.out_dim, bias=False)
        # )

        self.init_modules()

    def init_modules(self):
        module_list = [self.net] if hasattr(self, 'net') else [self.net_1, self.net_2]
        for module in module_list:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                    if layer.bias is not None:
                        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
                        bound = 1 / math.sqrt(fan_in)
                        nn.init.uniform_(layer.bias, -bound, bound)

    def init_with_ckpt(self, ckpt):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                for ckpt_name, tensor in ckpt.items():
                    if name in ckpt_name:
                        print(f"Initializing {name} from checkpoint {ckpt_name}...")
                        assert module.weight.shape[0] == tensor.shape[0], f"Shape mismatch for {name}: {module.weight.shape} vs {tensor.shape}"
                        if module.weight.shape[1] != tensor.shape[1]:
                            new_half_dim = module.weight.shape[1] // 2
                            old_half_dim = tensor.shape[1] // 2
                            print(f"Shape mismatch for {name} on dimension 1: {module.weight.shape} vs {tensor.shape}, slicing the matrix...")
                            module.weight.data = torch.zeros_like(module.weight.data)
                            module.weight.data[:, : self.k] = tensor[:, : self.k]
                            module.weight.data[:, new_half_dim - (self.k + 4): new_half_dim] = tensor[:, old_half_dim - (self.k + 4): old_half_dim]

                            module.weight.data[:, new_half_dim: new_half_dim + self.k] = tensor[:, old_half_dim: old_half_dim + self.k]
                            module.weight.data[:, - (self.k + 4): ] = tensor[:, - (self.k + 4): ]
                        else:
                            module.weight.data = tensor.data.clone()
                            module.requires_grad = False
                            print(f"Froze parameter {name} after initialization with checkpoint.")

                        print(f"Parameter {name} after initialization with checkpoint:")
                        print(module.weight)

    def forward(self, x):
        if hasattr(self, 'net'):
            return self.net(x)
        else:
            x_1, x_2 = x[:, : x.shape[-1] // 2], x[:, x.shape[-1] // 2:]
            return self.net_1(x_1), self.net_2(x_2)
        
class LinsolveIndefiniteEmbed(nn.Module):
    def __init__(self, in_features, k=5):
        super().__init__()
        self.k = k
        self.in_features = in_features

        self.in_dim = self.in_features * 12
        self.hid_dim = self.in_features * 12
        self.out_dim = self.k

        self.net_1 = nn.Sequential(
            nn.Linear(self.in_dim, self.hid_dim, bias=False),
            nn.GELU(),
            nn.Linear(self.hid_dim, self.out_dim, bias=False)
        )
        self.net_2 = nn.Sequential(
            nn.Linear(self.in_dim, self.hid_dim, bias=False),
            nn.GELU(),
            nn.Linear(self.hid_dim, self.out_dim, bias=False)
        )

        self.init_modules()

    def init_modules(self):
        module_list = [self.net] if hasattr(self, 'net') else [self.net_1, self.net_2]
        for module in module_list:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                    if layer.bias is not None:
                        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
                        bound = 1 / math.sqrt(fan_in)
                        nn.init.uniform_(layer.bias, -bound, bound)

    def forward(self, x):
        if hasattr(self, 'net'):
            return self.net(x)
        else:
            # x_1, x_2 = x[:, : x.shape[-1] // 2], x[:, x.shape[-1] // 2:]
            return self.net_1(x), self.net_2(x)

class KPlusL3MLP(nn.Module):
    def __init__(self, in_features, k=10):
        super().__init__()
        self.k = k
        # self.in_features = 3 * k + 4
        self.in_features = in_features
        # self.in_dim = 2 * (2 * k + 4)
        # self.hid_dim = 2 * (2 * k + 4)
        self.in_dim = self.in_features * 2
        self.hid_dim = 2 * (2 * k + 4)
        self.k = k

        self.net_1 = nn.Sequential(
            nn.Linear(self.in_dim, self.hid_dim * 2, bias=False),
            nn.GELU(),
            nn.Linear(self.hid_dim * 2, self.hid_dim, bias=False),
            nn.GELU(),
            nn.Linear(self.hid_dim, k, bias=False)
        )
        self.net_2 = nn.Sequential(
            nn.Linear(self.in_dim, self.hid_dim * 2, bias=False),
            nn.GELU(),
            nn.Linear(self.hid_dim * 2, self.hid_dim, bias=False),
            nn.GELU(),
            nn.Linear(self.hid_dim, 4, bias=False)
        )

        self.init_modules()

    def init_modules(self):
        for module in [self.net_1, self.net_2]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                    if layer.bias is not None:
                        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
                        bound = 1 / math.sqrt(fan_in)
                        nn.init.uniform_(layer.bias, -bound, bound)

    def forward(self, x, full_dim=True, pad_method='mid'):
        if x.shape[-1] != self.in_dim:
            half_dim = x.shape[-1] // 2
            approx_eigs, residuals = x[:, :half_dim], x[:, half_dim:]
            if not full_dim:
                input_l = torch.concat([approx_eigs[:, : self.k], approx_eigs[:, -(2 * self.k + 4):]], dim=-1)
                input_r = torch.concat([residuals[:, : self.k], residuals[:, -(2 * self.k + 4):]], dim=-1)
            else:
                if half_dim <= 30:
                    mid_point = -(self.k + 4)
                else:
                    mid_point = half_dim // 2
                
                if 'end' in pad_method:
                    eigs_half, residual_half = approx_eigs[:, -1], residuals[:, -1]
                elif 'zero' in pad_method:
                    eigs_half, residual_half = torch.zeros_like(approx_eigs[:, 0]), torch.zeros_like(residuals[:, 0])
                else:
                    eigs_half, residual_half = approx_eigs[:, mid_point], residuals[:, mid_point]
                eigs_pad, residual_pad = eigs_half.unsqueeze(-1).repeat(1, self.in_features - half_dim), residual_half.unsqueeze(-1).repeat(1, self.in_features - half_dim)
                if 'noise' in pad_method:
                    noise_eigs = torch.randn_like(eigs_pad) * eigs_pad * 0.1
                    noise_residual = torch.randn_like(residual_pad) * residual_pad * 0.1
                    eigs_pad, residual_pad = eigs_pad + noise_eigs, residual_pad + noise_residual

                if 'mid' in pad_method:
                    input_l = torch.concat([approx_eigs[:, : mid_point], eigs_pad, approx_eigs[:, mid_point:]], dim=-1)
                    input_r = torch.concat([residuals[:, : mid_point], residual_pad, residuals[:, mid_point:]], dim=-1)
                elif 'end' in pad_method:
                    input_l = torch.concat([approx_eigs, eigs_pad], dim=-1)
                    input_r = torch.concat([residuals, residual_pad], dim=-1)
                elif 'rand' in pad_method:
                    input_l, input_r = extend_tensor_rows_nonuniform(approx_eigs, residuals, self.in_features, k=self.k)

            input = torch.concat([input_l, input_r], dim=-1)
            assert input.shape[-1] == self.in_dim, f"Input shape {input.shape} does not match expected {self.in_dim}"
        else:
            input = x

        assert input.shape[-1] == self.in_dim, f"Input shape {input.shape} does not match expected {self.in_dim}"
        return torch.concat((self.net_1(input), self.net_2(input)), dim=-1)
    

class LinearCombination(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.in_dim = in_features * 2

        self.net = nn.Linear(self.in_dim, self.in_dim, bias=False)
        # self.net = nn.Linear(self.in_dim, 5, bias=False)
        # self.net = nn.Parameter(torch.empty(4, self.in_features))

        self.init_modules()
        self.debug = True

    def init_modules(self):
        layer = self.net
        nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
        if layer.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(layer.bias, -bound, bound)

        # nn.init.kaiming_uniform_(self.net, a=math.sqrt(5))

        # w_1 = torch.ones(self.in_features)
        # # w_2 = -1 * torch.ones(self.in_features)
        # w_2 = torch.zeros(self.in_features)
        # w_3 = torch.ones(self.in_features)
        # w_4 = torch.ones(self.in_features)
        # self.net.data = torch.stack((w_1, w_2, w_3, w_4), dim=0)

        # w_1 = torch.eye(self.in_features)
        # # w_2 = -1 * torch.eye(self.in_features)
        # w_2 = torch.zeros_like(w_1)
        # w_3 = torch.eye(self.in_features)
        # w_4 = torch.eye(self.in_features)

        # l_1 = torch.concat((w_1, w_2), dim=1)
        # l_2 = torch.concat((w_3, w_4), dim=1)
        # W = torch.concat((l_1, l_2), dim=0)
        # layer.weight.data = W

    def forward(self, x):
        # w_1 = torch.diag_embed(self.net[0, :])
        # w_2 = torch.diag_embed(self.net[1, :])
        # w_3 = torch.diag_embed(self.net[2, :])
        # w_4 = torch.diag_embed(self.net[3, :])

        # l_1 = torch.concat((w_1, w_2), dim=1)
        # l_2 = torch.concat((w_3, w_4), dim=1)
        # W = torch.concat((l_1, l_2), dim=0)

        # output = x @ W.T

        output = self.net(x)
        # eigs, res = x[:, :self.in_features], x[:, self.in_features:]
        # l_gt, r_gt = eigs, eigs + res
        # assert torch.allclose(l_gt, output[:, :self.in_features], atol=1e-5), f"Left eigenvalues do not match! {l_gt} vs {output[:, :self.in_features]}"
        # assert torch.allclose(r_gt, output[:, self.in_features:], atol=1e-5), f"Right eigenvalues do not match! {r_gt} vs {output[:, self.in_features:]}"
        return output

class LinearBottleneck(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_dim = in_features * 2
        self.out_dim = out_features

        self.net = nn.Linear(self.in_dim, self.out_dim, bias=False)

        self.init_modules()

    def init_modules(self):
        layer = self.net
        nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
        if layer.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(layer.bias, -bound, bound)

    def forward(self, x):
        output = self.net(x)
        eigs, res = x[:, :self.in_features], x[:, self.in_features:]
        l_gt, r_gt = eigs - res, eigs + res
        assert torch.allclose(l_gt, output[:, :self.in_features], atol=1e-5), f"Left eigenvalues do not match! {l_gt} vs {output[:, :self.in_features]}"
        assert torch.allclose(r_gt, output[:, self.in_features:], atol=1e-5), f"Right eigenvalues do not match! {r_gt} vs {output[:, self.in_features:]}"
        return output

class AutoTunedMultiResSinusoidal(nn.Module):
    """
    Multi-resolution sinusoidal features with per-spectrum auto tuning.

    We keep a fixed ladder of J+1 geometric frequencies and *scale* all of them
    by a factor s chosen from the spectrum to resolve the smallest relevant gap.

    E(z) = [sin(s * ω_j z), cos(s * ω_j z)]_{j=0..J}  (+ [z, z^2] if add_poly)

    Tuning rule (per spectrum):
        let R = λ_max - λ_min
            Δλ_hat = robust smallest neighbor gap (e.g., 5th percentile)
            Δz_hat = 2 * Δλ_hat / (R + eps)

        choose s so the top frequency hits the desired margin δ:
            target ω_top ≈ (δ / Δz_hat) * sqrt(b^2 - 1)
            s = target ω_top / (ω_0 * b^J)

    Args:
        J: number of frequency steps minus one (total = J+1)
        w0: base angular frequency for the lowest scale (default 2π)
        base: geometric ratio between successive frequencies (default 2.0)
        add_poly: append [z, z^2] for absolute-position cues
        delta: desired L2 separation ≈ δ for the smallest gap (default 0.1)
        gap_percentile: percentile (0..100) used to estimate "smallest" gap
        s_min, s_max: clamp range for the scale to avoid extreme values
        eps: numeric epsilon
        dtype: compute dtype (float64 recommended)
    """
    def __init__(
        self,
        J: int = 12,
        w0: float = 2 * math.pi,
        base: float = 2.0,
        add_poly: bool = True,
        delta: float = 0.1,
        gap_percentile: float = 5.0,
        s_min: float = 1e-6,
        s_max: float = 1e+6,
        eps: float = 1e-12,
        dtype: torch.dtype = torch.float64,
    ):
        super().__init__()
        assert 0.0 <= gap_percentile <= 100.0
        self.J = int(J)
        self.add_poly = bool(add_poly)
        self.delta = float(delta)
        self.gap_percentile = float(gap_percentile)
        self.s_min, self.s_max = float(s_min), float(s_max)
        self.eps = float(eps)

        # Unscaled geometric ladder ω_j = w0 * base^j
        omegas = w0 * (base ** torch.arange(self.J + 1, dtype=dtype))
        self.register_buffer("omegas", omegas, persistent=False)
        self.base = float(base)
        self.w0 = float(w0)

    @property
    def out_dim(self) -> int:
        return 2 * (self.J + 1) + (2 if self.add_poly else 0)

    @staticmethod
    def _normalize(lam: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # z in [-1,1], and return min/max for reuse
        lmin = lam.amin(dim=-1, keepdim=True)
        lmax = lam.amax(dim=-1, keepdim=True)
        z = (2.0 * lam - (lmax + lmin)) / (lmax - lmin + eps)
        return z, lmin, lmax

    @staticmethod
    def _robust_small_gap(lam: torch.Tensor, q: float, eps: float) -> torch.Tensor:
        # Sort ASCENDING just for gap estimation; keep original order elsewhere.
        lam_sorted, _ = lam.sort(dim=-1, descending=False)
        diffs = lam_sorted.diff(dim=-1).abs()
        q01 = max(0.0, min(100.0, q)) / 100.0
        gap = torch.quantile(diffs, q01, dim=-1, keepdim=True)
        return torch.clamp(gap, min=eps)

    def _compute_scale(self, lam: torch.Tensor) -> torch.Tensor:
        """
        Compute per-spectrum scale s so that top frequency resolves the robust smallest gap.
        Returns shape [..., 1, 1] to broadcast against [B, N, J+1].
        """
        *lead, N = lam.shape
        z, lmin, lmax = self._normalize(lam, self.eps)
        R = (lmax - lmin).clamp_min(self.eps)                 # [..., 1]
        gap = self._robust_small_gap(lam, self.gap_percentile, self.eps)  # [..., 1]
        dz = 2.0 * gap / R                                    # [..., 1]
        # target top angular frequency to get ~delta separation at dz
        # see derivation: sqrt(sum ω_j^2) ≈ ω_top / sqrt(b^2-1)
        b = self.base
        target_omega_top = (self.delta / dz) * math.sqrt(b*b - 1.0)  # [..., 1]
        # s so that s * (w0 * b^J) = target_omega_top
        omega_top_unscaled = self.w0 * (self.base ** self.J)
        s = (target_omega_top / (omega_top_unscaled + self.eps)).clamp(self.s_min, self.s_max)
        # shape as [..., 1, 1] for broadcasting with wz = z[..., 1] * (s[...,1,1]*omegas[1])
        return s.view(*lead, 1, 1)

    def forward(
        self,
        lam: torch.Tensor,                   # [N] or [B, N], sorted ascending
        lam_min: Optional[torch.Tensor] = None,  # optional: override normalization
        lam_max: Optional[torch.Tensor] = None,
        return_scale: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        lam = lam.to(dtype=self.omegas.dtype)
        if lam.dim() == 1:
            lam = lam.unsqueeze(0)  # treat as batch of size 1

        # Normalize to z ∈ [-1,1]; allow overrides if provided
        if lam_min is None or lam_max is None:
            z, lmin, lmax = self._normalize(lam, self.eps)     # [B, N], [B,1], [B,1]
        else:
            lmin = torch.as_tensor(lam_min, dtype=lam.dtype, device=lam.device).view(-1, 1)
            lmax = torch.as_tensor(lam_max, dtype=lam.dtype, device=lam.device).view(-1, 1)
            z = (2.0 * lam - (lmax + lmin)) / (lmax - lmin + self.eps)

        # Compute adaptive scale s per spectrum
        s = self._compute_scale(lam)                           # [B,1,1]

        # Frequencies: broadcast scaled ladder
        # wz: [B, N, J+1]
        wz = z.unsqueeze(-1) * (s * self.omegas)               # [B,N,1] * [B,1,1]*[J+1]

        sin = torch.sin(wz)
        cos = torch.cos(wz)
        parts = [sin, cos]
        if self.add_poly:
            parts += [z.unsqueeze(-1), (z * z).unsqueeze(-1)]
        feats = torch.cat(parts, dim=-1)                       # [B, N, D]

        feats = feats.squeeze(0) if feats.size(0) == 1 else feats
        if return_scale:
            s_out = s.squeeze(0) if s.size(0) == 1 else s      # [1,1] per spectrum
            return feats, s_out.squeeze()
        return feats
    
class ShiftAttention(nn.Module):
    def __init__(self, in_features: int):
        self.input_dim = in_features - 1
        self.num_coeffs = 2

        self.enc = AutoTunedMultiResSinusoidal(J=12, base=2.0, delta=0.1, gap_percentile=5.0, add_poly=True)
        self.embed_dim = self.enc.out_dim()

        self.q = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.k = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.v = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.scale = self.embed_dim ** -0.5

        self.mlp = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, self.num_coeffs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # first, get the embedding
        input_x = x[:, :self.input_dim]
        x_embed, sb = self.enc(input_x, return_scale=True)

        q, k, v = self.q(x_embed), self.k(x_embed), self.v(x_embed) # (batch, input_dim, embed_dim)
        attn_scores = q @ k.transpose(-2, -1) * self.scale

class OneLayerMLP(nn.Module):
    def __init__(self, state_dim, hid_dim=64, num_coeffs=3):
        """
        This MLP produces the update coefficients given the latent representation of A and current state.
        Output: [eta, alpha, beta] for this iteration.
        """
        super(OneLayerMLP, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(state_dim, num_coeffs),
        )

        # initialize the weights with kaiming uniform
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                if layer.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
                    bound = 1 / math.sqrt(fan_in)
                    nn.init.uniform_(layer.bias, -bound, bound)

    def forward(self, state_matrix):
        x = state_matrix
        coeffs = self.mlp(x)
        return coeffs
    

class OneLayerMLPwithNorm(nn.Module):
    def __init__(self, state_dim, hid_dim=None, num_coeffs=3):
        """
        This MLP produces the update coefficients given the latent representation of A and current state.
        Output: [eta, alpha, beta] for this iteration.
        """
        super(OneLayerMLPwithNorm, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(state_dim, num_coeffs + 1),  # +1 for normalization factor
        )

        # initialize the weights with kaiming uniform
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                if layer.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
                    bound = 1 / math.sqrt(fan_in)
                    nn.init.uniform_(layer.bias, -bound, bound)

    def forward(self, state_matrix):
        x = state_matrix
        # forward pass wtithout bias
        coeffs = self.mlp(x)
        return coeffs
    
class TwoLayerReluMLPwithNorm(nn.Module):
    def __init__(self, state_dim, hid_dim=None, num_coeffs=3):
        """
        This MLP produces the update coefficients given the latent representation of A and current state.
        Output: [eta, alpha, beta] for this iteration.
        """
        super(TwoLayerReluMLPwithNorm, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(state_dim, state_dim),
            nn.ReLU(),
            nn.Linear(state_dim, num_coeffs + 1),  # +1 for normalization factor
        )

        # initialize the weights with kaiming uniform
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                if layer.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
                    bound = 1 / math.sqrt(fan_in)
                    nn.init.uniform_(layer.bias, -bound, bound)

    def forward(self, state_matrix):
        x = state_matrix
        # forward pass wtithout bias
        coeffs = self.mlp(x)
        return coeffs
    
class OneLayerMLPwithNormNoBias(nn.Module):
    def __init__(self, state_dim, hid_dim=64, num_coeffs=3):
        """
        This MLP produces the update coefficients given the latent representation of A and current state.
        Output: [eta, alpha, beta] for this iteration.
        """
        super(OneLayerMLPwithNormNoBias, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(state_dim, num_coeffs + 1, bias=False),  # +1 for normalization factor
        )

        # initialize the weights with kaiming uniform
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                if layer.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
                    bound = 1 / math.sqrt(fan_in)
                    nn.init.uniform_(layer.bias, -bound, bound)

    def forward(self, state_matrix):
        x = state_matrix
        # forward pass wtithout bias
        coeffs = self.mlp(x)
        return coeffs

class TwoLayerReluMLP(nn.Module):
    # TODO
    # increase the width of the network
    def __init__(self, state_dim, hid_dim=None, num_coeffs=3):
        """
        This MLP produces the update coefficients given the latent representation of A and current state.
        Output: [eta, alpha, beta] for this iteration.
        """
        super(TwoLayerReluMLP, self).__init__()
        if hid_dim is None:
            hid_dim = state_dim
        self.mlp = nn.Sequential(
            nn.Linear(state_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, num_coeffs),
        )

        # initialize the weights with kaiming uniform
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                if layer.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
                    bound = 1 / math.sqrt(fan_in)
                    nn.init.uniform_(layer.bias, -bound, bound)

    
    def forward(self, state_matrix):
        x = state_matrix
        coeffs = self.mlp(x)
        return coeffs
    
import torch
import torch.nn as nn
import torch.nn.functional as F


class EigsEmbedAttn(nn.Module):
    def __init__(self, feature_dim, hid_dim=32, output_dim=5):
        super().__init__()
        self.feature_dim = feature_dim
        self.output_dim = output_dim
        self.hid_dim = hid_dim

        self.embed = nn.Sequential(
            nn.Linear(2, hid_dim, bias=False),
            nn.ReLU(),
            nn.Linear(hid_dim, feature_dim, bias=False),
        )

        self.scorer = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * feature_dim, hid_dim, bias=False),
                nn.ReLU(),
                nn.Linear(hid_dim, 1, bias=False),
            )
            for _ in range(4)
        ])

    @staticmethod
    def masked_mean(x, mask, dim, eps=1e-8):
        """
        x: (..., seq_len, d)
        mask: (..., seq_len) with True for valid positions
        """
        mask_f = mask.to(dtype=x.dtype).unsqueeze(-1)  # (..., seq_len, 1)
        num = (x * mask_f).sum(dim=dim)
        den = mask_f.sum(dim=dim).clamp_min(eps)
        return num / den

    @staticmethod
    def masked_softmax(logits, mask, dim):
        """
        logits: (batch, seq_len, k)
        mask:   (batch, seq_len), True for valid positions
        """
        # expand mask to match logits
        mask_exp = mask.unsqueeze(-1)  # (batch, seq_len, 1)

        # fill invalid positions with large negative number
        logits = logits.masked_fill(~mask_exp, -1e30)

        probs = torch.softmax(logits, dim=dim)

        # guard against edge case: all positions padded
        probs = probs * mask_exp.to(probs.dtype)
        denom = probs.sum(dim=dim, keepdim=True).clamp_min(1e-8)
        probs = probs / denom
        return probs

    def forward(self, x):
        """
        x: (batch, seq_len, 2)
        padded positions are assumed to be (-inf, -inf)
        """
        # valid token mask: True where both features are finite
        mask = torch.isfinite(x).all(dim=-1)  # (batch, seq_len)

        # safe input for MLP / weighted sums
        x_safe = torch.where(torch.isfinite(x), x, torch.zeros_like(x))

        # embed only safe values
        embedding = self.embed(x_safe)  # (batch, seq_len, feature_dim)

        # masked global mean
        global_embedding = self.masked_mean(embedding, mask, dim=1)  # (batch, feature_dim)

        augmented_embedding = torch.cat(
            (
                embedding,
                global_embedding.unsqueeze(1).expand(-1, embedding.size(1), -1),
            ),
            dim=-1,
        )  # (batch, seq_len, 2 * feature_dim)

        # scores: (batch, seq_len, 4)
        all_scores = torch.cat(
            [scorer(augmented_embedding) for scorer in self.scorer],
            dim=-1,
        )

        # masked softmax over sequence dimension
        all_scores_1 = self.masked_softmax(all_scores[:, :, :2], mask, dim=1)  # (batch, seq_len, 2)
        all_scores_2 = self.masked_softmax(all_scores[:, :, 2:], mask, dim=1)  # (batch, seq_len, 2)

        # weighted combination of original 2-d features
        val_1 = (all_scores_1 * x_safe).sum(dim=(-2, -1), keepdim=True).squeeze(-1)  # (batch, 1)
        val_2 = (all_scores_2 * x_safe).sum(dim=(-2, -1), keepdim=True).squeeze(-1)  # (batch, 1)

        val = torch.cat((val_1, val_2), dim=-1)  # (batch, 2)
        val = torch.sort(torch.abs(val), dim=-1, descending=True)[0]

        pad = val[:, -1:].expand(-1, 3)
        output = torch.cat([val, pad], dim=-1)  # (batch, 5)
        return output