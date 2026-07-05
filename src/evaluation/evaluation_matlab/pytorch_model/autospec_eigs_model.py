import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
import sys
import argparse
import math
import torch.nn.functional as F

# use cuda if available
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

import math
from torch.optim.lr_scheduler import LambdaLR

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
    
mlp_block_dict = {
    'mlp_norm': OneLayerMLPwithNorm,
}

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
            x_1, x_2 = x[:, : x.shape[-1] // 2], x[:, x.shape[-1] // 2:]
            return self.net_1(x_1), self.net_2(x_2)


def extend_tensor_rows_nonuniform(vals: torch.Tensor, errors: torch.Tensor, dim2: int, k: int = 10) -> torch.Tensor:
    batch_size, dim = vals.shape
    # assert dim2 > dim * 2, "dim2 must be > dim * 2"
    assert k < dim, "k must be less than the number of columns in vals"

    extra_count = dim2 - dim
    val_rows = []
    error_rows = []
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

    return torch.stack(val_rows), torch.stack(error_rows)

class KPlusL2MLP(nn.Module):
    def __init__(self, in_features, k=10):
        super().__init__()
        self.k = k
        self.in_features = in_features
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

class DeepRecurredModelLinsolve(nn.Module):
    def __init__(self, m, T, num_coeffs, hid_dim=64, norm='aq_norm', input_dim=5, num_layers=3, mlp_block='mlp_norm', input_values='ori_svals', init_process=False, recurr_len=2, input_coeffs=False):
        """
        Unrolls T iterations. The state here can be, for example, a vector representation of the inverse approximation.
        We assume state_dim = n (or could be n*n if flattening a full matrix).
        """
        super(DeepRecurredModelLinsolve, self).__init__()
        self.num_layers = num_layers
        self.num_iters = T
        self.num_mlps = num_layers + 1 if num_layers < T else num_layers
        self.m = m
        self.T = T + 1 if num_layers < T else T
        self.num_coeffs = num_coeffs
        self.input_coeffs = input_coeffs
        # self.state_dim = input_dim * 2 + 1 + num_coeffs + 1
        self.state_dim = input_dim * 2 + 1
        if self.input_coeffs:
            self.state_dim += num_coeffs + 1

        self.hid_dim = hid_dim

        self.mlp_block_class = mlp_block_dict[mlp_block]
        self.iterative_mlps = nn.ModuleList([self.mlp_block_class(self.state_dim, self.hid_dim, num_coeffs) for _ in range(self.num_mlps)])
        self.norm = norm
        self.input_dim = input_dim
        self.num_iters_per_layer = math.ceil(T / self.num_mlps)
        self.input_values = input_values
        self.recurr_len = recurr_len # number of modules to recurrently apply

        self.requires_grad_dict = {}

    def forward(self, A, rand_proj, theta, train=True, approx_eigs=None, tmp_norm=None, n_recurr_iters=1, recurr_type='none', shuffled_indices=None, start_idx=-1, coeff_only=False, actual_iters=None, normalize=True):
        # TODO
        # add the X_prev-1 also to the network
        """
        Args:
            A: Input matrix of shape (batch_size, n).
            X_prev: The previous state of shape (batch_size, n).
            X_curr: The current state of shape (batch_size, n).
            rand_proj: Random projection matrix of shape (batch_size, n, m).
        Returns:
            X: The final state after T iterations.
            coeffs_list: A list of the coefficient outputs from each iteration.
        """
        num_actual_iters = actual_iters if actual_iters is not None else self.T
        tmp = A.clone().to(device)

        dim = tmp.shape[-1]
        coeffs_list = []

        input_x = approx_eigs if approx_eigs is not None else tmp

        input_tmp = torch.zeros(tmp.shape[0], self.input_dim * 2, device=tmp.device, dtype=tmp.dtype)
        input_tmp[:, :self.input_dim] = input_x[:, :self.input_dim]
        input_tmp[:, self.input_dim:] = input_x[:, -self.input_dim:]
    
        if self.input_coeffs:
            input_coeffs = torch.zeros(tmp.shape[0], self.num_coeffs + 1, device=tmp.device, dtype=tmp.dtype)
            input = torch.cat([input_tmp, input_coeffs, torch.ones(input_tmp.shape[0], 1, device=input_tmp.device)], dim=1)
        else:
            input = torch.cat([input_tmp, torch.ones(input_tmp.shape[0], 1, device=input_tmp.device)], dim=1)

        for t in range(num_actual_iters):
            coeffs = self.iterative_mlps[t](input)
            if self.input_coeffs:
                input = torch.cat([input_tmp, coeffs, torch.ones(input_tmp.shape[0], 1, device=input_tmp.device)], dim=1)
            coeffs_list.append(coeffs)

        if not coeff_only:
            all_X = []
            v = torch.zeros(tmp.shape[0], dim * 3, device=tmp.device, dtype=tmp.dtype)
            v[:, :dim] = tmp
            v[:, dim: 2 * dim] = torch.ones_like(tmp)
            v[:, 2 * dim:] = torch.ones_like(tmp)

            for t in range(num_actual_iters + (n_recurr_iters - 1) * self.recurr_len):
                if t < self.T:
                    ind = t
                else:
                    ind = (t - self.T) % self.recurr_len + (self.T - self.recurr_len)
                    
                coeffs = coeffs_list[ind]
                gamma, eta, alpha, beta = coeffs[:, 0].unsqueeze(1), coeffs[:, 1].unsqueeze(1), coeffs[:, 2].unsqueeze(1), coeffs[:, 3].unsqueeze(1)
                norm_factor = coeffs[:, 4].unsqueeze(1)
                gamma, eta, alpha, beta = gamma / (norm_factor + 1e-8), eta / (norm_factor + 1e-8), alpha / (norm_factor + 1e-8), beta / (norm_factor + 1e-8)

                if self.num_coeffs > 4:
                    rho = coeffs[:, 5].unsqueeze(1)
                    rho = rho / (norm_factor + 1e-8)

                v_p1 = v[:, :dim]
                v_p2 = v[:, dim: 2 * dim]
                v_p3 = v[:, 2 * dim:]

                new_v_p1 = gamma * v_p3 + eta * v_p2 + alpha * v_p1 + beta * tmp * v_p1
                new_v_p2 = v_p1
                if self.num_coeffs > 4:
                    new_v_p3 = v_p3 + rho * v_p1
                else:
                    new_v_p3 = v_p3

                v_next = torch.cat([new_v_p1, new_v_p2, new_v_p3], dim=1)
                if normalize:
                    v = v_next / torch.norm(v_next, dim=1, keepdim=True)
                else:
                    v = v_next

                all_X.append(v[:, :dim])

        if coeff_only:
            return None, coeffs_list, None

        return v[:, :dim], coeffs_list, torch.stack(all_X)
 
class DeepUnrolledModelCombineLinsolve(nn.Module):
    def __init__(self, base_model, eigs_dim, input_dim=5, args=None):
        super(DeepUnrolledModelCombineLinsolve, self).__init__()
        self.base_model = base_model
        self.eigs_dim = eigs_dim
        self.args = args
        self.combinator_input_dim = eigs_dim

        self.combinator = EigsApproxMLP(self.combinator_input_dim, k=5)

        self.input_dim = input_dim
        self.debug = True

    def forward(self, all_eigs_input, A, rand_proj=None, theta=None, train=True, tmp_norm=None, approx_inference=True, coeff_only=False, pad_method='mid', full_dim=True, actual_iters=None, normalize=True):
        if all_eigs_input.dim() == 1:
            all_eigs_input = all_eigs_input.unsqueeze(0)
        if A.dim() == 1:
            A = A.unsqueeze(0)

        if approx_inference:
            approx_large, approx_small = self.combinator(all_eigs_input)
            approx_large, approx_small = torch.sort(torch.abs(approx_large), descending=True, dim=1).values, torch.sort(torch.abs(approx_small), descending=True, dim=1).values
            input_values = torch.concat([approx_large, approx_small], dim=1)

        else:
            input_l = torch.abs(all_eigs_input[:, : self.input_dim])
            input_r = torch.abs(all_eigs_input[:, -self.input_dim :])

            input_values = torch.concat([input_l, input_r], dim=1)

        X_curr, coeffs_list, all_X = self.base_model(A, rand_proj, theta, train=train, approx_eigs=input_values, tmp_norm=tmp_norm, coeff_only=coeff_only, actual_iters=actual_iters, normalize=normalize)

        all_input_values = input_values

        return X_curr, coeffs_list, all_X, all_input_values
    

class EigsBackbone(nn.Module):
    def __init__(self, m, T, num_coeffs, hid_dim=64, norm='aq_norm', input_dim=5, num_layers=3, mlp_block='mlp', input_values='ori_svals', init_process=False, recurr_len=2):
        """
        Unrolls T iterations. The state here can be, for example, a vector representation of the inverse approximation.
        We assume state_dim = n (or could be n*n if flattening a full matrix).
        """
        super(EigsBackbone, self).__init__()
        self.num_layers = num_layers
        self.num_iters = T
        self.num_mlps = num_layers + 1 if num_layers < T else num_layers
        self.m = m
        self.T = T + 1 if num_layers < T else T
        self.num_coeffs = num_coeffs
        self.state_dim = input_dim * 2 + 1  # m + num_coeffs * T + top_num^2 * 2
        self.hid_dim = hid_dim

        self.mlp_block_class = mlp_block_dict[mlp_block]
        self.iterative_mlps = nn.ModuleList([self.mlp_block_class(self.state_dim, self.hid_dim, num_coeffs) for _ in range(self.num_mlps)])
        self.norm = norm
        self.input_dim = input_dim
        self.num_iters_per_layer = math.ceil(T / self.num_mlps)
        self.input_values = input_values
        self.recurr_len = recurr_len # number of modules to recurrently apply

        self.requires_grad_dict = {}

    def forward(self, A, rand_proj, theta, train=True, approx_eigs=None, tmp_norm=None, n_recurr_iters=1, recurr_type='none', shuffled_indices=None, start_idx=-1, coeff_only=False, actual_iters=None):
        # TODO
        # add the X_prev-1 also to the network
        """
        Args:
            A: Input matrix of shape (batch_size, n).
            X_prev: The previous state of shape (batch_size, n).
            X_curr: The current state of shape (batch_size, n).
            rand_proj: Random projection matrix of shape (batch_size, n, m).
        Returns:
            X: The final state after T iterations.
            coeffs_list: A list of the coefficient outputs from each iteration.
        """
        num_actual_iters = actual_iters if actual_iters is not None else self.T
        tmp = A.clone().to(device)

        dim = tmp.shape[-1]
        coeffs_list = []

        input_x = approx_eigs if approx_eigs is not None else tmp

        input_tmp = torch.zeros(tmp.shape[0], self.input_dim * 2, device=tmp.device, dtype=tmp.dtype)
        input_tmp[:, :self.input_dim] = input_x[:, :self.input_dim]
        
        input_tmp[:, self.input_dim:] = input_x[:, -self.input_dim:]
        input = torch.cat([input_tmp, torch.ones(input_tmp.shape[0], 1, device=input_tmp.device)], dim=1)

        if self.init_process is not None:
            input = self.init_process(input)

        for t in range(num_actual_iters):
            coeffs = self.iterative_mlps[t](input)
            coeffs_list.append(coeffs)

        if not coeff_only:
            all_X = []
            v = torch.zeros(tmp.shape[0], dim * 3, device=tmp.device, dtype=tmp.dtype)
            v[:, :dim] = tmp
            v[:, dim: 2 * dim] = torch.ones_like(tmp)
            v[:, 2 * dim:] = torch.ones_like(tmp)

            for t in range(num_actual_iters + (n_recurr_iters - 1) * self.recurr_len):
                if t < self.T:
                    ind = t
                else:
                    ind = (t - self.T) % self.recurr_len + (self.T - self.recurr_len)
                    
                coeffs = coeffs_list[ind]
                gamma, eta, alpha, beta = coeffs[:, 0].unsqueeze(1), coeffs[:, 1].unsqueeze(1), coeffs[:, 2].unsqueeze(1), coeffs[:, 3].unsqueeze(1)
                norm_factor = coeffs[:, 4].unsqueeze(1)
                gamma, eta, alpha, beta = gamma / (norm_factor + 1e-8), eta / (norm_factor + 1e-8), alpha / (norm_factor + 1e-8), beta / (norm_factor + 1e-8)

                v_p1 = v[:, :dim]
                v_p2 = v[:, dim: 2 * dim]
                v_p3 = v[:, 2 * dim:]

                new_v_p1 = gamma * v_p3 + eta * v_p2 + alpha * v_p1 + beta * tmp * v_p1
                new_v_p2 = v_p1
                new_v_p3 = v_p3

                v_next = torch.cat([new_v_p1, new_v_p2, new_v_p3], dim=1)
                v = v_next / torch.norm(v_next, dim=1, keepdim=True)
                # v = v_next

                all_X.append(v[:, :dim])

        if coeff_only:
            return None, coeffs_list, None

        return v[:, :dim], coeffs_list, torch.stack(all_X)
    
class EigsInputAdapter(nn.Module):
    def __init__(self, base_model):
        super(EigsInputAdapter, self).__init__()
        self.base_model = base_model
        self.adapter = LearnableNormalize(self.base_model.state_dim)
        self.debug = True

    def forward(self, A, rand_proj, theta, train=True, approx_eigs=None, tmp_norm=None, coeff_only=False, actual_iters=None):
        num_actual_iters = actual_iters if actual_iters is not None else self.base_model.T
        tmp = approx_eigs.clone().to(device)

        if approx_eigs is not None:
            input_x = approx_eigs
            torch.set_printoptions(precision=10)
        else:
            input_x = tmp

        input_tmp = torch.zeros(tmp.shape[0], self.base_model.input_dim * 2, device=tmp.device, dtype=tmp.dtype)
        input_tmp[:, :self.base_model.input_dim] = input_x[:, :self.base_model.input_dim]
        input = torch.cat([input_tmp, torch.ones(input_tmp.shape[0], 1, device=input_tmp.device)], dim=1)

        input = self.adapter(input)

        if not coeff_only:
            dim = tmp.shape[-1]
            v = torch.zeros(tmp.shape[0], dim * 3, device=tmp.device, dtype=tmp.dtype)
            v[:, :dim] = tmp
            v[:, dim: 2 * dim] = torch.ones_like(tmp)
            v[:, 2 * dim:] = torch.ones_like(tmp)
            all_X = [v[:, :dim]]

        coeffs_list = []
        for t in range(num_actual_iters):
            coeffs = self.base_model.iterative_mlps[t](input)
            coeffs_list.append(coeffs)

        if not coeff_only:
            for t in range(num_actual_iters):
                if self.base_model.num_layers < self.base_model.num_iters:
                    ind = 0 if t == 0 else (t - 1) % self.base_model.num_layers + 1
                else:
                    ind = t % self.base_model.num_layers

                coeffs = coeffs_list[ind]

                gamma, eta, alpha, beta = coeffs[:, 0].unsqueeze(1), coeffs[:, 1].unsqueeze(1), coeffs[:, 2].unsqueeze(1), coeffs[:, 3].unsqueeze(1)
                norm_factor = coeffs[:, 4].unsqueeze(1)
                gamma, eta, alpha, beta = gamma / (norm_factor + 1e-8), eta / (norm_factor + 1e-8), alpha / (norm_factor + 1e-8), beta / (norm_factor + 1e-8)

                v_p1 = v[:, :dim]
                v_p2 = v[:, dim: 2 * dim]
                v_p3 = v[:, 2 * dim:]

                new_v_p1 = gamma * v_p3 + eta * v_p2 + alpha * v_p1 + beta * tmp * v_p1
                new_v_p2 = v_p1
                new_v_p3 = v_p3

                v_next = torch.cat([new_v_p1, new_v_p2, new_v_p3], dim=1)

                v = v_next / torch.norm(v_next, dim=1, keepdim=True)

                all_X.append(v[:, :dim])

        self.debug = False

        if coeff_only:
            return None, coeffs_list, None
        
        return v[:, :dim], coeffs_list, torch.stack(all_X), input
    
class EigsEmbedding(nn.Module):
    def __init__(self, base_model, eigs_dim, input_dim=5, args=None):
        super(EigsEmbedding, self).__init__()
        self.base_model = base_model
        self.eigs_dim = eigs_dim
        self.args = args
        self.combinator_input_dim = eigs_dim

        self.combinator = KPlusL2MLP(self.combinator_input_dim, k=args.test_k_idx)

        self.input_dim = input_dim
        self.debug = True

    def forward(self, all_eigs_input, A, args, rand_proj=None, theta=None, train=True, tmp_norm=None, approx_inference=True, coeff_only=False, pad_method='mid', full_dim=True, actual_iters=None):
        if all_eigs_input.dim() == 1:
            all_eigs_input = all_eigs_input.unsqueeze(0)
        if A.dim() == 1:
            A = A.unsqueeze(0)

        if approx_inference:
            combination = torch.abs(self.combinator(all_eigs_input, pad_method=pad_method, full_dim=full_dim))
            lb, ub = combination[:, : args.test_k_idx], combination[:, -4:]

            input_l = torch.min(torch.abs(lb), dim=1).values
            input_r = torch.sort(torch.abs(ub), descending=True, dim=1).values
            
            input_values_left = torch.concat([input_l.unsqueeze(1), input_r], dim=1)
            input_values = torch.concat([input_values_left, torch.zeros_like(input_values_left)], dim=1)
        else:
            input_l = torch.abs(A[:, args.test_k_idx])
            input_r = torch.abs(A[:, args.test_l_idx : args.test_l_idx + 4])

            input_values_left = torch.concat([input_l.unsqueeze(1), input_r], dim=1)
            input_values_right = A[:, -input_values_left.shape[-1] :]
            input_values = torch.concat([input_values_left, input_values_right], dim=1)

        X_curr, coeffs_list, all_X = self.base_model(A, rand_proj, theta, train=train, approx_eigs=input_values, tmp_norm=tmp_norm, coeff_only=coeff_only, actual_iters=actual_iters)

        return X_curr, coeffs_list, all_X, input_values

# Backward-compatible names used by older scripts and checkpoints.
DeepRecurredModel = EigsBackbone
DeepUnrolledModelAdapter = EigsInputAdapter
DeepUnrolledModelCombine = EigsEmbedding
