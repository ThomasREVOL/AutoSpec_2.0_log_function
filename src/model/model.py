import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
import sys
import argparse
import math

from .modules import TwoLayerReluMLP, OneLayerMLP, LearnableNormalize, TwoLayerReluMLPwithNorm, EigsApproxMLP, OneLayerMLPwithNorm

# use cuda if available
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

mlp_block_dict = {
    'mlp': OneLayerMLP,
    'relu_mlp': TwoLayerReluMLP,
    'mlp_norm': OneLayerMLPwithNorm,
    'relu_mlp_norm': TwoLayerReluMLPwithNorm,
}

def aq_norm(tmp, rand_proj, theta):
    """ Compute the AQ norm of the input tensor tmp with respect to the random projection rand_proj and the orthogonal matrix theta.
    Args:
        tmp (torch.Tensor): Input tensor of shape (batch_size, n), representing a batch of diagonal matrices.
        rand_proj (torch.Tensor): Random projection matrix of shape (batch_size, n, m).
        theta (torch.Tensor): Orthogonal matrix of shape (batch_size, m, m).
    Returns:
        torch.Tensor: The AQ norm of the input tensor tmp.
    """

    AO = tmp.unsqueeze(-1) * rand_proj
    tAO = torch.einsum("bik,bkj->bij", theta.transpose(1, 2), AO)
    Q_sk, R_sk = torch.linalg.qr(tAO, mode='reduced')
    assert Q_sk.shape == tAO.shape, f"Q sketch shape: {Q_sk.shape}, tAO shape: {tAO.shape}"

    # compute B = (A X_curr \Omega)^T (A X_curr \Omega) and cholesky decomp of B, here X_curr = A
    B_r = (tmp ** 2).unsqueeze(-1) * rand_proj  
    B = torch.einsum('ijk,ikl->ijl', B_r.transpose(1, 2), B_r) # (\Omega @ X_curr @ A)^T (\Omega @ X_curr @ A)
    # L = torch.linalg.cholesky(B)    # lower tiangular matrix, B = L L^T

    lam, U = torch.linalg.eigh(B)  # B = U diag(lam) U^T, lam is the eigenvalues, U is the eigenvectors
    L_ = torch.sqrt(lam).unsqueeze(-1) * U.transpose(1, 2)

    # solve L^T R^{sk}-1
    # LRsk_inv = torch.linalg.solve_triangular(R_sk, L.transpose(1, 2), upper=True, left=False) # R and L_T are both upper triangular matrices
    LRsk_inv = torch.linalg.solve(R_sk, L_, left=False)
    tmp_norm = torch.linalg.norm(LRsk_inv, ord=2, dim=(1, 2))

    return tmp_norm

class DeepRecurredModelLinsolve(nn.Module):
    def __init__(self, m, T, num_coeffs, hid_dim=64, norm='aq_norm', input_dim=5, num_layers=3, mlp_block='mlp', input_values='ori_svals', init_process=False, recurr_len=2, input_coeffs=False):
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

        self.init_process = LearnableNormalize(self.state_dim, eps=1e-6) if init_process else None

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

        if self.init_process is not None:
            input = self.init_process(input)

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

            for t in range(num_actual_iters):
                ind = t
                    
                coeffs = coeffs_list[ind]
                gamma, eta, alpha, beta = coeffs[:, 0].unsqueeze(1), coeffs[:, 1].unsqueeze(1), coeffs[:, 2].unsqueeze(1), coeffs[:, 3].unsqueeze(1)
                norm_factor = torch.abs(coeffs[:, 4].unsqueeze(1))
                gamma, eta, alpha, beta = gamma / (norm_factor + 1e-8), eta / (norm_factor + 1e-8), alpha / (norm_factor + 1e-8), beta / (norm_factor + 1e-8)

                if self.num_coeffs > 4:
                    rho = coeffs[:, 5].unsqueeze(1)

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

    def load_from_partial_ckpt(self, state_dict):
        for name, param in self.named_parameters():
            if name in state_dict:
                param.data.copy_(state_dict[name])
                print(f"=====> Loaded parameter: {name} from checkpoint.")
                # param.requires_grad = False
                # self.requires_grad_dict[name] = False
            else:
                print(f"=====> Parameter: {name} not found in checkpoint. Using initialized value.")
                # self.requires_grad_dict[name] = True

class DeepUnrolledModelCombineLinsolve(nn.Module):
    def __init__(self, base_model, eigs_dim, input_dim=5, args=None, shift_lambda=0):
        super(DeepUnrolledModelCombineLinsolve, self).__init__()
        self.base_model = base_model
        self.eigs_dim = eigs_dim
        self.args = args
        self.combinator_input_dim = eigs_dim
        self.shift_lambda = shift_lambda

        self.combinator = EigsApproxMLP(self.combinator_input_dim, k=base_model.input_dim)

        self.input_dim = input_dim
        self.debug = True

    def forward(self, all_eigs_input, A, rand_proj, theta, args, train=True, tmp_norm=None, approx_inference=True, coeff_only=False, pad_method='mid', full_dim=True, actual_iters=None, normalize=True):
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