import math

import torch
import torch.nn as nn


class LinsolveEmbeddingLayer(nn.Module):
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

        x_1, x_2 = x[:, : x.shape[-1] // 2], x[:, x.shape[-1] // 2:]
        return self.net_1(x_1), self.net_2(x_2)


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


class LinearwithNorm(nn.Module):
    def __init__(self, state_dim, hid_dim=None, num_coeffs=3):
        """
        This MLP produces the update coefficients given the latent representation of A and current state.
        Output: [eta, alpha, beta] for this iteration.
        """
        super(LinearwithNorm, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(state_dim, num_coeffs + 1),
        )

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
            nn.Linear(state_dim, num_coeffs + 1),
        )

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


class TwoLayerReluMLPwithNormHid(nn.Module):
    def __init__(self, state_dim, hid_dim=None, num_coeffs=3):
        """
        TwoLayerReluMLPwithNorm with a hidden layer of hid_dim units. That block ignores hid_dim: its hidden layer has
        state_dim units. Same initialization; with hid_dim None or state_dim the two are the same network.
        Output: num_coeffs + 1 values, as TwoLayerReluMLPwithNorm.
        """
        super(TwoLayerReluMLPwithNormHid, self).__init__()
        if hid_dim is None:
            hid_dim = state_dim
        self.mlp = nn.Sequential(
            nn.Linear(state_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, num_coeffs + 1),
        )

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



class TwoLayerReluMLP(nn.Module):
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

class EigsEmbeddingLayer(nn.Module):
    def __init__(self, in_features, k=10):
        super().__init__()
        self.k = k
        self.in_features = in_features
        self.in_dim = in_features * 2
        self.hid_dim = self.in_dim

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

        # self.net = nn.Sequential(
        #     nn.Linear(self.in_dim, self.hid_dim, bias=False),
        #     nn.GELU(),
        #     nn.Linear(self.hid_dim, 5, bias=False)
        # )

        self.init_modules()

    def init_modules(self):
        # for module in [self.net]:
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

    def forward(self, x):
        
        # assert x.shape[-1] == self.in_dim, f"Input shape {x.shape} does not match expected {self.in_dim}"
        return torch.concat((self.net_1(x), self.net_2(x)), dim=-1)
        # return self.net(x)