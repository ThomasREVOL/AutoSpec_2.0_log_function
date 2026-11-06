import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch


# Make repository src/ imports available when tests are run from the root.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPOSITORY_ROOT / 'src'
INFERENCE_DIR = REPOSITORY_ROOT / 'phase1_logm' / 'tools' / 'inference'

for d in (SRC_DIR, INFERENCE_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))


from model.logm_model import NUM_LINEAR, QuadraticBackbone
from dense_precision import load_model


STATE_DIM = 11                      # 2 * input_dim + 1 with input_dim = 5


def hidden_width(model):
    return model.iterative_mlps[0].mlp[0].weight.shape[0]


def build(mlp_block, hid_dim, seed=0):
    torch.manual_seed(seed)
    return QuadraticBackbone(T=3, hid_dim=hid_dim, input_dim=5, mlp_block=mlp_block, transition='quadratic',
                             state_norm='exact')


class CoefficientBlockTests(unittest.TestCase):
    """
    Tests for the coefficient network's width: relu_mlp_norm ignores hid_dim, relu_mlp_norm_hid uses it
    (src/model/modules.py), and load_model rebuilds either from a checkpoint.
    """

    def test_relu_mlp_norm_ignores_hid_dim(self):
        # every run so far: the hidden layer has state_dim units whatever --hid_dim says
        for hid_dim in (16, 64):
            self.assertEqual(hidden_width(build('relu_mlp_norm', hid_dim)), STATE_DIM)

    def test_relu_mlp_norm_hid_uses_hid_dim(self):
        model = build('relu_mlp_norm_hid', 64)
        self.assertEqual(hidden_width(model), 64)
        eigs = torch.sort(torch.rand(4, 50) * 0.9 + 0.1, descending=True).values
        P, coeffs, _ = model(eigs, model_input=None, normalize=True)
        self.assertEqual(coeffs[0].shape, (4, 13))
        self.assertTrue(bool(torch.isfinite(P).all()))
        for mlp in model.iterative_mlps:                     # the new coefficients start at zero, as before
            self.assertTrue(bool((mlp.mlp[-1].weight[NUM_LINEAR:] == 0).all()))
            self.assertTrue(bool((mlp.mlp[-1].bias[NUM_LINEAR:] == 0).all()))

    def test_at_state_dim_the_two_blocks_are_the_same_network(self):
        a, b = build('relu_mlp_norm', 16, seed=3), build('relu_mlp_norm_hid', STATE_DIM, seed=3)
        for (na, pa), (nb, pb) in zip(a.state_dict().items(), b.state_dict().items()):
            self.assertEqual(na, nb)
            self.assertTrue(torch.equal(pa, pb), na)

    def test_load_model_rebuilds_each_width(self):
        eigs = torch.sort(torch.rand(4, 50, dtype=torch.float64) * 0.9 + 0.1, descending=True).values
        with tempfile.TemporaryDirectory() as tmp:
            for block, hid_dim in (('relu_mlp_norm', 16), ('relu_mlp_norm_hid', 64), ('relu_mlp_norm_hid', 32)):
                model = build(block, hid_dim).eval()          # float32, as the trained checkpoints
                with torch.no_grad():
                    for mlp in model.iterative_mlps:          # make the new coefficients active
                        mlp.mlp[-1].weight[NUM_LINEAR:].normal_(0, 0.1)
                path = os.path.join(tmp, 'quadratic_test.pth')
                torch.save(model.state_dict(), path)
                model = model.double()                       # load_model returns the model in float64
                loaded, transition = load_model(path, 'exact')
                self.assertEqual(transition, 'quadratic')
                self.assertEqual(hidden_width(loaded), hidden_width(model))
                with torch.no_grad():
                    _, c1, _ = model(eigs, model_input=None, coeff_only=True)
                    _, c2, _ = loaded(eigs, model_input=None, coeff_only=True)
                for x, y in zip(c1, c2):
                    self.assertTrue(torch.equal(x, y))


if __name__ == '__main__':
    unittest.main()
