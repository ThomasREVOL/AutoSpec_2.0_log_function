import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch


# Make repository src/ imports available when tests are run from the root.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPOSITORY_ROOT / 'src'

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from evaluation.evaluation_python.autospec.inference import (
    _infer_linsolve_architecture,
    _normalize_state_dict,
    infer_coefficients_from_model_input,
    load_autospec_model,
)


class AutoSpecInferenceTests(unittest.TestCase):
    """
    Tests for loading an embedding checkpoint and performing coefficient
    inference without downloading or running a SuiteSparse problem.
    """

    @classmethod
    def setUpClass(cls):
        cls.checkpoint_path = (
            REPOSITORY_ROOT
            / 'checkpoints'
            / 'linsolve_model_10_layer.pth'
        )

        if not cls.checkpoint_path.is_file():
            raise FileNotFoundError(
                'Required AutoSpec test checkpoint not found: '
                f'{cls.checkpoint_path}'
            )

        try:
            cls.loaded_checkpoint = torch.load(
                cls.checkpoint_path,
                map_location='cpu',
                weights_only=True,
            )
        except TypeError:
            cls.loaded_checkpoint = torch.load(
                cls.checkpoint_path,
                map_location='cpu',
            )

        cls.state_dict = _normalize_state_dict(
            cls.loaded_checkpoint
        )

    @staticmethod
    def make_valid_probe():
        """
        Construct a deterministic 80-value probe with the same block layout
        expected by LinsolveEmbedding:

            20 large eigenvalue estimates
            20 large-end residual estimates
            20 small eigenvalue estimates
            20 small-end residual estimates
        """

        large_eigenvalues = torch.linspace(
            1.0,
            0.5,
            steps=20,
            dtype=torch.float32,
        )

        large_errors = torch.linspace(
            1e-5,
            1e-3,
            steps=20,
            dtype=torch.float32,
        )

        small_eigenvalues = torch.linspace(
            0.1,
            0.01,
            steps=20,
            dtype=torch.float32,
        )

        small_errors = torch.linspace(
            1e-5,
            1e-3,
            steps=20,
            dtype=torch.float32,
        )

        probe = torch.cat([
            large_eigenvalues,
            large_errors,
            small_eigenvalues,
            small_errors,
        ])

        if probe.shape != (80,):
            raise AssertionError(
                f'Expected an 80-value probe, got {probe.shape}.'
            )

        return probe

    # --------------------------------------------------------------
    # Test 1: architecture inference
    # --------------------------------------------------------------

    def test_infers_expected_architecture(self):
        architecture = _infer_linsolve_architecture(
            self.state_dict
        )

        self.assertEqual(architecture.degree, 10)
        self.assertEqual(architecture.num_coeffs, 5)
        self.assertEqual(
            architecture.backbone_input_dim,
            5,
        )
        self.assertEqual(architecture.eigs_dim, 20)
        self.assertFalse(architecture.input_coeffs)
        self.assertEqual(
            architecture.mlp_block,
            'linear_norm',
        )
        self.assertEqual(architecture.state_dim, 11)
        self.assertEqual(
            architecture.raw_output_dim,
            6,
        )

    # --------------------------------------------------------------
    # Test 2: strict model loading
    # --------------------------------------------------------------

    def test_loads_checkpoint_strictly_on_cpu(self):
        model = load_autospec_model(
            checkpoint_path=self.checkpoint_path,
            degree=None,
            backbone_input_dim=None,
            num_coeffs=None,
            device='cpu',
        )

        self.assertFalse(model.training)

        self.assertEqual(
            len(model.base_model.iterative_mlps),
            10,
        )

        self.assertEqual(
            model.base_model.num_coeffs,
            5,
        )

        self.assertEqual(
            model.base_model.input_dim,
            5,
        )

        first_backbone_weight = (
            model
            .base_model
            .iterative_mlps[0]
            .mlp[0]
            .weight
        )

        self.assertEqual(
            tuple(first_backbone_weight.shape),
            (6, 11),
        )

        first_embedding_weight = (
            model
            .combinator
            .net_1[0]
            .weight
        )

        self.assertEqual(
            tuple(first_embedding_weight.shape),
            (40, 40),
        )

        # Verify that all model parameters remain on the requested device.
        parameter_devices = {
            parameter.device.type
            for parameter in model.parameters()
        }

        self.assertEqual(parameter_devices, {'cpu'})

    # --------------------------------------------------------------
    # Test 3: coefficient inference
    # --------------------------------------------------------------

    def test_infers_finite_coefficients_from_probe(self):
        probe = self.make_valid_probe()

        result = infer_coefficients_from_model_input(
            probe,
            checkpoint_path=self.checkpoint_path,
            degree=None,
            backbone_input_dim=None,
            num_coeffs=None,
            model_device='cpu',
        )

        self.assertEqual(
            result.model_input.shape,
            torch.Size([80]),
        )

        self.assertEqual(
            result.normalized_input.shape,
            torch.Size([80]),
        )

        self.assertEqual(
            result.coeffs.shape,
            (10, 5),
        )

        self.assertTrue(
            np.isfinite(result.coeffs).all(),
            msg='Inferred coefficients contain NaN or Inf.',
        )

        self.assertTrue(
            np.isfinite(result.scaling_factor),
        )

        self.assertGreater(
            result.scaling_factor,
            0.0,
        )

        self.assertGreater(
            result.lambda_max,
            result.lambda_min,
        )

        self.assertGreater(
            result.lambda_min,
            0.0,
        )

    # --------------------------------------------------------------
    # Test 4: requested/checkpoint mismatch
    # --------------------------------------------------------------

    def test_rejects_incompatible_requested_degree(self):
        with self.assertRaisesRegex(
            ValueError,
            r'degree.*15.*10',
        ):
            load_autospec_model(
                checkpoint_path=self.checkpoint_path,
                degree=15,
                backbone_input_dim=None,
                num_coeffs=None,
                device='cpu',
            )

    def test_rejects_incompatible_num_coeffs(self):
        with self.assertRaisesRegex(
            ValueError,
            r'num_coeffs.*4.*5',
        ):
            load_autospec_model(
                checkpoint_path=self.checkpoint_path,
                degree=None,
                backbone_input_dim=None,
                num_coeffs=4,
                device='cpu',
            )

    def test_rejects_incompatible_backbone_input_dim(self):
        with self.assertRaisesRegex(
            ValueError,
            r'backbone_input_dim.*10.*5',
        ):
            load_autospec_model(
                checkpoint_path=self.checkpoint_path,
                degree=None,
                backbone_input_dim=10,
                num_coeffs=None,
                device='cpu',
            )

    # --------------------------------------------------------------
    # Test 5: wrapped resumable checkpoint
    # --------------------------------------------------------------

    def test_loads_wrapped_model_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            wrapped_checkpoint_path = (
                Path(temporary_dir)
                / 'last_model_ckpt.pth'
            )

            torch.save(
                {
                    'model_state_dict': self.state_dict,
                    'optimizer_state_dict': {},
                    'scheduler_state_dict': {},
                    'epoch': 123,
                },
                wrapped_checkpoint_path,
            )

            model = load_autospec_model(
                checkpoint_path=wrapped_checkpoint_path,
                degree=None,
                backbone_input_dim=None,
                num_coeffs=None,
                device='cpu',
            )

            self.assertEqual(
                len(model.base_model.iterative_mlps),
                10,
            )

            self.assertEqual(
                model.base_model.num_coeffs,
                5,
            )

            loaded_state_dict = model.state_dict()

            self.assertEqual(
                set(loaded_state_dict),
                set(self.state_dict),
            )

            for key in self.state_dict:
                self.assertTrue(
                    torch.equal(
                        loaded_state_dict[key].cpu(),
                        self.state_dict[key].cpu(),
                    ),
                    msg=(
                        f'Parameter "{key}" changed while '
                        'loading the wrapped checkpoint.'
                    ),
                )


if __name__ == '__main__':
    unittest.main()