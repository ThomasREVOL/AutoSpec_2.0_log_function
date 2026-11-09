"""report_backbones.py's plateau boundary and plateau.json comparison, and load_models' index check (8 November 2026).
Needs the edits of sessions/tasks/2026-11-08_report_fixes.md."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
for d in (REPOSITORY_ROOT / 'src', REPOSITORY_ROOT / 'phase1_logm' / 'tools', REPOSITORY_ROOT / 'phase1_logm' / 'tools' / 'step1',
          REPOSITORY_ROOT / 'phase1_logm' / 'tools' / 'inference'):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import report_backbones  # noqa: E402


def write_log(path, cooldown_line=None, boundary_lr=5e-5):
    """20 epochs at 5e-4, then epoch 20 at boundary_lr printed with 6 decimals, then 9 epochs at 1e-6."""
    lines = ['Base-line: Neumann Residual Error Mean: 0.9 | Chebyshev Residual Error Mean: 0.8 | '
             'Chebyshev Log Improvement: 11.97']
    for e in range(30):
        lr = 5e-4 if e < 20 else (boundary_lr if e == 20 else 1e-6)
        v = 1000.0 + e
        lines.append('Training Step %d | Epoch %4d | Loss: 1.0 | LR: %.6f' % (e, e, lr))
        lines.append('Evaluation: Epoch %4d | Loss: 1.0 | Residual Log Improvement (objective): %.6f # Failure cases: 0/640' % (e, v))
        lines.append('Held-out Evaluation: Epoch %4d | Residual Log Improvement (objective): %.6f # Failure cases: 0/640' % (e, v))
    if cooldown_line is not None:
        lines.append('Plateau: epochs %d to 29 (%d evaluations; the cool-down starts at epoch %d), 0 collapses | median model: '
                     'epoch 0, held-out 0 | usable: True' % (cooldown_line + (30 - cooldown_line) // 2,
                                                             30 - cooldown_line - (30 - cooldown_line) // 2, cooldown_line))
    Path(path).write_text('\n'.join(lines) + '\n')


class TestCooldown(unittest.TestCase):
    def test_learning_rate_rounding_misses_the_boundary(self):
        # a true lr of 4.9999e-5 prints as 0.000050, which is not below a tenth of 5e-4
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'quadratic_x_seed_1_stdout.log')
            write_log(p, cooldown_line=None, boundary_lr=4.9999e-5)
            self.assertEqual(report_backbones.read_run(p)['cooldown_first_epoch'], 21)

    def test_the_trainer_boundary_is_used_when_logged(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'quadratic_x_seed_1_stdout.log')
            write_log(p, cooldown_line=20, boundary_lr=4.9999e-5)
            v = report_backbones.read_run(p)
            self.assertEqual(v['cooldown_first_epoch'], 20)
            self.assertEqual(v['first_epoch'], 25)

    def test_copied_plateau_json_is_compared(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'quadratic_x_seed_1_stdout.log')
            write_log(p, cooldown_line=20)
            v = report_backbones.read_run(p)
            saved = dict(usable=v['usable'], median_epoch=v['median_epoch'], took_off=v['took_off'])
            Path(os.path.join(d, 'quadratic_x_seed_1_plateau.json')).write_text(json.dumps(saved))
            self.assertTrue(report_backbones.read_run(p)['agrees'])
            saved['median_epoch'] += 1
            Path(os.path.join(d, 'quadratic_x_seed_1_plateau.json')).write_text(json.dumps(saved))
            self.assertFalse(report_backbones.read_run(p)['agrees'])


class TestLoadModels(unittest.TestCase):
    def test_a_model_missing_from_the_index_fails_loudly(self):
        import matrix_product_baselines as M
        with tempfile.TemporaryDirectory() as d:
            Path(os.path.join(d, 'quadratic_x_seed_1_plateau_model.pth')).write_bytes(b'')
            Path(os.path.join(d, 'index.txt')).write_text('1 checkpoints/iter_10_quadratic_exact_norm_aq/seed_1\n')
            with self.assertRaises(SystemExit):
                M.load_models([d])


if __name__ == '__main__':
    unittest.main()
