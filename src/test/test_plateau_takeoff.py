"""The take-off condition of the Phase 1 usability rule (src/utils/plateau.py, 7 November 2026), and the reading of it
in phase1_logm/tools/report_backbones.py. Needs the take-off edits applied (judge's takeoff argument)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
for d in (REPOSITORY_ROOT / 'src', REPOSITORY_ROOT / 'phase1_logm' / 'tools'):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from utils.plateau import judge  # noqa: E402
import report_backbones  # noqa: E402

# a cool-down of 10 epochs: the plateau is its second half, epochs 105 to 109
EPOCHS = list(range(100, 110))


def run(held, sel=None):
    """Cool-down lists whose plateau holds the given held-out values (selection equal to held-out unless given)."""
    held = [50.0] * 5 + list(held)
    return EPOCHS, list(sel) if sel is not None else held, held


class TestJudge(unittest.TestCase):
    def test_default_is_the_collapse_rule(self):
        # a run that never took off (the stuck seed's level) and has no collapse: usable under the old rule
        v = judge(*run([7.1, 7.2, 7.3, 7.0, 7.2]))
        self.assertTrue(v['usable'])
        self.assertIsNone(v['takeoff_line'])
        self.assertIsNone(v['took_off'])
        v = judge(*run([7.1, -1.0, 7.3, 7.0, 7.2]))
        self.assertFalse(v['usable'])
        self.assertEqual(v['collapses'], 1)

    def test_default_returns_the_old_fields_unchanged(self):
        e, s, h = run([900.0, 950.0, 1000.0, 1050.0, 1100.0], sel=[50.0] * 5 + [910.0, 940.0, 990.0, 1060.0, 1090.0])
        v = judge(e, s, h)
        self.assertEqual((v['median_epoch'], v['median_selection'], v['median_held_out'], v['index']), (107, 990.0, 1000.0, 7))
        self.assertEqual((v['first_epoch'], v['last_epoch'], v['evaluations'], v['cooldown_first_epoch']), (105, 109, 5, 100))

    def test_below_the_line_is_not_usable(self):
        v = judge(*run([7.1, 7.2, 7.3, 7.0, 7.2]), takeoff=11.97)
        self.assertFalse(v['usable'])
        self.assertFalse(v['took_off'])
        self.assertEqual(v['collapses'], 0)
        self.assertEqual(v['takeoff_line'], 11.97)

    def test_above_the_line_is_usable(self):
        v = judge(*run([900.0, 950.0, 1000.0, 1050.0, 1100.0]), takeoff=11.97)
        self.assertTrue(v['usable'])
        self.assertTrue(v['took_off'])

    def test_line_judges_the_median_model_only(self):
        # most plateau evaluations below the line, but the median model (chosen on the selection half) is above it
        v = judge(*run([5.0, 6.0, 20.0, 8.0, 9.0], sel=[50.0] * 5 + [1.0, 2.0, 3.0, 4.0, 5.0]), takeoff=12.0)
        self.assertEqual(v['median_held_out'], 20.0)
        self.assertTrue(v['took_off'])
        self.assertTrue(v['usable'])

    def test_both_reasons_are_kept_apart(self):
        v = judge(*run([7.1, -1.0, 7.3, 7.0, 7.2]), takeoff=11.97)
        self.assertFalse(v['usable'])
        self.assertEqual(v['collapses'], 1)
        self.assertFalse(v['took_off'])
        # a collapse with a median model above the line: not usable, but it took off
        v = judge(*run([900.0, -1.0, 1000.0, 1050.0, 1100.0]), takeoff=11.97)
        self.assertFalse(v['usable'])
        self.assertTrue(v['took_off'])

    def test_empty_plateau(self):
        v = judge([], [], [], takeoff=11.97)
        self.assertFalse(v['usable'])
        self.assertIsNone(v['took_off'])
        self.assertEqual(v['takeoff_line'], 11.97)


def write_log(path, held, cheb_selection=11.97, cheb_held=None):
    """A minimal trainer stdout.log: 20 epochs, the learning rate falling to a cool-down over the last 10."""
    lines = ['Base-line: Neumann Residual Error Mean: 0.9 | Chebyshev Residual Error Mean: 0.8 | '
             'Chebyshev Log Improvement: %.6f' % cheb_selection]
    if cheb_held is not None:
        lines.append('Take-off line (Chebyshev of degree 10 on the held-out half): %.6f' % cheb_held)
    for e in range(20):
        lr = 5e-4 if e < 10 else 1e-6
        v = 1000.0 if e < 10 else held
        lines.append('Training Step %d | Epoch %4d | Loss: 1.0 | LR: %g' % (e, e, lr))
        lines.append('Evaluation: Epoch %4d | Loss: 1.0 | Residual Log Improvement (objective): %.6f # Failure cases: 0/640'
                     % (e, v))
        lines.append('Held-out Evaluation: Epoch %4d | Residual Log Improvement (objective): %.6f # Failure cases: 0/640'
                     % (e, v))
    Path(path).write_text('\n'.join(lines) + '\n')


class TestReport(unittest.TestCase):
    def test_quadratic_log_without_held_out_line_uses_the_selection_value(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'quadratic_e1300_seed_8100_stdout.log')
            write_log(p, held=7.2)
            v = report_backbones.read_run(p)
            self.assertEqual(v['takeoff_line'], 11.97)
            self.assertFalse(v['took_off'])
            self.assertFalse(v['usable'])
            self.assertEqual(report_backbones.verdict_text(v), 'NOT usable (no take-off)')

    def test_quadratic_log_with_held_out_line_uses_it(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'quadratic_e1300_seed_8000_stdout.log')
            write_log(p, held=12.0, cheb_selection=11.97, cheb_held=12.5)
            v = report_backbones.read_run(p)
            self.assertEqual(v['takeoff_line'], 12.5)
            self.assertFalse(v['took_off'])

    def test_linear_arm_keeps_the_old_rule(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'linear_shift_0.0_seed_6000_stdout.log')
            write_log(p, held=9.9)
            v = report_backbones.read_run(p)
            self.assertIsNone(v['took_off'])
            self.assertTrue(v['usable'])

    def test_reliability_reasons(self):
        vs = [dict(collapses=0, took_off=False), dict(collapses=3, took_off=True), dict(collapses=0, took_off=True)]
        self.assertEqual(report_backbones.reasons(vs), '   (1 with collapses; 1 did not take off)')
        self.assertEqual(report_backbones.reasons(vs[2:]), '')


if __name__ == '__main__':
    unittest.main()
