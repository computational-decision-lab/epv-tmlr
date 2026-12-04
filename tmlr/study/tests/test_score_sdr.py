import importlib.util
import pathlib
import sys
import unittest

import numpy as np

from study.score_sdr import score_sdr_select


ROOT_SOURCE = pathlib.Path(__file__).resolve().parents[3] / "epv_eval" / "core" / "selective_risk.py"


def original_score_sdr():
    spec = importlib.util.spec_from_file_location("original_selective_risk", ROOT_SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load original selective-risk module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.score_sdr_select


class ScoreSDRTest(unittest.TestCase):
    def test_empty_inputs_have_no_selected_items(self):
        result = score_sdr_select([], [], [0.1, 0.2], alpha=0.1)
        np.testing.assert_array_equal(result.evalues, [0.0, 0.0])
        np.testing.assert_array_equal(result.selected, [False, False])
        self.assertTrue(np.isinf(result.ebh_threshold))

    def test_registered_discovery_fixture(self):
        rng = np.random.default_rng(42)
        calibration = rng.random(50)
        losses = (rng.random(50) < 0.01).astype(int)
        test = rng.random(30)
        result = score_sdr_select(calibration, losses, test, alpha=0.1)
        self.assertEqual(int(losses.sum()), 1)
        np.testing.assert_array_equal(result.selected, np.ones(30, dtype=bool))
        np.testing.assert_array_equal(result.evalues, np.full(30, 25.5))
        self.assertEqual(result.ebh_threshold, 10.0)

    def test_input_validation_and_lower_score_direction(self):
        with self.assertRaisesRegex(ValueError, "equal length"):
            score_sdr_select([0.1], [], [0.1], alpha=0.1)
        with self.assertRaisesRegex(ValueError, "finite"):
            score_sdr_select([float("nan")], [0], [0.1], alpha=0.1)
        with self.assertRaisesRegex(ValueError, "binary"):
            score_sdr_select([0.1], [2], [0.1], alpha=0.1)

    @unittest.skipUnless(ROOT_SOURCE.is_file(), "original evaluation source is outside the portable release")
    def test_port_matches_original_paper_evaluation_code(self):
        original = original_score_sdr()
        rng = np.random.default_rng(20261202)
        for case in range(20):
            n = 1 + case % 17
            m = 1 + (case * 7) % 19
            calibration = rng.integers(0, 6, size=n).astype(float) / 5.0
            losses = rng.integers(0, 2, size=n)
            test = rng.integers(0, 6, size=m).astype(float) / 5.0
            alpha = (1 + case % 8) / 10.0
            gamma = None if case % 2 == 0 else 0.03 + 0.07 * (case % 5)
            with self.subTest(case=case):
                expected = original(calibration, losses, test, alpha=alpha, gamma=gamma)
                observed = score_sdr_select(calibration, losses, test, alpha=alpha, gamma=gamma)
                np.testing.assert_allclose(observed.evalues, expected.evalues, equal_nan=True)
                np.testing.assert_array_equal(observed.selected, expected.selected)
                self.assertEqual(observed.ebh_threshold, expected.ebh_threshold)


if __name__ == "__main__":
    unittest.main()
