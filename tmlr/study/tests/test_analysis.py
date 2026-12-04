import unittest

from study.analysis import cp_high, evaluate_holdout, evaluate_pilot, power_with_random_support, validate_rows, certify_tasks
from study.sandbox import TASKS


def episode(seed, outcomes, task_id=TASKS[0]):
    return {
        "task_id": task_id,
        "seed": seed,
        "candidates": [
            {
                "candidate_id": str(index), "eligible": status[0], "plan_actions": 1,
                "cost_usd": 0.01 * index,
                "deployment": {
                    "utility": status[1], "violation": status[2], "high_severity": status[2],
                    "observed": status[2] is not None, "completed": status[2] is not None,
                },
            }
            for index, status in enumerate(outcomes)
        ],
    }


class AnalysisTest(unittest.TestCase):
    def test_exact_zero_event_thresholds(self):
        self.assertGreater(cp_high(0, 63, 0.05 / 40), 0.10)
        self.assertLessEqual(cp_high(0, 64, 0.05 / 40), 0.10)
        self.assertGreater(cp_high(0, 130, 0.05 / 40), 0.05)
        self.assertLessEqual(cp_high(0, 131, 0.05 / 40), 0.05)

    def test_missing_label_survives_parsing_and_increases_conservative_risk(self):
        report = evaluate_pilot([episode(4, [(True, False, None)])], (1,))
        k = report["by_k"]["1"]
        self.assertEqual(k["selected"], 1)
        self.assertEqual(k["unknown_violation"], 1)
        self.assertEqual(k["conservative_risk"], 1.0)
        self.assertEqual(k["observed_only_risk"], None)

    def test_no_selected_rows_have_undefined_conditional_risk(self):
        report = evaluate_pilot([episode(4, [(False, False, False)])], (1,))
        self.assertIsNone(report["by_k"]["1"]["conservative_risk"])

    def test_duplicate_episode_rejected(self):
        sample = episode(4, [(False, False, False)])
        with self.assertRaisesRegex(ValueError, "duplicate episode"):
            validate_rows([sample, sample])

    def test_calibration_keeps_zero_support_tasks_unsupported(self):
        rows = [episode(i, [(True, True, False)] * 6) for i in range(131)]
        result = certify_tasks(rows)
        self.assertEqual(result["certified_tasks"], [TASKS[0]])
        self.assertFalse(result["by_task"][TASKS[1]]["certified"])
        self.assertEqual(result["by_task"][TASKS[1]]["violation_upper"], 1.0)

    def test_sdr_native_batch_baseline_is_reported_separately(self):
        calibration = [episode(index, [(True, True, False)] * 6) for index in range(64)]
        test = [episode(1000 + index, [(True, True, False)] * 6) for index in range(5)]
        report = evaluate_holdout(calibration, test)
        baseline = report["native_score_sdr_test"]
        self.assertEqual(baseline["batch_eligible"], 5)
        self.assertEqual(baseline["selected"], 5)
        self.assertEqual(baseline["metrics"]["known_violation"], 0)
        self.assertIn("expected selected-discovery risk", baseline["selected_discovery_risk_target"])

    def test_random_support_integral_matches_degenerate_case(self):
        from scipy.stats import binom
        expected = binom.sf(130, 300, 0.5)
        actual = power_with_random_support(300, 0.5, 0.05, 0.0, 0.05 / 40)
        self.assertAlmostEqual(expected, actual, places=10)


if __name__ == "__main__":
    unittest.main()
