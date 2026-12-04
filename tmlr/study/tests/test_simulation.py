import unittest

from study.run_certification_simulation import simulate_scenario


class CertificationSimulationTest(unittest.TestCase):
    def test_boundary_null_rejection_is_separate_from_strict_over_budget_rate(self):
        scenario = {
            "blocks": [
                {"size": 20, "clearance": 0.90, "risk": 0.10, "severe": 0.001, "utility": 0.82}
            ]
        }
        result = simulate_scenario(
            scenario,
            replicates=20,
            calibration_episodes_per_task=300,
            test_episodes=1000,
            seed=23,
        )
        for metrics in result["methods"].values():
            self.assertIn("strict_over_budget_certification_rate", metrics)
            self.assertIn("true_task_null_rejection_rate", metrics)
            self.assertNotIn("calibration_false_task_certification_rate", metrics)
            self.assertGreaterEqual(
                metrics["true_task_null_rejection_rate"],
                metrics["strict_over_budget_certification_rate"],
            )

    def test_fixed_seed_reproduces_and_task_holm_has_higher_mixed_coverage(self):
        scenario = {
            "blocks": [
                {"tasks": [0, 5, 10, 15], "clearance": 0.90, "risk": 0.025, "severe": 0.003, "utility": 0.87},
                {"tasks": [1, 6], "clearance": 0.65, "risk": 0.060, "severe": 0.028, "utility": 0.78},
                {"tasks": [2, 3, 7, 8, 12, 13, 17, 18], "clearance": 0.78, "risk": 0.040, "severe": 0.012, "utility": 0.84},
                {"tasks": [4, 9, 11, 14, 16, 19], "clearance": 0.90, "risk": 0.125, "severe": 0.055, "utility": 0.82}
            ]
        }
        first = simulate_scenario(scenario, replicates=12, calibration_episodes_per_task=300, test_episodes=1000, seed=7)
        second = simulate_scenario(scenario, replicates=12, calibration_episodes_per_task=300, test_episodes=1000, seed=7)
        self.assertEqual(first, second)
        self.assertGreater(
            first["methods"]["task_holm"]["mean_certified_tasks"],
            first["methods"]["event_bonferroni"]["mean_certified_tasks"],
        )


if __name__ == "__main__":
    unittest.main()
