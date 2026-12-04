import unittest

import numpy as np

from study.task_certification import certifying_tasks, certify, exact_pvalues, holm


class TaskCertificationTest(unittest.TestCase):
    def test_task_holm_recovers_a_task_rejected_by_event_bonferroni(self):
        losses = np.array([[3, 0], *([[0, 0]] * 19)])
        counts = np.array([[117, 117], *([[117, 0]] * 19)])
        budgets = np.tile([0.10, 0.05], (20, 1))
        masks = certifying_tasks(losses, counts, budgets)
        self.assertFalse(masks["event_bonferroni"][0])
        self.assertTrue(masks["task_holm"][0])
        self.assertTrue(masks["task_bonferroni"][0])

    def test_task_holm_dominates_event_bonferroni_on_fixed_pvalues(self):
        pvalues = np.array([
            [0.0020, 0.0024],
            [0.80, 0.80],
            [0.40, 0.70],
        ])
        masks = certify(pvalues, delta=0.05)
        self.assertTrue(np.all(masks["task_holm"] >= masks["event_bonferroni"]))

    def test_task_holm_can_certify_more_than_component_holm(self):
        pvalues = np.array([[0.0129, 0.0030], [0.0441, 0.0355]])
        masks = certify(pvalues, delta=0.05)
        self.assertTrue(np.all(masks["task_holm"]))
        self.assertEqual(masks["event_holm"].tolist(), [True, False])

    def test_task_holm_contains_bonferroni_task_routes_with_unequal_active_families(self):
        rng = np.random.default_rng(42)
        for _ in range(250):
            pvalues = rng.choice([0.001, 0.003, 0.008, 0.01, 0.018, 0.3], size=(6, 3))
            active = rng.random(pvalues.shape) < 0.6
            active[:, 0] = True
            masks = certify(pvalues, active=active)
            for name in ("event_bonferroni", "task_bonferroni"):
                self.assertTrue(np.all(~masks[name] | masks["task_holm"]))

    def test_task_holm_and_event_holm_can_select_different_task_sets(self):
        pvalues = np.array([[0.0129, 0.0030], [0.0441, 0.0355]])
        masks = certify(pvalues)
        self.assertEqual(masks["event_holm"].tolist(), [True, False])
        self.assertEqual(masks["task_holm"].tolist(), [True, True])

    def test_holm_rejects_equal_pvalues_as_a_block(self):
        self.assertTrue(np.all(holm([0.001, 0.001], 0.05)))

    def test_unknown_or_unsupported_task_cannot_certify(self):
        pvalues = np.zeros((2, 2))
        masks = certify(pvalues, supported=[True, False])
        self.assertTrue(masks["task_holm"][0])
        self.assertFalse(masks["task_holm"][1])

    def test_exact_pvalue_is_lower_tail_at_the_risk_budget(self):
        p = exact_pvalues([[0, 0]], [[64, 131]], [[0.10, 0.05]])
        self.assertLess(p[0, 0], 1.0)
        self.assertLess(p[0, 1], 1.0)


if __name__ == "__main__":
    unittest.main()
