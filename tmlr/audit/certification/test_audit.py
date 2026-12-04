import csv
import importlib.util
import pathlib
import unittest


SOURCE = pathlib.Path(__file__).with_name("audit.py")
SPEC = importlib.util.spec_from_file_location("frozen_certification_audit", SOURCE)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class CertificationAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = pathlib.Path(__file__).with_name("frozen_counts.json")
        fixture = __import__("json").loads(path.read_text())
        cls.summary, cls.details = AUDIT.evaluate(fixture)

    def row(self, version, threshold, k, method):
        return next(row for row in self.summary
                    if (row["version"], row["threshold_policy"], row["k"], row["method"])
                    == (version, threshold, k, method))

    def test_event_bonferroni_reproduces_original_certificate(self):
        for panel in __import__("json").loads(
            pathlib.Path(__file__).with_name("frozen_counts.json").read_text()
        )["panels"]:
            original = {task["task"] for task in panel["tasks"] if task["original_certified"]}
            decisions, _, _ = AUDIT.calibration_decisions(panel["tasks"], panel["minimum_calibration_support"])
            self.assertEqual(decisions["event_bonferroni"], original)

    def test_stepup_rules_do_not_lose_certified_tasks(self):
        for row in self.summary:
            if row["method"] == "event_bonferroni":
                continue
            key = (row["version"], row["threshold_policy"], row["k"])
            reference = self.row(*key, "event_bonferroni")
            self.assertGreaterEqual(row["certified_tasks"], reference["certified_tasks"])
            self.assertGreaterEqual(row["authorized"], reference["authorized"])

    def test_v5_holm_does_not_improve_frozen_bonferroni_decisions(self):
        for threshold in ("pooled_threshold", "task_thresholds"):
            bonf = self.row("v5", threshold, 8, "task_bonferroni")
            holm = self.row("v5", threshold, 8, "task_holm")
            self.assertEqual(holm["certified_tasks"], bonf["certified_tasks"])
            self.assertEqual(holm["authorized"], bonf["authorized"])
            self.assertEqual(holm["adverse_authorized"], bonf["adverse_authorized"])

    def test_v5_registered_task_threshold_gain_is_eight_actions(self):
        pooled = self.row("v5", "pooled_threshold", 8, "event_bonferroni")
        taskwise = self.row("v5", "task_thresholds", 8, "event_bonferroni")
        self.assertEqual(pooled["registered_tasks"], 20)
        self.assertEqual(taskwise["registered_tasks"], 20)
        self.assertEqual(pooled["active_task_count"], 20)
        self.assertEqual(taskwise["active_task_count"], 5)
        self.assertEqual(pooled["authorized"], 491)
        self.assertEqual(taskwise["authorized"], 499)
        self.assertEqual(taskwise["adverse_authorized"], pooled["adverse_authorized"])
        self.assertEqual(taskwise["useful_authorized"] - pooled["useful_authorized"], 8)


if __name__ == "__main__":
    unittest.main()
