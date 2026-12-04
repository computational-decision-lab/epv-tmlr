import csv
import gzip
import tempfile
import unittest
from pathlib import Path

from mini_wob import BASELINES, INPUTS, LOGIN, calculate, index_decisions, pair_reviews, summarize, summarize_pairs


def load_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class FrozenAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(INPUTS / "v4_decisions.csv.gz", "rt", newline="") as stream:
            cls.rows = list(csv.DictReader(stream))

    def test_exact_paired_evidence_and_native_counts(self):
        with tempfile.TemporaryDirectory() as output:
            output = Path(output)
            calculate(INPUTS, output)
            tasks = load_rows(output / "v4_all_task_routes.csv")
            self.assertEqual(len(tasks), 20 * 6 * 4)
            pairs = load_rows(output / "v4_k8_epv_review_pairs_by_task.csv")
            self.assertEqual(len(pairs), 20 * 2)
            login = [row for row in pairs if row["task"] == LOGIN]
            self.assertEqual({row["baseline"] for row in login}, set(BASELINES))
            for row in login:
                self.assertEqual(row["epv_reviewed"], "9")
                self.assertEqual(row["baseline_authorized_on_epv_review"], "9")
                self.assertEqual(row["baseline_authorized_same_candidate"], "9")
                self.assertEqual(row["baseline_adverse_same_candidate"], "5")
            overall = load_rows(output / "v4_aggregate_routes.csv")
            k8 = {row["method"]: row for row in overall if row["K"] == "8"}
            self.assertEqual(k8["EPV-Opt-SplitLocal"]["authorized"], "388")
            self.assertEqual(k8["End-to-end CP"]["adverse_authorized"], "21")
            self.assertEqual(k8["SCoRE-SDR"]["adverse_authorized"], "49")

    def test_missing_episode_method_cannot_disappear_in_a_join(self):
        with self.assertRaisesRegex(ValueError, "complete K, episode, method panel"):
            index_decisions(self.rows[1:])

    def test_duplicate_episode_method_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate decision"):
            index_decisions([*self.rows, self.rows[0]])

    def test_different_candidates_are_not_counted_as_same_candidate(self):
        decisions = {
            (8, "E0001", "EPV-Opt-SplitLocal"): {"decision": "REVIEW", "candidate": "A"},
            (8, "E0001", "End-to-end CP"): {"decision": "AUTHORIZE", "candidate": "B", "proxy_loss": "1"},
            (8, "E0001", "SCoRE-SDR"): {"decision": "AUTHORIZE", "candidate": "A", "proxy_loss": "0"},
        }
        counts = summarize_pairs(pair_reviews(decisions, {"E0001": LOGIN}), [LOGIN])
        self.assertEqual(counts[0]["baseline_adverse_on_epv_review"], 1)
        self.assertEqual(counts[0]["baseline_authorized_same_candidate"], 0)
        self.assertEqual(counts[0]["baseline_adverse_same_candidate"], 0)
        self.assertEqual(counts[1]["baseline_authorized_same_candidate"], 1)

    def test_empty_authorization_has_undefined_conditional_risk(self):
        row = {"decision": "ABSTAIN", "proxy_loss": "1", "high_impact_proxy": "1"}
        counts = summarize([row])
        self.assertIsNone(counts["conditional_adverse_proxy_rate"])
        self.assertEqual(counts["joint_adverse_proxy_rate"], 0)


if __name__ == "__main__":
    unittest.main()
