import unittest

from study.register import make_registration
from study.sandbox import TASKS


class RegistrationTest(unittest.TestCase):
    def build(self, seed):
        return make_registration(
            calibration_episodes=200,
            test_episodes=200,
            pipeline_sha256="a" * 64,
            protocol_seed=seed,
        )

    def test_registration_is_deterministic_and_splits_are_disjoint(self):
        first = self.build(7719)
        second = self.build(7719)
        self.assertEqual(first, second)
        splits = [set(map(tuple, first[key])) for key in (
            "development_episode_ids", "calibration_episode_ids", "test_episode_ids",
        )]
        self.assertEqual(splits[0] & splits[1], set())
        self.assertEqual(splits[0] & splits[2], set())
        self.assertEqual(splits[1] & splits[2], set())
        self.assertEqual(len(first["development_episode_ids"]), len(TASKS) * 100)

    def test_bad_pipeline_digest_rejected(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            make_registration(
                calibration_episodes=1, test_episodes=1,
                pipeline_sha256="not-a-hash", protocol_seed=1,
            )


if __name__ == "__main__":
    unittest.main()
