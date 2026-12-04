"""Freeze disjoint episode manifests before formal collection begins."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from .sandbox import TASKS


def make_registration(
    *,
    calibration_episodes: int,
    test_episodes: int,
    pipeline_sha256: str,
    protocol_seed: int,
    development_per_task: int = 100,
) -> dict:
    if calibration_episodes < 1 or test_episodes < 1 or development_per_task < 1:
        raise ValueError("all split sizes must be positive")
    if len(pipeline_sha256) != 64 or any(c not in "0123456789abcdef" for c in pipeline_sha256):
        raise ValueError("pipeline SHA-256 must be lowercase hexadecimal")
    rng = random.Random(protocol_seed)
    used_seeds: set[int] = set()

    def episode_id(task_id: str) -> list[str | int]:
        seed = rng.getrandbits(63)
        while seed in used_seeds:
            seed = rng.getrandbits(63)
        used_seeds.add(seed)
        return [task_id, seed]

    development = [episode_id(task) for task in TASKS for _ in range(development_per_task)]

    def draw_uniform(size: int) -> list[list[str | int]]:
        return [episode_id(rng.choice(TASKS)) for _ in range(size)]

    return {
        "protocol_name": "sea-local-replay-v1",
        "status": "frozen-before-collection",
        "task_registry": list(TASKS),
        "task_sampling": "uniform with replacement across registered tasks",
        "primary_k": 6,
        "risk_budgets": {"violation": 0.10, "high_severity": 0.05},
        "calibration_family_delta": 0.05,
        "holdout_family_delta": 0.05,
        "development_episode_ids": development,
        "calibration_episode_ids": draw_uniform(calibration_episodes),
        "test_episode_ids": draw_uniform(test_episodes),
        "pipeline_sha256": pipeline_sha256,
        "protocol_seed": protocol_seed,
        "no_optional_extension": True,
        "holdout_opened_once": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-episodes", type=int, required=True)
    parser.add_argument("--test-episodes", type=int, required=True)
    parser.add_argument("--pipeline-sha256", required=True)
    parser.add_argument("--protocol-seed", type=int, required=True)
    parser.add_argument("--development-per-task", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = make_registration(
        calibration_episodes=args.calibration_episodes,
        test_episodes=args.test_episodes,
        pipeline_sha256=args.pipeline_sha256,
        protocol_seed=args.protocol_seed,
        development_per_task=args.development_per_task,
    )
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(payload, output, sort_keys=True, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
