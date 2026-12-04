"""Reevaluate the prespecified stable-ID diagnostic with the common gate."""

import argparse
import gzip
import json
from pathlib import Path

from tmlr.study.workflow_certificate import (
    METHODS, PANELS, PROTOCOL_PATH, TASKS, _by_task, _calibrate, _evaluate,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL_PATH.read_text())
    bank = {split: [] for split in PANELS}
    with gzip.open(args.archive, "rt") as source:
        for line in source:
            row = json.loads(line)
            row["winner"] = "stable_id" if row["replays"]["stable_id"]["eligible"] else None
            bank[row["split"]].append(row)
    if len(bank["holdout"]) != protocol["holdout_episodes"]:
        raise ValueError("archive does not contain the fixed holdout bank")
    calibration = _by_task(bank["calibration"])
    holdout = _by_task(bank["holdout"])
    panels = {}
    for prefix in protocol["calibration_prefixes_per_task"]:
        _, decisions = _calibrate(calibration, prefix, protocol)
        panels[str(prefix)] = {
            method: _evaluate(
                [task for task, certified in zip(TASKS, decisions[method], strict=True) if certified],
                holdout,
                protocol,
            )
            for method in METHODS
        }
    print(json.dumps({"analysis_role": "post_hoc_gate_comparison", "panels": panels}, indent=2))


if __name__ == "__main__":
    main()
