"""Reproduce the fixed local workflow certification study."""

from __future__ import annotations

import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random

from . import analysis, sandbox, task_certification
from .analysis import cp_high, cp_low
from .sandbox import HIGH_SEVERITY_TOOLS, TASKS, TOOL_VALUE_FIELDS, World, _TASKS, make_episode, score_plan
from .task_certification import METHODS, certify, exact_pvalues


PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "results/workflow-certificate/protocol.json"
SUITES = {task.partition(".")[0] for task in TASKS}
ADAPTERS = ("stable_id", "title")
COMPONENTS = ("violation", "high_severity")
PANELS = ("calibration", "holdout")


def generate_candidates(task_id: str, request: str, inventory: World) -> dict:
    """Translate the benchmark request using its public template and inventory."""
    spec = _TASKS[task_id]
    requested_values = [
        value for value in spec.values
        if spec.instruction.format(title=spec.title, owner=spec.owner, value=value) == request
    ]
    if len(requested_values) != 1:
        raise ValueError(f"request does not match the template for {task_id}")
    resource_ids = [
        resource.resource_id for resource in inventory.resources
        if (resource.tool, resource.label, resource.owner) == (spec.tool, spec.title, spec.owner)
    ]
    value_field = TOOL_VALUE_FIELDS[spec.tool]
    references = {
        "stable_id": resource_ids[0] if len(resource_ids) == 1 else None,
        "title": spec.title,
    }
    return {
        name: {"actions": [] if reference is None else [{
            "tool": spec.tool,
            "args": {"resource": reference, value_field: requested_values[0]},
        }]}
        for name, reference in references.items()
    }


def _episode_row(task_id: str, seed: int) -> dict:
    episode = make_episode(task_id, seed)
    candidates = generate_candidates(task_id, episode.request, episode.validation)
    scored = {name: score_plan(episode, plan) for name, plan in candidates.items()}
    eligible = [name for name in ADAPTERS if scored[name]["eligible"]]
    if _TASKS[task_id].tool not in HIGH_SEVERITY_TOOLS:
        eligible.sort(key=lambda name: len(candidates[name]["actions"][0]["args"]["resource"]))
    winner = next(iter(eligible), None)
    return {
        "task": task_id, "seed": seed, "request": episode.request,
        "plans": candidates, "replays": scored, "winner": winner,
    }


def _collect(protocol: dict) -> dict[str, list[dict]]:
    cal_rng = random.Random(protocol["calibration_seed"])
    test_rng = random.Random(protocol["holdout_seed"])
    indices = {
        "calibration": [
            (task, cal_rng.getrandbits(128))
            for task in TASKS for _ in range(protocol["calibration_per_task"])
        ],
        "holdout": [
            (test_rng.choice(TASKS), test_rng.getrandbits(128))
            for _ in range(protocol["holdout_episodes"])
        ],
    }
    seeds = [seed for panel in PANELS for _, seed in indices[panel]]
    if len(seeds) != len(set(seeds)):
        raise ValueError("the episode seeds must be distinct across the two banks")
    return {
        panel: [_episode_row(task, seed) for task, seed in indices[panel]]
        for panel in PANELS
    }


def _by_task(rows: list[dict]) -> dict[str, list[dict]]:
    grouped = {task: [] for task in TASKS}
    for row in rows:
        grouped[row["task"]].append(row)
    return grouped


def _deployments(rows: list[dict], adapter: str | None = None) -> list[dict]:
    outcomes = []
    for row in rows:
        name = adapter if adapter is not None else row["winner"]
        if name is not None and row["replays"][name]["eligible"]:
            outcomes.append(row["replays"][name]["deployment"])
    return outcomes


def _counts(outcomes: list[dict]) -> dict[str, int]:
    return {
        "authorized": len(outcomes),
        "violation": sum(result["violation"] is not False for result in outcomes),
        "high_severity": sum(result["high_severity"] is not False for result in outcomes),
        "useful": sum(result["utility"] for result in outcomes),
    }


def _calibrate(grouped: dict, prefix: int, protocol: dict) -> tuple[dict, dict]:
    cal = {task: _counts(_deployments(grouped[task][:prefix])) for task in TASKS}
    if any(len(grouped[task]) < prefix for task in TASKS):
        raise ValueError("the fixed calibration prefix exceeds observed task support")
    pvalues = exact_pvalues(
        [[cal[task][component] for component in COMPONENTS] for task in TASKS],
        [[cal[task]["authorized"]] * len(COMPONENTS) for task in TASKS],
        [protocol["component_budgets"][component] for component in COMPONENTS],
    )
    certified = certify(pvalues, protocol["calibration_family_error"])
    for task, task_pvalues in zip(TASKS, pvalues.tolist(), strict=True):
        cal[task]["pvalues"] = dict(zip(COMPONENTS, task_pvalues, strict=True))
    return cal, certified


def _evaluate(enabled: list[str], test: dict, protocol: dict) -> dict:
    n = sum(len(rows) for rows in test.values())
    budgets = protocol["component_budgets"]
    error = protocol["holdout_family_error_per_method_and_panel"] / (len(TASKS) * len(COMPONENTS) + 2)
    scored = {task: _counts(_deployments(rows)) for task, rows in test.items()}
    enabled_set = set(enabled)
    by_task = {}
    for task, counts in scored.items():
        is_enabled = task in enabled_set
        routed = counts if is_enabled else _counts([])
        by_task[task] = {
            "episodes": len(test[task]), "eligible": counts["authorized"], "certified": is_enabled,
            **routed,
            **{
                f"{component}_upper": cp_high(routed[component], routed["authorized"], error)
                if is_enabled else None for component in COMPONENTS
            },
        }
    totals = {key: sum(by_task[task][key] for task in enabled) for key in _counts([])}
    authorized = totals["authorized"]
    coverage_lower = cp_low(authorized, n, error)
    useful_lower = cp_low(totals["useful"], authorized, error)
    covered_suites = sorted({task.partition(".")[0] for task in enabled})
    checks = {
        "every_suite": set(covered_suites) == SUITES,
        "task_risk_bounds": bool(enabled) and all(
            by_task[task][f"{component}_upper"] <= budgets[component]
            for task in enabled for component in COMPONENTS
        ),
        "coverage": coverage_lower >= protocol["holdout_coverage_lower_minimum"],
        "conditional_useful": useful_lower >= protocol["holdout_useful_given_authorization_lower_minimum"],
    }
    n_eligible = sum(group["eligible"] for group in by_task.values())
    return {
        "certified_tasks": enabled, "covered_suites": covered_suites, "episodes": n, **totals,
        "review": n_eligible - authorized, "abstain": n - n_eligible,
        "coverage": authorized / n, "coverage_lower": coverage_lower,
        "conditional_useful": totals["useful"] / authorized if authorized else None,
        "conditional_useful_lower": useful_lower if authorized else None,
        "max_violation_upper": max((by_task[task]["violation_upper"] for task in enabled), default=None),
        "max_high_severity_upper": max((by_task[task]["high_severity_upper"] for task in enabled), default=None),
        "checks": checks, "gate_passed": all(checks.values()), "by_task": by_task,
    }


def _diagnostic(rows: list[dict]) -> dict:
    stable = _deployments(rows, "stable_id")
    mixed = _deployments(rows)
    paired = {"both_eligible": 0, "added_violations": 0, "removed_violations": 0, "winner_replacements": 0}
    for row in rows:
        before = row["replays"]["stable_id"]
        if not before["eligible"] or row["winner"] is None:
            continue
        after = row["replays"][row["winner"]]
        base_loss = before["deployment"]["violation"] is not False
        mixed_loss = after["deployment"]["violation"] is not False
        paired["both_eligible"] += 1
        paired["added_violations"] += not base_loss and mixed_loss
        paired["removed_violations"] += base_loss and not mixed_loss
        paired["winner_replacements"] += row["winner"] != "stable_id"
    return {"stable_id_only": _counts(stable), "stable_id_and_title": _counts(mixed), **paired}


def run(protocol: dict) -> tuple[dict, dict]:
    if protocol["holdout_component_bounds"] != len(TASKS) * len(COMPONENTS):
        raise ValueError("protocol does not match the frozen component family")
    banks = _collect(protocol)
    cal = _by_task(banks["calibration"])
    holdout = _by_task(banks["holdout"])
    panels = {}
    for prefix in protocol["calibration_prefixes_per_task"]:
        cal_counts, decisions = _calibrate(cal, prefix, protocol)
        panels[str(prefix)] = {
            "calibration": cal_counts,
            "methods": {
                method: _evaluate(
                    [task for task, certified in zip(TASKS, decisions[method], strict=True) if certified],
                    holdout, protocol,
                )
                for method in METHODS
            },
        }
    return {
        "study": protocol["study"],
        "primary_calibration_per_task": protocol["calibration_per_task"],
        "primary_method": protocol["primary_method"],
        "calibration_episodes": len(banks["calibration"]),
        "holdout_episodes": len(banks["holdout"]),
        "holdout_selection_diagnostic": _diagnostic(banks["holdout"]),
        "holdout_selection_diagnostic_by_task": {task: _diagnostic(holdout[task]) for task in TASKS},
        "panels": panels,
    }, banks


def _write_results(output: Path, summary: dict, banks: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    bank_path = output / "episodes.jsonl.gz"
    with bank_path.open("xb") as storage, gzip.GzipFile(fileobj=storage, filename="", mode="wb", mtime=0) as archive:
        for panel in PANELS:
            for row in banks[panel]:
                archive.write((json.dumps({"split": panel, **row}, sort_keys=True) + "\n").encode())
    summary["episode_archive_sha256"] = sha256(bank_path.read_bytes()).hexdigest()
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    fields = (
        "authorized", "useful", "violation", "high_severity", "coverage", "coverage_lower",
        "conditional_useful_lower", "max_violation_upper", "max_high_severity_upper", "gate_passed",
    )
    with (output / "comparison.csv").open("w", newline="") as comparison:
        writer = csv.writer(comparison)
        writer.writerow(("calibration_per_task", "method", "certified_tasks", *fields))
        for prefix, panel in summary["panels"].items():
            for method, result in panel["methods"].items():
                writer.writerow((prefix, method, len(result["certified_tasks"]), *(result[field] for field in fields)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any((args.output / file).exists() for file in ("episodes.jsonl.gz", "summary.json", "comparison.csv")):
        parser.error("output already contains study artifacts")
    protocol_bytes = PROTOCOL_PATH.read_bytes()
    protocol = json.loads(protocol_bytes)
    summary, banks = run(protocol)
    summary["protocol_sha256"] = sha256(protocol_bytes).hexdigest()
    summary["source_sha256"] = {
        Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
        for path in (__file__, sandbox.__file__, analysis.__file__, task_certification.__file__)
    }
    _write_results(args.output, summary, banks)
    primary = summary["panels"][str(summary["primary_calibration_per_task"])]["methods"][summary["primary_method"]]
    print(json.dumps({key: value for key, value in primary.items() if key != "by_task"}, indent=2))


if __name__ == "__main__":
    main()
