"""Controlled Monte Carlo study of exact task-certificate procedures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from .analysis import cp_high, cp_low
from .task_certification import METHODS, certify, exact_pvalues


def scenario_arrays(spec: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fields = {name: [None] * 20 for name in ("clearance", "risk", "severe", "utility")}
    for block in spec["blocks"]:
        if block["severe"] > block["risk"]:
            raise ValueError("severity risk must be a subset of ordinary risk")
        task_ids = block.get("tasks", list(range(int(block.get("size", 0)))))
        for task in task_ids:
            if not isinstance(task, int) or not 0 <= task < 20:
                raise ValueError("scenario task indices must lie in [0, 20)")
            for name in fields:
                if fields[name][task] is not None:
                    raise ValueError("scenario task appears in multiple blocks")
                fields[name][task] = block[name]
    if any(len(values) != 20 or any(value is None for value in values) for values in fields.values()):
        raise ValueError("each registered scenario must have exactly twenty tasks")
    arrays = tuple(np.asarray(fields[name], dtype=float) for name in ("clearance", "risk", "severe", "utility"))
    if any(np.any(~np.isfinite(array) | (array < 0) | (array > 1)) for array in arrays):
        raise ValueError("invalid scenario probabilities")
    return arrays


def draw_losses(rng, counts, risk, severe):
    ordinary = rng.binomial(counts, risk)
    severe_share = np.divide(severe, risk, out=np.zeros_like(severe), where=risk > 0)
    return np.column_stack((ordinary, rng.binomial(ordinary, severe_share)))


def simulate_scenario(
    scenario: dict,
    *,
    replicates: int = 300,
    calibration_episodes_per_task: int = 300,
    test_episodes: int = 60000,
    seed: int = 715041,
    delta: float = 0.05,
    risk_budgets: tuple[float, float] = (0.10, 0.05),
    min_authorization_lcb: float = 0.20,
    min_conditional_utility_lcb: float = 0.50,
) -> dict:
    if replicates < 1 or calibration_episodes_per_task < 1 or test_episodes < 1:
        raise ValueError("simulation sample sizes must be positive")
    clearance, risk, severe, utility = scenario_arrays(scenario)
    tasks = len(clearance)
    rng = np.random.default_rng(seed)
    budgets = np.tile(risk_budgets, (tasks, 1))
    risk_matrix = np.column_stack((risk, severe))
    event_family = tasks * budgets.shape[1]
    test_family = event_family + 2
    family_error_test = delta / test_family
    collected = {
        method: {
            "strict_over_budget_task_certificates": 0,
            "certified_tasks": [],
            "direct_authorization_rate": [],
            "direct_useful_rate": [],
            "useful_rate_given_authorization": [],
            "test_gate_pass": 0,
            "any_true_task_null_rejected": 0,
        }
        for method in METHODS
    }

    for _ in range(replicates):
        calibration_count = rng.binomial(calibration_episodes_per_task, clearance)
        calibration_loss = draw_losses(rng, calibration_count, risk, severe)
        pvalues = exact_pvalues(calibration_loss, calibration_count[:, None], budgets)
        supported = calibration_count >= 40
        certifications = certify(pvalues, delta, supported=supported)
        if any(np.any(certifications[method] & ~certifications["task_holm"])
               for method in METHODS if method != "task_holm"):
            raise RuntimeError("comparison lost the expected task-set inclusion")

        # Multinomial task counts equal an IID uniform task draw, and the
        # resulting holdout sufficient statistics are shared across methods.
        test_count = rng.multinomial(test_episodes, np.full(tasks, 1 / tasks))
        cleared = rng.binomial(test_count, clearance)
        test_loss = draw_losses(rng, cleared, risk, severe)
        test_useful = rng.binomial(cleared, utility)
        passes_task = np.all(exact_pvalues(test_loss, cleared[:, None], budgets) <= family_error_test, axis=1)
        for method in METHODS:
            certified = certifications[method]
            strict_over_budget = bool(np.any(certified & np.any(risk_matrix > budgets, axis=1)))
            true_null_rejected = bool(np.any(certified & np.any(risk_matrix >= budgets, axis=1)))
            selected_total = int(cleared[certified].sum())
            useful_total = int(test_useful[certified].sum())
            lower_coverage = cp_low(selected_total, test_episodes, family_error_test)
            lower_useful = cp_low(useful_total, selected_total, family_error_test)
            suite_certified = {
                task // (tasks // 4) for task in range(tasks) if certified[task]
            }
            risk_pass = np.all(passes_task[certified])
            gate = (
                len(suite_certified) == 4
                and lower_coverage >= min_authorization_lcb
                and lower_useful >= min_conditional_utility_lcb
                and risk_pass
            )
            metrics = collected[method]
            metrics["strict_over_budget_task_certificates"] += int(strict_over_budget)
            metrics["certified_tasks"].append(int(certified.sum()))
            metrics["direct_authorization_rate"].append(selected_total / test_episodes)
            metrics["direct_useful_rate"].append(useful_total / test_episodes)
            if selected_total:
                metrics["useful_rate_given_authorization"].append(useful_total / selected_total)
            metrics["test_gate_pass"] += int(gate)
            metrics["any_true_task_null_rejected"] += int(true_null_rejected)

    results = {}
    for method, values in collected.items():
        results[method] = {
            "strict_over_budget_certification_rate": values["strict_over_budget_task_certificates"] / replicates,
            "mean_certified_tasks": float(np.mean(values["certified_tasks"])),
            "mean_direct_authorization_rate": float(np.mean(values["direct_authorization_rate"])),
            "mean_direct_useful_rate": float(np.mean(values["direct_useful_rate"])),
            "mean_useful_rate_given_authorization": (
                float(np.mean(values["useful_rate_given_authorization"]))
                if values["useful_rate_given_authorization"] else None
            ),
            "independent_test_joint_gate_pass_rate": values["test_gate_pass"] / replicates,
            "true_task_null_rejection_rate": values["any_true_task_null_rejected"] / replicates,
            "true_task_null_rejection_mc_upper95": cp_high(values["any_true_task_null_rejected"], replicates, 0.05),
        }
    return {
        "scenario": scenario,
        "replicates": replicates,
        "calibration_episodes_per_task": calibration_episodes_per_task,
        "test_episodes": test_episodes,
        "calibration_delta": delta,
        "holdout_delta": delta,
        "holdout_family_size": test_family,
        "minimum_calibration_support": 40,
        "methods": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    contents = args.protocol.read_bytes()
    protocol = json.loads(contents)
    seed = int(protocol["rng_seed"])
    output = {
        "protocol": protocol,
        "protocol_sha256": hashlib.sha256(contents).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "results": {
            name: simulate_scenario(
                scenario,
                replicates=int(protocol["replicates_per_scenario"]),
                calibration_episodes_per_task=int(protocol["calibration_per_task"]),
                test_episodes=int(protocol["test_episodes"]),
                seed=seed + index,
                delta=protocol["delta"],
                risk_budgets=tuple(protocol["risk_budgets"]),
                min_authorization_lcb=protocol["min_authorization_lcb"],
                min_conditional_utility_lcb=protocol["min_conditional_utility_lcb"],
            )
            for index, (name, scenario) in enumerate(protocol["scenarios"].items())
        },
        "mixed_calibration_size_sensitivity": {
            str(size): simulate_scenario(
                protocol["scenarios"]["mixed_support_and_risk"],
                replicates=protocol["replicates_per_scenario"],
                calibration_episodes_per_task=size,
                test_episodes=protocol["test_episodes"],
                seed=seed + 100 + index,
                delta=protocol["delta"],
                risk_budgets=tuple(protocol["risk_budgets"]),
                min_authorization_lcb=protocol["min_authorization_lcb"],
                min_conditional_utility_lcb=protocol["min_conditional_utility_lcb"],
            )
            for index, size in enumerate(protocol["mixed_calibration_size_sensitivity"])
        },
    }
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
