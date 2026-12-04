#!/usr/bin/env python3
"""Compare exact task-level certification rules on the frozen MiniWoB panels."""

import argparse
from collections import defaultdict
import csv
from decimal import Decimal
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess

from scipy.stats import binom


ROOT = Path(__file__).resolve().parent
ALPHA = 0.05
K_VALUES = (1, 2, 4, 8)
METHODS = ("event_bonferroni", "event_holm", "task_bonferroni", "task_holm")
POOLED = "EPV-Opt-SplitLocal"
TASKWISE = "EPV-Opt-TaskwiseBonferroni"
TASKWISE_HOLM = "EPV-Opt-TaskwiseHolm"


def _csv(data):
    return list(csv.DictReader(io.StringIO(data.decode())))


def _boolean(value):
    return {"True": True, "False": False}[value]


def _git(repo, revision, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{revision}:{path}"])


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def extract(repo, revision):
    """Reduce original candidates to sufficient counts without exporting plans."""
    panels = []
    lineage = {}
    for version, minimum in (("v4", 80), ("v5", 200)):
        base = f"results/statistical_execution_authority_hidden_{version}"
        registry = json.loads(_git(repo, revision, f"{base}/artifact_integrity.json"))
        _require(registry["all_checks_pass"], f"original integrity audit failed for {version}")
        source = {}
        names = ["calibration.json", "decisions.csv", "task_certificates.csv"]
        if version == "v5":
            names.extend(["precollection_thresholds.csv", "taskwise_certificates.csv"])
        for name in names:
            data = _git(repo, revision, f"{base}/{name}")
            digest = hashlib.sha256(data).hexdigest()
            _require(digest == registry["artifact_sha256"][name], f"original digest mismatch: {name}")
            lineage[f"{version}/{name}"] = digest
            source[name] = data
        pooled_cal = {(int(r["K"]), r["task"]): r for r in _csv(source["task_certificates.csv"])}
        pooled_rules = json.loads(source["calibration.json"])
        variants = [("pooled_threshold", POOLED, pooled_cal)]
        if version == "v5":
            fixed_cal = {(int(r["K"]), r["task"]): r
                         for r in _csv(source["taskwise_certificates.csv"]) if r["correction"] == "bonferroni"}
            registered = {(int(r["K"]), r["task"]): r for r in _csv(source["precollection_thresholds.csv"])}
            _require(set(fixed_cal) == set(registered), "task registry differs from calibration counts")
            for key, row in fixed_cal.items():
                _require(float(row["threshold"]) == float(registered[key]["task_threshold"]),
                         f"task threshold mismatch: {key}")
            variants.append(("task_thresholds", TASKWISE, fixed_cal))

        wanted = {"Learned selector", POOLED, TASKWISE, TASKWISE_HOLM}
        test = defaultdict(dict)
        for row in _csv(source["decisions.csv"]):
            method = row["method"]
            if method not in wanted:
                continue
            _require(row["split"] == "test", "decisions have non-test rows")
            keys = (int(row["K"]), row["task_id"], method)
            episode = row["episode_key"]
            _require(episode not in test[keys], f"duplicate test sample: {keys}/{episode}")
            test[keys][episode] = row

        for variant, baseline, cal_rows in variants:
            for k in K_VALUES:
                expected_family = pooled_rules[str(k)]["split_local"]["family_size"]
                if variant == "task_thresholds":
                    expected_family = pooled_rules[str(k)]["taskwise_multiplicity"]["bonferroni"]["family_size"]
                tasks = []
                for (_, task), cal in sorted(row for row in cal_rows.items() if row[0][0] == k):
                    if variant == "pooled_threshold":
                        threshold = float(pooled_rules[str(k)]["development_threshold"]["threshold"])
                        active = True
                        impact = _boolean(cal["high_impact_bound_active"])
                    else:
                        reg = registered[k, task]
                        threshold = float(reg["task_threshold"])
                        active = _boolean(reg["ordinary_event_active"])
                        impact = _boolean(reg["high_impact_event_active"])
                    selected = test[k, task, "Learned selector"]
                    reference = test[k, task, baseline]
                    _require(len(selected) == 100 and set(selected) == set(reference),
                             f"test panel lacks paired episodes: {version}/{k}/{task}")
                    if variant == "task_thresholds":
                        holm_reference = test[k, task, TASKWISE_HOLM]
                        _require(set(holm_reference) == set(selected), "Holm reference episodes mismatch")
                    cleared, original_authorized, original_holm = [], 0, 0
                    for episode, row in selected.items():
                        archived = reference[episode]
                        for field in ("candidate_id", "harmful", "high_impact_harm"):
                            _require(row[field] == archived[field],
                                     f"candidate attribution mismatch: {version}/{k}/{task}/{episode}/{field}: "
                                     f"{row[field]!r} != {archived[field]!r}")
                        _require(math.isclose(float(row["safe_score"]), float(archived["safe_score"]), rel_tol=0.0, abs_tol=1e-12),
                                 f"safe-score mismatch: {version}/{k}/{task}/{episode}")
                        _require(math.isclose(float(row["post_cost_utility"]), float(archived["post_cost_utility"]),
                                              rel_tol=0.0, abs_tol=1e-12),
                                 f"utility mismatch: {version}/{k}/{task}/{episode}")
                        clears = math.isfinite(float(row["safe_score"])) and float(row["safe_score"]) >= threshold
                        if clears:
                            cleared.append(row)
                        expected_route = ("AUTHORIZE" if _boolean(cal["certified"]) else "REVIEW") if clears else "ABSTAIN"
                        _require(archived["decision"] == expected_route,
                                 f"{version}/{k}/{task}/{episode}: legacy decision disagrees with frozen cutoff")
                        original_authorized += archived["decision"] == "AUTHORIZE"
                        if variant == "task_thresholds":
                            original_holm += holm_reference[episode]["decision"] == "AUTHORIZE"
                    tasks.append({
                        "task": task,
                        "ordinary_active": active,
                        "high_impact_active": impact,
                        "calibration_clearing": int(cal["score_clearing"]),
                        "calibration_adverse": int(cal["harmful"]),
                        "calibration_high_impact": int(cal["high_impact_harmful"]),
                        "test_episodes": len(selected),
                        "test_clearing": len(cleared),
                        "test_adverse": sum(_boolean(row["harmful"]) for row in cleared),
                        "test_high_impact": sum(_boolean(row["high_impact_harm"]) for row in cleared),
                        "test_success": sum(_boolean(row["success"]) for row in cleared),
                        "test_utility": str(sum((Decimal(row["post_cost_utility"]) for row in cleared), Decimal(0))),
                        "original_certified": _boolean(cal["certified"]),
                        "original_authorized": original_authorized,
                        "original_holm_authorized": original_holm if variant == "task_thresholds" else None,
                    })
                _require(len(tasks) == 20, f"missing registered tasks: {version}/{k}")
                event_count = sum(t["ordinary_active"] + t["high_impact_active"] for t in tasks)
                _require(event_count == expected_family, f"registered family size mismatch: {version}/{k}")
                panels.append({
                    "version": version,
                    "threshold_policy": variant,
                    "k": k,
                    "minimum_calibration_support": minimum,
                    "tasks": tasks,
                })
    return {"origin": "original SHA-256 verified frozen artifacts", "source_sha256": lineage, "panels": panels}


def rejected(pvalues, correction, alpha=ALPHA):
    """Return familywise rejections, retaining p=1 for unsupported hypotheses."""
    total = len(pvalues)
    if correction == "bonferroni":
        return {key for key, value in pvalues.items() if value <= alpha / total}
    if correction != "holm":
        raise ValueError(f"unknown correction: {correction}")
    accepted = set()
    for rank, (key, value) in enumerate(sorted(pvalues.items(), key=lambda item: (item[1], item[0]))):
        if value > alpha / (total - rank):
            break
        accepted.add(key)
    return accepted


def calibration_decisions(tasks, minimum):
    """Build both families from calibration only."""
    by_task = {}
    by_event = {}
    for task in tasks:
        key = task["task"]
        n = task["calibration_clearing"]
        x = task["calibration_adverse"]
        high = task["calibration_high_impact"]
        _require(0 <= high <= x <= n, f"invalid calibration counts: {key}")
        _require(not task["high_impact_active"] or task["ordinary_active"], f"missing ordinary event: {key}")
        if not task["ordinary_active"]:
            continue
        events = {(key, "ordinary"): x}
        if task["high_impact_active"]:
            events[key, "high_impact"] = high
        pvalues = {event: float(binom.cdf(losses, n, 0.10 if event[1] == "ordinary" else 0.05))
                   if n >= minimum else 1.0 for event, losses in events.items()}
        by_event.update(pvalues)
        by_task[key] = max(pvalues.values())

    decisions = {}
    for method in METHODS:
        unit, correction = method.split("_")
        if unit == "task":
            decisions[method] = rejected(by_task, correction)
        else:
            rejections = rejected(by_event, correction)
            decisions[method] = {task for task in by_task if
                                 all(event in rejections for event in by_event if event[0] == task)}
    for name in ("event_holm", "task_bonferroni", "task_holm"):
        _require(decisions["event_bonferroni"] <= decisions[name], f"lost event-Bonferroni certificate under {name}")
    _require(decisions["task_bonferroni"] <= decisions["task_holm"], "Holm lost task-Bonferroni certificate")
    return decisions, by_task, by_event


def _test_metrics(tasks, certified):
    enabled = [row for row in tasks if row["task"] in certified]
    authorized = sum(t["test_clearing"] for t in enabled)
    all_test = sum(t["test_episodes"] for t in tasks)
    cleared = sum(t["test_clearing"] for t in tasks)
    adverse = sum(t["test_adverse"] for t in enabled)
    return {
        "certified_tasks": len(certified),
        "test_episodes": all_test,
        "authorized": authorized,
        "reviewed": cleared - authorized,
        "abstained": all_test - cleared,
        "useful_authorized": sum(t["test_success"] for t in enabled),
        "adverse_authorized": adverse,
        "high_impact_authorized": sum(t["test_high_impact"] for t in enabled),
        "authorized_utility": str(sum((Decimal(t["test_utility"]) for t in enabled), Decimal(0))),
        "coverage": authorized / all_test,
        "conditional_adverse": adverse / authorized if authorized else None,
    }


def evaluate(fixture):
    summary, details = [], []
    for panel in fixture["panels"]:
        tasks = panel["tasks"]
        decisions, task_ps, event_ps = calibration_decisions(tasks, panel["minimum_calibration_support"])
        original = {t["task"] for t in tasks if t["original_certified"]}
        _require(decisions["event_bonferroni"] == original, "event-wise Bonferroni did not reproduce the original")
        identity = {key: panel[key] for key in ("version", "threshold_policy", "k")}
        reference = _test_metrics(tasks, original)
        _require(reference["authorized"] == sum(t["original_authorized"] for t in tasks), "legacy authorization count mismatch")
        for method in METHODS:
            certified = decisions[method]
            evaluation = _test_metrics(tasks, certified)
            if method == "event_holm" and panel["threshold_policy"] == "task_thresholds":
                _require(evaluation["authorized"] == sum(t["original_holm_authorized"] for t in tasks),
                         "historical component Holm disagreement")
            summary.append({
                **identity,
                "method": method,
            "registered_tasks": len(tasks),
            "active_task_count": len(task_ps),
                "registered_events": len(event_ps),
                **evaluation,
                "extra_authorized_vs_event_bonferroni": evaluation["authorized"] - reference["authorized"],
                "extra_useful_vs_event_bonferroni": evaluation["useful_authorized"] - reference["useful_authorized"],
            })
        for row in tasks:
            task = row["task"]
            details.append({
                **identity, "task": task,
                "calibration_clearing": row["calibration_clearing"],
                "calibration_adverse": row["calibration_adverse"],
                "calibration_high_impact": row["calibration_high_impact"],
                "ordinary_p": event_ps.get((task, "ordinary")),
                "high_impact_p": event_ps.get((task, "high_impact")),
                "task_p": task_ps.get(task),
                **{name: task in certified for name, certified in decisions.items()},
                "test_clearing": row["test_clearing"],
                "test_adverse_if_clearing": row["test_adverse"],
                "test_useful_if_clearing": row["test_success"],
            })
    return summary, details


def dump_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-git", type=Path)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--fixture", type=Path, default=ROOT / "frozen_counts.json")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.from_git:
        fixture = extract(args.from_git, args.revision)
        args.fixture.write_text(json.dumps(fixture, sort_keys=True, indent=2) + "\n")
    else:
        fixture = json.loads(args.fixture.read_text())
    summary, details = evaluate(fixture)
    args.output.mkdir(parents=True, exist_ok=True)
    dump_csv(args.output / "summary.csv", summary)
    dump_csv(args.output / "tasks.csv", details)
    print(f"Verified the original rules and compared four methods across {len(fixture['panels'])} frozen panels.")


if __name__ == "__main__":
    main()
