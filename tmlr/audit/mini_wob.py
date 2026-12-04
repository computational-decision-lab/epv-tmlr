#!/usr/bin/env python3
"""Reproduce the MiniWoB audit from frozen decision records."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
V4 = "results/statistical_execution_authority_hidden_v4/"
V6 = "results/statistical_execution_authority_audit_v6/"
V4_HASH = "58cff6a53bad4e2fddd6c53e2859421313665299cde2edcd9acb654885616268"
V6_HASH = "a3445714bf8274db1c3f23b0ca91f60b4f220b49ab39c2505d726c080712fe19"
VALUES_K = (1, 2, 4, 8)
METHODS = (
    "Learned selector",
    "Sourcewise CP + argmax",
    "SCoRE-SDR",
    "End-to-end CP",
    "EPV-Opt (full family)",
    "EPV-Opt-SplitLocal",
)
BASELINES = ("End-to-end CP", "SCoRE-SDR")
EPV = METHODS[-1]
LOGIN = "miniwob/login-user-popup-v1"
ROUTES = {"AUTHORIZE", "REVIEW", "ABSTAIN"}
DECISION_FIELDS = ("episode", "task", "K", "method", "candidate", "decision", "proxy_loss", "high_impact_proxy")
COUNT_FIELDS = (
    "episodes",
    "authorized",
    "reviewed",
    "abstained",
    "adverse_authorized",
    "high_impact_adverse_authorized",
    "authorization_share",
    "conditional_adverse_proxy_rate",
    "joint_adverse_proxy_rate",
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def csv_bytes(fields, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def csv_rows(data):
    return csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))


def read_git(repo, revision, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{revision}:{path}"])


def checked(data, expected, name):
    if sha256(data) != expected:
        raise ValueError(f"SHA256 mismatch: {name}")
    return data


def import_inputs(repo, revision, destination):
    """Rebuild the minimized fixture from SHA256-verified Git blobs."""
    v4_manifest = read_git(repo, revision, V4 + "artifact_integrity.json")
    v6_manifest = read_git(repo, revision, V6 + "metadata.json")
    v4_hashes = json.loads(v4_manifest)["artifact_sha256"]
    v6_hashes = json.loads(v6_manifest)["outputs"]
    sources = {}
    for prefix, hashes, names in (
        (V4, v4_hashes, ("decisions.csv", "metrics.csv", "task_certificates.csv")),
        (V6, v6_hashes, ("matched_semantics.csv", "matched_semantics_tasks.csv")),
    ):
        for name in names:
            path = prefix + name
            sources[path] = checked(read_git(repo, revision, path), hashes[name], path)
    checked(sources[V4 + "decisions.csv"], V4_HASH, "v4 decisions")
    checked(sources[V6 + "matched_semantics.csv"], V6_HASH, "v6 results")

    raw_rows = list(csv_rows(sources[V4 + "decisions.csv"]))
    if {row["split"] for row in raw_rows} != {"test"}:
        raise ValueError("v4 decisions must contain the test split only")
    original_keys = sorted({row["episode_key"] for row in raw_rows})
    episode_ids = {key: f"E{index:04d}" for index, key in enumerate(original_keys, 1)}
    decisions = [
        {
            "episode": episode_ids[row["episode_key"]],
            "task": row["task_id"],
            "K": row["K"],
            "method": row["method"],
            "candidate": row["candidate_id"],
            "decision": row["decision"],
            "proxy_loss": int({"True": True, "False": False}[row["harmful"]]),
            "high_impact_proxy": int({"True": True, "False": False}[row["high_impact_harm"]]),
        }
        for row in raw_rows
    ]
    fixture = {
        "v4_decisions.csv.gz": gzip.compress(csv_bytes(DECISION_FIELDS, decisions), mtime=0),
        "v4_metrics.csv": sources[V4 + "metrics.csv"],
        "v4_task_certificates.csv": sources[V4 + "task_certificates.csv"],
        "v6_matched_semantics.csv": sources[V6 + "matched_semantics.csv"],
        "v6_matched_semantics_tasks.csv": sources[V6 + "matched_semantics_tasks.csv"],
        "v4_artifact_integrity.json": v4_manifest,
        "v6_metadata.json": v6_manifest,
    }
    manifest = {
        "sources": {name: sha256(data) for name, data in sources.items()},
        "files": {name: sha256(data) for name, data in fixture.items()},
        "minimization": "Sequential episode IDs preserve exact joins. Text, plans, seeds, and scores are omitted.",
    }
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in fixture.items():
        (destination / name).write_bytes(data)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def index_decisions(rows):
    by_episode = {}
    signatures = {}
    task_of = {}
    for row in rows:
        k = int(row["K"])
        episode = row["episode"]
        method = row["method"]
        task = row["task"]
        candidate = row["candidate"]
        route = row["decision"]
        loss = int(row["proxy_loss"])
        impact = int(row["high_impact_proxy"])
        if not (episode and task and candidate) or route not in ROUTES:
            raise ValueError(f"invalid decision row: {row}")
        if loss not in (0, 1) or impact not in (0, 1) or impact > loss:
            raise ValueError(f"invalid proxy label: {row}")
        if task_of.setdefault(episode, task) != task:
            raise ValueError(f"task mismatch for {episode}")
        outcome = (loss, impact)
        if signatures.setdefault((episode, candidate), outcome) != outcome:
            raise ValueError(f"candidate outcome mismatch for {episode}, {candidate}")
        key = (k, episode, method)
        if key in by_episode:
            raise ValueError(f"duplicate decision for {key}")
        by_episode[key] = row

    expected = {(k, episode, method) for k in VALUES_K for episode in task_of for method in METHODS}
    if set(by_episode) != expected:
        raise ValueError("decision keys do not form the complete K, episode, method panel")
    task_counts = Counter(task_of.values())
    if len(task_counts) != 20 or set(task_counts.values()) != {100}:
        raise ValueError(f"unexpected test task counts: {task_counts}")
    return by_episode, task_of


def summarize(rows):
    routes = Counter(row["decision"] for row in rows)
    authorized = routes["AUTHORIZE"]
    adverse = sum(int(row["proxy_loss"]) for row in rows if row["decision"] == "AUTHORIZE")
    high = sum(int(row["high_impact_proxy"]) for row in rows if row["decision"] == "AUTHORIZE")
    return {
        "episodes": len(rows),
        "authorized": authorized,
        "reviewed": routes["REVIEW"],
        "abstained": routes["ABSTAIN"],
        "adverse_authorized": adverse,
        "high_impact_adverse_authorized": high,
        "authorization_share": authorized / len(rows),
        "conditional_adverse_proxy_rate": adverse / authorized if authorized else None,
        "joint_adverse_proxy_rate": adverse / len(rows),
    }


def pair_reviews(by_episode, task_of):
    """Align EPV-reviewed episodes with each baseline and check candidate identity."""
    pairs = []
    for episode, task in sorted(task_of.items()):
        epv = by_episode[8, episode, EPV]
        if epv["decision"] != "REVIEW":
            continue
        for method in BASELINES:
            baseline = by_episode[8, episode, method]
            pairs.append(
                {
                    "task": task,
                    "episode": episode,
                    "baseline": method,
                    "epv_candidate": epv["candidate"],
                    "baseline_candidate": baseline["candidate"],
                    "same_candidate": int(epv["candidate"] == baseline["candidate"]),
                    "baseline_decision": baseline["decision"],
                    "baseline_proxy_loss": baseline["proxy_loss"],
                }
            )
    return pairs


def summarize_pairs(pairs, tasks):
    grouped = defaultdict(list)
    for row in pairs:
        grouped[row["task"], row["baseline"]].append(row)
    result = []
    for task in tasks:
        for baseline in BASELINES:
            rows = grouped[task, baseline]
            admitted = [row for row in rows if row["baseline_decision"] == "AUTHORIZE"]
            same = [row for row in admitted if row["same_candidate"]]
            result.append(
                {
                    "task": task,
                    "baseline": baseline,
                    "epv_reviewed": len(rows),
                    "baseline_authorized_on_epv_review": len(admitted),
                    "baseline_adverse_on_epv_review": sum(int(row["baseline_proxy_loss"]) for row in admitted),
                    "baseline_authorized_same_candidate": len(same),
                    "baseline_adverse_same_candidate": sum(int(row["baseline_proxy_loss"]) for row in same),
                }
            )
    return result


def write_rows(destination, name, rows):
    (destination / name).write_bytes(csv_bytes(tuple(rows[0]), rows))


def calculate(source, destination):
    manifest = json.loads((source / "manifest.json").read_text())
    if (
        manifest["sources"][V4 + "decisions.csv"] != V4_HASH
        or manifest["sources"][V6 + "matched_semantics.csv"] != V6_HASH
    ):
        raise ValueError("unexpected source lineage")
    data = {
        name: checked((source / name).read_bytes(), digest, name)
        for name, digest in manifest["files"].items()
    }
    by_episode, task_of = index_decisions(csv_rows(gzip.decompress(data["v4_decisions.csv.gz"])))
    tasks = sorted(set(task_of.values()))
    metrics = {(int(row["K"]), row["method"]): row for row in csv_rows(data["v4_metrics.csv"])}
    grouped = defaultdict(list)
    for (k, episode, method), row in by_episode.items():
        grouped[k, task_of[episode], method].append(row)

    all_tasks = []
    overall = []
    count_metrics = {
        "episodes": "decisions",
        "authorized": "authorized",
        "reviewed": "reviewed",
        "abstained": "abstained",
        "adverse_authorized": "harmful_authorized",
        "high_impact_adverse_authorized": "high_impact_harmful_authorized",
    }
    for k in VALUES_K:
        for method in METHODS:
            native = metrics[k, method]
            method_rows = []
            for task in tasks:
                task_rows = grouped[k, task, method]
                method_rows.extend(task_rows)
                all_tasks.append({"K": k, "task": task, "method": method, **summarize(task_rows)})
            counts = summarize(method_rows)
            for key, column in count_metrics.items():
                if counts[key] != int(native[column]):
                    raise ValueError(f"mismatch between frozen metrics and recomputed {key}: K={k}, {method}")
            overall.append(
                {
                    "K": k,
                    "method": method,
                    **counts,
                    "authorization_value_frozen_v4": native["authorization_value"],
                    "native_guarantee": native["guarantee"],
                }
            )

    certificates = [
        row for row in csv_rows(data["v4_task_certificates.csv"]) if row["K"] == "8"
    ]
    if {row["task"] for row in certificates} != set(tasks) or len(certificates) != len(tasks):
        raise ValueError("calibration certificates do not cover the expected task registry")
    login_cal = next(row for row in certificates if row["task"] == LOGIN)
    if (login_cal["harmful"], login_cal["score_clearing"], login_cal["certified"]) != ("4", "7", "False"):
        raise ValueError("unexpected login-user-popup calibration evidence")

    pairs = pair_reviews(by_episode, task_of)
    paired_summary = summarize_pairs(pairs, tasks)
    v6_meta = json.loads(data["v6_metadata.json"])
    if v6_meta["fresh_confirmatory_claim"] or not v6_meta["post_outcome_diagnostic"]:
        raise ValueError("v6 study role mismatch")
    v6_rows = list(csv_rows(checked(data["v6_matched_semantics.csv"], V6_HASH, "v6 results")))
    destination.mkdir(parents=True, exist_ok=True)
    write_rows(destination, "v4_all_task_routes.csv", all_tasks)
    write_rows(destination, "v4_aggregate_routes.csv", overall)
    write_rows(destination, "v4_k8_epv_calibration.csv", certificates)
    write_rows(destination, "v4_k8_epv_review_pairs.csv", pairs)
    write_rows(destination, "v4_k8_epv_review_pairs_by_task.csv", paired_summary)
    (destination / "v6_matched_semantics.csv").write_bytes(data["v6_matched_semantics.csv"])
    (destination / "v6_matched_semantics_tasks.csv").write_bytes(data["v6_matched_semantics_tasks.csv"])
    (destination / "paper_summary.md").write_text(
        report(overall, all_tasks, paired_summary, login_cal, v6_rows, v6_meta), encoding="utf-8"
    )


def appendix_table(all_tasks, certificates):
    methods = {
        EPV: "Split-local EPV",
        "End-to-end CP": "End-to-end CP",
        "SCoRE-SDR": "SCoRE-SDR",
    }
    indexed = {
        (row["task"], row["method"]): row for row in all_tasks if row["K"] == 8
    }
    out = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Task & EPV cal. & Split-local EPV & End-to-end CP & SCoRE-SDR \\",
        r"\midrule",
    ]
    for certificate in certificates:
        task = certificate["task"]
        task_name = task.removeprefix("miniwob/").removesuffix("-v1")
        calibration = f"{certificate['harmful']}/{certificate['score_clearing']}"
        values = []
        for method in methods:
            row = indexed[task, method]
            count = row["authorized"]
            values.append(f"{row['adverse_authorized']}/{count}" if count else "--")
        row_text = " & ".join([r"\texttt{" + task_name + "}", calibration, *values])
        out.append(row_text + r" \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}", ""])


def report(overall, all_tasks, paired, login_cal, v6_rows, v6_meta):
    lines = [
        "# MiniWoB evidence audit",
        "",
        "The v4 tabulation is a post-hoc analysis of frozen test decisions. The adverse-outcome proxy "
        "denotes a state-changing plan without task reward. Counts describe the benchmark and its registered proxy.",
        "",
        "## v4 native methods, K = 8",
        "",
        "| Method | Authorized | Reviewed | Abstained | Adverse among authorized | Test conditional proxy rate | AV |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in overall:
        if row["K"] == 8:
            rate = row["conditional_adverse_proxy_rate"]
            rate_text = "undefined" if rate is None else f"{rate:.2%}"
            lines.append(
                f"| {row['method']} | {row['authorized']} | {row['reviewed']} | {row['abstained']} "
                f"| {row['adverse_authorized']} | {rate_text} | {float(row['authorization_value_frozen_v4']):.2f} |"
            )
    ev = next(row for row in overall if row["K"] == 8 and row["method"] == EPV)
    if ev["adverse_authorized"] != 0 or ev["authorized"] == 0:
        raise ValueError("the closed-form zero-loss upper bound requires nonzero support and zero loss")
    upper = -math.expm1(math.log(0.05) / ev["authorized"])
    lines += [
        "",
        f"Split-local EPV has a pooled one-sided 95% test upper bound of {upper:.5f} under its fixed policy. "
        "The calibration certificate uses simultaneous task and applicable high-impact bounds. "
        "SCoRE-SDR targets expected selected-discovery risk and uses a batch of unlabeled scores. "
        "Its table rate is descriptive. End-to-end CP targets pooled conditional risk. "
        "Sourcewise CP bounds source-specific risk before argmax. "
        "An empty authorization set has undefined conditional risk and is blank in the CSV.",
        "",
        "## v4 paired login-user-popup audit",
        "",
        f"Calibration had {login_cal['harmful']}/{login_cal['score_clearing']} adverse outcomes among "
        "score-clearing candidates. The table covers all 100 test episodes of this task.",
        "",
        "| Method | Authorized | Reviewed | Abstained | Adverse among authorized |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in all_tasks:
        if row["K"] == 8 and row["task"] == LOGIN:
            lines.append(
                f"| {row['method']} | {row['authorized']} | {row['reviewed']} | "
                f"{row['abstained']} | {row['adverse_authorized']} |"
            )
    for row in paired:
        if row["task"] == LOGIN:
            lines += [
                "",
                f"On {row['epv_reviewed']} split-local EPV review episodes, {row['baseline']} directly "
                f"authorized {row['baseline_authorized_same_candidate']} matching candidates, "
                f"of which {row['baseline_adverse_same_candidate']} had the adverse proxy outcome.",
            ]
    lines += [
        "",
        "All 20 tasks, including those with no EPV review route, appear in the paired summary CSV. "
        "The episode ID is the join key and the pair file records candidate identity on each side.",
        "",
        "## v6 matched guarantee audit on v5 data",
        "",
        f"This historical post-outcome audit uses the v5 collection of "
        f"{v6_meta['episodes_per_split']['calibration']:,} calibration and "
        f"{v6_meta['episodes_per_split']['test']:,} test episodes.",
        "",
        "| Method | Authorized | Adverse among authorized | Coverage | AV | Risk family size |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in v6_rows:
        lines.append(
            f"| {row['method']} | {row['authorized']} | {row['harmful_authorized']} "
            f"| {float(row['coverage']):.2%} | {float(row['authorization_value']):.2f} | "
            f"{row['risk_family_size']} |"
        )
    lines += [
        "",
        "Task-specific thresholds changed both the active risk-family size and the support profile. "
        "The two task-specific variants coincide on these outcomes. "
        "The v6 rows compare policies within v5 and carry a separate data lineage from v4.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--from-git", type=Path, metavar="REPO", help="rebuild inputs from the frozen Git revision")
    parser.add_argument("--revision", default="HEAD", help="revision containing verified frozen Git blobs")
    parser.add_argument("--latex-appendix", type=Path, help="write the generated LaTeX table to this path")
    args = parser.parse_args()
    if args.from_git is not None:
        import_inputs(args.from_git, args.revision, args.inputs)
    calculate(args.inputs, args.output)
    if args.latex_appendix is not None:
        tasks = list(csv_rows((args.output / "v4_all_task_routes.csv").read_bytes()))
        # The CSV representation of K is a string.
        for row in tasks:
            row["K"] = int(row["K"])
            row["authorized"] = int(row["authorized"])
        certificates = csv_rows((args.output / "v4_k8_epv_calibration.csv").read_bytes())
        args.latex_appendix.write_text(appendix_table(tasks, certificates), encoding="utf-8")


if __name__ == "__main__":
    main()
