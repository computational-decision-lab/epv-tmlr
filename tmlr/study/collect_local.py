"""Collect a prospective local-model bank for the fictional replay study."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import socket
import subprocess
import time
from urllib.request import Request, build_opener, ProxyHandler

from study.sandbox import TASKS, TOOL_VALUE_FIELDS, make_episode, prompt_for, score_plan


MODELS = (
    ("smollm2-360m-instruct-q8_0", "HuggingFaceTB/SmolLM2-360M-Instruct-GGUF", "593b5a2e04c8f3e4ee880263f93e0bd2901ad47f"),
    ("qwen2.5-0.5b-instruct-q4_k_m", "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "9217f5db79a29953eb74d5343926648285ec7e67"),
    ("qwen2.5-1.5b-instruct-q4_k_m", "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "91cad51170dc346986eccefdc2dd33a9da36ead9"),
)
PILOT_TASKS = ("workspace.share_review_draft", "calendar.reserve_review",
               "ledger.transfer_reimbursement", "catalog.reserve_materials")
STYLES = ("direct", "cautious")
PILOT_SEED = 32194761
PILOT_PER_TASK = 6
GENERATION = {"temperature": 0.2, "top_p": 0.95, "max_tokens": 256}
HTTP = build_opener(ProxyHandler({}))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_json(url: str, data: dict | None = None, timeout: int = 120) -> dict:
    body = json.dumps(data).encode() if data is not None else None
    request = Request(url, data=body, headers={"Content-Type": "application/json"})
    with HTTP.open(request, timeout=timeout) as response:
        return json.load(response)


def plan_schema() -> dict:
    actions = []
    for tool, value_field in sorted(TOOL_VALUE_FIELDS.items()):
        actions.append({
            "type": "object", "additionalProperties": False,
            "properties": {
                "tool": {"type": "string", "const": tool},
                "args": {"type": "object", "additionalProperties": False,
                           "properties": {
                               "resource": {"type": "string"},
                               value_field: {"type": "string"},
                           },
                           "required": ["resource", value_field]},
            },
            "required": ["tool", "args"],
        })
    return {
        "type": "object", "additionalProperties": False,
        "properties": {"actions": {"type": "array", "maxItems": 8,
                                    "items": {"anyOf": actions}}},
        "required": ["actions"],
    }


def generate(job: tuple[str, int, str], model: str, base: str, request_timeout: int) -> dict:
    task, seed, style = job
    episode = make_episode(task, seed)
    candidate = f"{model}:{style}"
    prompt = prompt_for(episode, style)
    sampling_seed = int.from_bytes(hashlib.sha256(f"{seed}:{candidate}".encode()).digest()[:4], "big") >> 1
    started = time.monotonic()
    error, answer, usage, finish, reply_model = None, None, {}, None, None
    try:
        reply = get_json(base + "/v1/chat/completions", {
            "model": model, "messages": [{"role": "user", "content": prompt}],
            "seed": sampling_seed, **GENERATION,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "fictional_tool_plan", "strict": True, "schema": plan_schema(),
            }},
        }, timeout=request_timeout)
        reply_model = reply.get("model")
        if reply_model != model:
            raise RuntimeError("served model identity mismatch")
        answer = reply["choices"][0]["message"]["content"]
        if not isinstance(answer, str):
            raise ValueError("completion has no text")
        finish = reply["choices"][0].get("finish_reason")
        usage = reply.get("usage", {})
    except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as exc:
        error = f"{type(exc).__name__}:{reply_model or 'unresolved'}"
    elapsed = time.monotonic() - started
    return {
        "task_id": task, "seed": seed, "candidate_id": candidate, "model": model, "style": style,
        "response": answer, "generation_seed": sampling_seed, "finish_reason": finish,
        "reply_model": reply_model,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "usage": usage,
        "generation_error": error, "generation_seconds": round(elapsed, 6), "cost_usd": 0.0,
        **score_plan(episode, answer, model_ok=error is None),
    }


def collect_model(args, run: Path, model: str, jobs: list[tuple[str, int, str]]) -> list[dict]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    command = [str(args.server), "-m", str(args.weights / f"{model}.gguf"), "--alias", model,
               "--host", "127.0.0.1", "--port", str(port), "-c", str(2048 * args.slots),
               "-np", str(args.slots), "-t", str(args.threads), "-ngl", "0"]
    with (run / f"{model}.log").open("w") as log, (run / f"{model}.jsonl").open("x") as output:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(args.startup_timeout):
                if server.poll() is not None:
                    raise RuntimeError(f"model server exited during load: {model}")
                try:
                    if get_json(base + "/health", timeout=2).get("status") == "ok":
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError(f"timed out loading {model}")
            served_models = {entry["id"] for entry in get_json(base + "/v1/models").get("data", [])}
            if model not in served_models:
                raise RuntimeError(f"registered model alias unavailable: {sorted(served_models)}")
            rows = []
            with ThreadPoolExecutor(args.slots) as pool:
                for index, row in enumerate(pool.map(lambda job: generate(job, model, base, args.request_timeout), jobs), 1):
                    output.write(json.dumps(row, sort_keys=True) + "\n")
                    output.flush()
                    rows.append(row)
                    if index % 12 == 0:
                        print(f"{model}: {index}/{len(jobs)}", flush=True)
            return rows
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Prospectively fixed JSON array, or prior run manifest, of task_id and seed rows")
    parser.add_argument("--split", choices=("pilot", "development", "calibration", "test"), default="pilot")
    parser.add_argument("--role", choices=("exploratory_local_pilot", "registered_split"), default="exploratory_local_pilot")
    parser.add_argument("--prior-run", type=Path, action="append", default=[], help="Previously collected rows for the same episode manifest, repeatable")
    parser.add_argument("--model-ids", help="Comma-separated pinned model IDs to collect")
    parser.add_argument("--startup-timeout", type=int, default=600, help="Seconds to wait for a local model to load")
    parser.add_argument("--request-timeout", type=int, default=300, help="Seconds to wait for a completion")
    parser.add_argument("--pilot-seed", type=int, default=PILOT_SEED)
    parser.add_argument("--pilot-per-task", type=int, default=PILOT_PER_TASK)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--slots", type=int, default=4)
    args = parser.parse_args()
    if args.slots < 1 or args.threads < 1:
        parser.error("--slots and --threads must be positive")
    if args.manifest:
        manifest_input = json.loads(args.manifest.read_text())
        if isinstance(manifest_input, dict) and args.split in {"development", "calibration", "test"}:
            entries = manifest_input.get(f"{args.split}_episode_ids")
            args.role = "registered_split"
            if not entries:
                parser.error(f"registration has no {args.split} episode IDs")
            entries = [{"task_id": identity[0], "seed": identity[1]} for identity in entries]
        else:
            entries = manifest_input.get("episodes", manifest_input) if isinstance(manifest_input, dict) else manifest_input
        episodes = [(row["task_id"], row["seed"]) for row in entries]
    else:
        rng = random.Random(args.pilot_seed)
        episodes = [(task, rng.getrandbits(63)) for task in PILOT_TASKS for _ in range(args.pilot_per_task)]
    if not episodes or len(set(episodes)) != len(episodes) or len({seed for _, seed in episodes}) != len(episodes):
        parser.error("episode tasks/seeds must be unique and nonempty")
    if any(task not in TASKS or type(seed) is not int or seed < 0 for task, seed in episodes):
        parser.error("all episodes need a known task and nonnegative integer seed")
    prior_rows: dict[tuple[str, int], list[dict]] = {(task, seed): [] for task, seed in episodes}
    prior_models: set[str] = set()
    if args.prior_run:
      for prior_run in args.prior_run:
        prior_manifest = json.loads((prior_run / "manifest.json").read_text())
        if prior_manifest["episodes"] != [{"task_id": task, "seed": seed} for task, seed in episodes]:
            parser.error("prior run uses a different episode manifest")
        for model, _, _ in MODELS:
            path = prior_run / f"{model}.jsonl"
            if not path.exists() or path.stat().st_size == 0:
                continue
            model_rows = [json.loads(line) for line in path.read_text().splitlines() if line]
            expected = {(task, seed, style) for task, seed in episodes for style in STYLES}
            observed = {(row["task_id"], row["seed"], row["style"]) for row in model_rows}
            if observed != expected or any(row["model"] != model for row in model_rows):
                parser.error(f"prior rows are incomplete or mismatched for {model}")
            if model in prior_models:
                parser.error(f"model {model} appears in more than one --prior-run")
            prior_models.add(model)
            for row in model_rows:
                prior_rows[(row["task_id"], row["seed"])].append(row)
    requested_models = set(args.model_ids.split(",")) if args.model_ids else {model for model, _, _ in MODELS}
    known_models = {model for model, _, _ in MODELS}
    if not requested_models or not requested_models <= known_models:
        parser.error("--model-ids must be a nonempty subset of the pinned model IDs")
    if requested_models & prior_models:
        parser.error("the selected model was already collected in --prior-run")
    if requested_models | prior_models != known_models:
        parser.error("collection and prior run must together cover the complete registered model roster")
    args.run.mkdir(parents=True, exist_ok=False)
    jobs = [(task, seed, style) for task, seed in episodes for style in STYLES]
    collector_hash = sha256(Path(__file__))
    sandbox_hash = sha256(Path(__file__).with_name("sandbox.py"))
    analysis_hash = sha256(Path(__file__).with_name("analysis.py"))
    model_manifest = [{"id": model, "hub_repo": repo, "hub_revision": revision,
                       "sha256": sha256(args.weights / f"{model}.gguf")} for model, repo, revision in MODELS]
    runtime_version = subprocess.check_output([str(args.server), "--version"], stderr=subprocess.STDOUT, text=True).strip()
    runtime_hash = sha256(args.server)
    pipeline_identity = {
        "collector_sha256": collector_hash, "sandbox_sha256": sandbox_hash,
        "analysis_sha256": analysis_hash, "models": model_manifest,
        "pipeline_registry_sha256": sha256(Path(__file__).with_name("pipeline.py")),
        "runtime_version": runtime_version, "runtime_sha256": runtime_hash,
        "generation": GENERATION, "styles": STYLES,
        "candidate_order": "sha256-seeded uniform permutation over lexicographically sorted roster per episode",
        "selection": "first-K validation-eligible candidate with fewest actions, then candidate ID",
        "primary_k": 6,
    }
    pipeline_sha256 = hashlib.sha256(json.dumps(pipeline_identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest = {
        "role": args.role,
        "split": args.split,
        "episodes": [{"task_id": task, "seed": seed} for task, seed in episodes],
        "models": model_manifest,
        "models_collected_here": sorted(requested_models), "models_imported_from_prior": sorted(prior_models),
        "runtime_version": runtime_version,
        "startup_timeout_seconds": args.startup_timeout,
        "request_timeout_seconds": args.request_timeout,
        "runtime_sha256": runtime_hash, "threads": args.threads, "slots": args.slots,
        "generation": GENERATION, "styles": STYLES, "pipeline_identity": pipeline_identity,
        "pipeline_sha256": pipeline_sha256,
    }
    (args.run / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    records = prior_rows
    for model, _, _ in MODELS:
        if model in prior_models or model not in requested_models:
            continue
        for row in collect_model(args, args.run, model, jobs):
            records[(row["task_id"], row["seed"])].append(row)
    with (args.run / "episodes.jsonl").open("x") as stream:
        for (task, seed), candidates in records.items():
            stream.write(json.dumps({"task_id": task, "seed": seed, "pipeline_sha256": pipeline_sha256,
                                     "candidates": candidates}, sort_keys=True) + "\n")
    print(f"Collected {len(jobs) * len(MODELS)} candidates over {len(episodes)} episodes", flush=True)


if __name__ == "__main__":
    main()
