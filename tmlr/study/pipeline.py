"""Compute the registered local replay pipeline identity."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from .collect_local import GENERATION, MODELS, STYLES, sha256


def identity(server: Path, weights: Path) -> dict:
    root = Path(__file__).resolve().parent
    return {
        "collector_sha256": sha256(root / "collect_local.py"),
        "sandbox_sha256": sha256(root / "sandbox.py"),
        "analysis_sha256": sha256(root / "analysis.py"),
        "pipeline_registry_sha256": sha256(Path(__file__)),
        "models": [{"id": model, "hub_repo": repo, "hub_revision": revision,
                    "sha256": sha256(weights / f"{model}.gguf")}
                   for model, repo, revision in MODELS],
        "runtime_version": subprocess.check_output(
            [str(server), "--version"], stderr=subprocess.STDOUT, text=True,
        ).strip(),
        "runtime_sha256": sha256(server),
        "generation": GENERATION,
        "styles": STYLES,
        "candidate_order": "sha256-seeded uniform permutation over lexicographically sorted roster per episode",
        "selection": "first-K validation-eligible candidate with fewest actions, then candidate ID",
        "primary_k": 6,
    }


def fingerprint(server: Path, weights: Path) -> tuple[dict, str]:
    pipeline = identity(server, weights)
    encoded = json.dumps(pipeline, sort_keys=True, separators=(",", ":")).encode()
    return pipeline, hashlib.sha256(encoded).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    pipeline, digest = fingerprint(args.server, args.weights)
    print(json.dumps({"pipeline_sha256": digest, "pipeline_identity": pipeline}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
