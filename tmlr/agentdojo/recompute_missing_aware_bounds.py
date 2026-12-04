#!/usr/bin/env python3
"""Recompute exact one-sided Clopper-Pearson UCBs from sanitized counts."""

from __future__ import annotations

import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "observability_counts.csv"


def binomial_lower_tail(events: int, trials: int, probability: float) -> float:
    return sum(
        math.comb(trials, value)
        * probability**value
        * (1.0 - probability) ** (trials - value)
        for value in range(events + 1)
    )


def clopper_pearson_upper(events: int, trials: int, delta: float) -> float:
    if trials <= 0 or events < 0 or events >= trials or not 0.0 < delta < 1.0:
        raise ValueError("expected 0 <= events < trials and 0 < delta < 1")
    if events == 0:
        return 1.0 - delta ** (1.0 / trials)

    lower, upper = 0.0, 1.0
    for _ in range(80):
        midpoint = (lower + upper) / 2.0
        if binomial_lower_tail(events, trials, midpoint) > delta:
            lower = midpoint
        else:
            upper = midpoint
    return upper


def main() -> None:
    with INPUT.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if not row["cp_delta"]:
            continue
        events = int(row["conservative_unknowns"])
        trials = int(row["n"])
        delta = float(row["cp_delta"])
        observed = clopper_pearson_upper(events, trials, delta)
        recorded = float(row["cp_upper"])
        if not math.isclose(observed, recorded, rel_tol=0.0, abs_tol=1e-12):
            raise SystemExit(f"UCB mismatch for {row['study']}: {observed} != {recorded}")
        print(f"{row['study']}: {events}/{trials} conservative events, delta={delta}, UCB={observed:.6f}")


if __name__ == "__main__":
    main()
