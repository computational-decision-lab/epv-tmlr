"""SCoRE-SDR batch selector used for the native baseline comparison.

This is a self-contained port of the binary-loss implementation registered in
the original evaluation code. It follows Bai and Jin (2026), Algorithm 2 and
Equation (5.1). Lower scores are safer. The guarantee is expected selected-
discovery risk for the unlabeled score batch. It does not become a task-local
conditional-risk certificate merely by applying it to one action per episode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ScoreSDRSelection:
    """Batch selection returned by the binary-risk SCoRE-SDR procedure."""

    evalues: np.ndarray
    selected: np.ndarray
    ebh_threshold: float
    alpha: float
    gamma: float


def score_sdr_select(
    calibration_scores: Sequence[float],
    calibration_losses: Sequence[bool | int],
    test_scores: Sequence[float],
    *,
    alpha: float,
    gamma: float | None = None,
) -> ScoreSDRSelection:
    """Apply SCoRE-SDR to binary post-selection losses.

    ``calibration_scores`` and ``test_scores`` use the same lower-is-safer
    score convention as the original implementation. Calibration losses are
    binary and the test batch is unlabeled. Ties use the original right-sided
    threshold searches and stable NumPy ordering.
    """

    cal_scores = np.asarray(list(calibration_scores), dtype=float)
    cal_losses = np.asarray(list(calibration_losses), dtype=float)
    live_scores = np.asarray(list(test_scores), dtype=float)
    if len(cal_scores) != len(cal_losses):
        raise ValueError("calibration_scores and calibration_losses must have equal length")
    if np.any(~np.isfinite(cal_scores)) or np.any(~np.isfinite(live_scores)):
        raise ValueError("scores must be finite")
    if np.any((cal_losses < 0.0) | (cal_losses > 1.0)):
        raise ValueError("binary calibration losses must lie in [0, 1]")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    gamma_value = float(alpha if gamma is None else gamma)
    if gamma_value <= 0.0:
        raise ValueError("gamma must be positive")

    n = len(cal_scores)
    m = len(live_scores)
    if n == 0 or m == 0:
        return ScoreSDRSelection(
            evalues=np.zeros(m, dtype=float),
            selected=np.zeros(m, dtype=bool),
            ebh_threshold=float("inf"),
            alpha=float(alpha),
            gamma=gamma_value,
        )

    thresholds = np.unique(np.concatenate([cal_scores, live_scores]))
    cal_order = np.argsort(cal_scores)
    sorted_cal_scores = cal_scores[cal_order]
    sorted_cal_losses = cal_losses[cal_order]
    cumulative_losses = np.cumsum(sorted_cal_losses)
    sorted_test_scores = np.sort(live_scores)

    def calibration_loss_sum(threshold: float) -> float:
        count = int(np.searchsorted(sorted_cal_scores, threshold, side="right"))
        return float(cumulative_losses[count - 1]) if count else 0.0

    def other_test_count(threshold: float, index: int) -> int:
        total = int(np.searchsorted(sorted_test_scores, threshold, side="right"))
        return total - int(live_scores[index] <= threshold)

    evalues = np.zeros(m, dtype=float)
    for index, score in enumerate(live_scores):
        candidate_evalues: list[float] = []
        for ell in (0.0, 1.0):
            feasible_thresholds: list[float] = []
            for threshold in thresholds:
                included = float(score <= threshold)
                numerator = calibration_loss_sum(float(threshold)) + ell * included
                denominator = 1 + other_test_count(float(threshold), index)
                estimated_sdr = numerator / denominator * m / (n + 1)
                if estimated_sdr <= gamma_value + 1e-12:
                    feasible_thresholds.append(float(threshold))
            if not feasible_thresholds:
                candidate_evalues.append(0.0)
                continue
            selected_threshold = max(feasible_thresholds)
            if score > selected_threshold:
                candidate_evalues.append(0.0)
                continue
            denominator = calibration_loss_sum(selected_threshold) + ell
            candidate_evalues.append(float("inf") if denominator <= 0.0 else (n + 1) / denominator)
        evalues[index] = min(candidate_evalues)

    order = np.argsort(-evalues)
    selected_count = 0
    for rank, index in enumerate(order, start=1):
        if evalues[index] >= m / (alpha * rank):
            selected_count = rank
    if selected_count == 0:
        threshold = float("inf")
        selected = np.zeros(m, dtype=bool)
    else:
        threshold = float(m / (alpha * selected_count))
        selected = evalues >= threshold
    return ScoreSDRSelection(
        evalues=evalues,
        selected=selected,
        ebh_threshold=threshold,
        alpha=float(alpha),
        gamma=gamma_value,
    )
