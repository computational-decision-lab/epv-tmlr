"""Exact certification rules for fixed selected-action policies."""

import numpy as np
from scipy.stats import binom


METHODS = ("event_bonferroni", "event_holm", "task_bonferroni", "task_holm")


def holm(pvalues, delta):
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not 0 < delta < 1 or np.any(~np.isfinite(p) | (p < 0) | (p > 1)):
        raise ValueError("invalid Holm input")
    order = np.argsort(p, kind="stable")
    ordered = p[order]
    rejected = np.zeros(len(p), dtype=bool)
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and ordered[end] == ordered[index]:
            end += 1
        threshold = delta / (len(order) - index)
        if ordered[index] > threshold:
            break
        rejected[order[index:end]] = True
        index = end
    return rejected


def exact_pvalues(losses, counts, budgets):
    x, n, a = np.broadcast_arrays(losses, counts, budgets)
    if (np.any(~np.isfinite(x) | ~np.isfinite(n) | ~np.isfinite(a))
            or np.any((x < 0) | (x > n) | (x != np.floor(x)) | (n != np.floor(n)))
            or np.any((a <= 0) | (a >= 1))):
        raise ValueError("invalid binomial inputs")
    return binom.cdf(x, n, a)


def certify(pvalues, delta=0.05, *, active=None, supported=None):
    """Return one task mask per rule. Unavailable tasks stay in the family."""
    p = np.asarray(pvalues, dtype=float)
    active = np.ones_like(p, dtype=bool) if active is None else np.asarray(active, dtype=bool)
    if (p.ndim != 2 or active.shape != p.shape or len(p) == 0
            or not np.all(active.any(axis=1)) or not 0 < delta < 1
            or np.any(~np.isfinite(p[active]) | (p[active] < 0) | (p[active] > 1))):
        raise ValueError("invalid registered task family")
    supported = np.ones(len(p), dtype=bool) if supported is None else np.asarray(supported, dtype=bool)
    if supported.shape != (len(p),):
        raise ValueError("one support flag is required per task")
    p = np.where(supported[:, None], p, 1.0)
    event_holm = np.ones_like(active)
    event_holm[active] = holm(p[active], delta)
    task_p = np.where(active, p, 0).max(axis=1)
    return {
        "event_bonferroni": np.all(~active | (p <= delta / active.sum()), axis=1),
        "event_holm": event_holm.all(axis=1),
        "task_bonferroni": task_p <= delta / len(task_p),
        "task_holm": holm(task_p, delta),
    }


def certifying_tasks(losses, counts, budgets, delta=0.05, *, supported=None):
    """Build task-by-component p-values and return certification masks."""
    losses = np.asarray(losses, dtype=int)
    counts = np.asarray(counts, dtype=int)
    budgets = np.asarray(budgets, dtype=float)
    if losses.ndim != 2 or counts.ndim != 2 or budgets.shape != losses.shape:
        raise ValueError("losses, counts and budgets must have equal 2-D shape")
    if losses.shape != counts.shape:
        raise ValueError("losses and counts must have equal shape")
    pvalues = exact_pvalues(losses, counts, budgets)
    return certify(pvalues, delta, supported=supported)
