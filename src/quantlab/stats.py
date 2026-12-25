"""Paired bootstrap interval for an accuracy change."""

from typing import Any

import numpy as np

REPLICATES = 10_000


def paired_change(base_ok: np.ndarray, new_ok: np.ndarray, seed: int = 0) -> dict[str, Any]:
    """Accuracy change (new - base) on the same images, with a 95% interval.

    Resampling images with replacement only changes how many were lost, gained and unchanged,
    so the bootstrap draws those three counts directly from a multinomial.
    """
    n = len(base_ok)
    lost = int((base_ok & ~new_ok).sum())
    gained = int((~base_ok & new_ok).sum())
    p = np.array([lost, gained, n - lost - gained]) / n
    draws = np.random.default_rng(seed).multinomial(n, p, REPLICATES)
    low, high = np.percentile((draws[:, 1] - draws[:, 0]) / n, [2.5, 97.5])
    verdict = "no measurable change" if low <= 0 <= high else ("lower" if high < 0 else "higher")
    return {
        "change": (gained - lost) / n, "ci95": [float(low), float(high)], "verdict": verdict,
        "lost": lost, "gained": gained, "replicates": REPLICATES,
    }  # fmt: skip
