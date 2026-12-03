"""Bootstrap confidence intervals and verification error rates."""
from __future__ import annotations

from typing import Callable

import numpy as np


def bootstrap_ci(
    values,
    stat: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap. Returns (point estimate, lower, upper). NaNs are dropped."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    if stat is np.mean:
        boots = x[idx].mean(axis=1)
    else:
        boots = np.array([stat(x[i]) for i in idx])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(stat(x)), float(lo), float(hi)


def fmt_ci(values, digits: int = 3, **kw) -> str:
    m, lo, hi = bootstrap_ci(values, **kw)
    if np.isnan(m):
        return "n/a"
    return f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def eer(target_scores, nontarget_scores) -> tuple[float, float]:
    """Equal error rate and the threshold at which it occurs. Higher score = same speaker."""
    tgt = np.asarray(target_scores, dtype=float)
    non = np.asarray(nontarget_scores, dtype=float)
    thresholds = np.sort(np.unique(np.concatenate([tgt, non])))
    # A trial is accepted when score >= threshold.
    frr = np.searchsorted(np.sort(tgt), thresholds, side="left") / len(tgt)
    far = 1.0 - np.searchsorted(np.sort(non), thresholds, side="left") / len(non)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(thresholds[i])


def threshold_at_far(nontarget_scores, far: float) -> float:
    """Threshold that accepts a fraction `far` of non-target trials."""
    return float(np.quantile(np.asarray(nontarget_scores, dtype=float), 1.0 - far))


def accept_rate(scores, threshold: float) -> float:
    return float(np.mean(np.asarray(scores, dtype=float) >= threshold))
