"""Statistics for closed-loop and offline evaluation (numpy + stdlib only).

  wilson_interval      binomial confidence interval for a success rate (k of n)
  bootstrap_ci         percentile bootstrap CI of any statistic of one sample
  paired_bootstrap     difference between two configurations evaluated on the *same*
                       episodes (same seeds / scenes), resampling episodes jointly;
                       optional strata (e.g. occlusion bins) are resampled separately so
                       every bootstrap replicate keeps the per-stratum counts

All randomness comes from an explicit seed, so reported intervals are reproducible.
"""

from statistics import NormalDist
from typing import Callable

import numpy as np


def _z(confidence: float) -> float:
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    return NormalDist().inv_cdf(0.5 + confidence / 2)


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials; (nan, nan) when n == 0."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if n == 0:
        return float("nan"), float("nan")
    z = _z(confidence)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, centre - half)  # exact endpoints (no round-off at k = 0 or n)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return float(lo), float(hi)


def bootstrap_ci(values, statistic: Callable = np.mean, n_boot: int = 10000, confidence: float = 0.95,
                 seed: int = 0) -> dict:
    """Percentile bootstrap of statistic(values)."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("values must be a non-empty 1-D array")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    reps = np.array([statistic(x[i]) for i in idx])
    alpha = (1 - confidence) / 2
    return dict(estimate=float(statistic(x)), ci_lo=float(np.quantile(reps, alpha)),
                ci_hi=float(np.quantile(reps, 1 - alpha)), n=int(len(x)), n_boot=n_boot, seed=seed)


def paired_bootstrap(a, b, n_boot: int = 10000, confidence: float = 0.95, seed: int = 0, strata=None) -> dict:
    """Bootstrap of mean(b - a) over paired episodes.

    a, b: per-episode outcomes (e.g. 0/1 success) of the baseline and the candidate on the
    same episodes, in the same order. Returns the observed mean difference, a percentile CI
    and a two-sided bootstrap p-value (2 * the smaller tail mass at 0, capped at 1).
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError(f"a and b must be equal-length non-empty 1-D arrays, got {a.shape}, {b.shape}")
    d = b - a
    rng = np.random.default_rng(seed)
    if strata is None:
        groups = [np.arange(len(d))]
    else:
        strata = np.asarray(strata)
        if strata.shape != d.shape:
            raise ValueError("strata must have the same length as a and b")
        groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    reps = np.zeros(n_boot)
    for g in groups:
        draws = g[rng.integers(0, len(g), size=(n_boot, len(g)))]
        reps += d[draws].sum(axis=1)
    reps /= len(d)
    alpha = (1 - confidence) / 2
    p = 2 * min(np.mean(reps <= 0), np.mean(reps >= 0))
    return dict(mean_diff=float(d.mean()), ci_lo=float(np.quantile(reps, alpha)),
                ci_hi=float(np.quantile(reps, 1 - alpha)), p_value=float(min(1.0, p)),
                n=int(len(d)), n_boot=n_boot, seed=seed, stratified=strata is not None)
