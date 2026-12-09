"""Calibration and usefulness metrics for per-point uncertainty (pure numpy).

Convention: each inferred point i has an error d_i >= 0 (distance
to the true surface, metres) and a predicted scale sigma_i > 0. The training loss
d/sigma + log(sigma) is the negative log-likelihood of d under an exponential
distribution with mean sigma (= a Laplace centred at 0 restricted to d >= 0, up to the
constant log 2). So sigma is directly the *expected distance to the surface*, and the
predictive p-quantile of d is  q_p = -sigma * ln(1 - p).

All metrics take flat arrays d, sigma of equal length (pool points over samples first,
or call per sample).
"""

import numpy as np

_trapezoid = getattr(np, "trapezoid", None) or np.trapz
DEFAULT_LEVELS = np.round(np.arange(0.05, 1.0, 0.05), 2)  # 0.05 ... 0.95


def _check(d, sigma):
    d = np.asarray(d, dtype=np.float64).ravel()
    sigma = np.asarray(sigma, dtype=np.float64).ravel()
    if d.shape != sigma.shape:
        raise ValueError(f"shape mismatch {d.shape} vs {sigma.shape}")
    if np.any(d < 0) or np.any(sigma <= 0):
        raise ValueError("need d >= 0 and sigma > 0")
    return d, sigma


def exponential_nll(d, sigma) -> float:
    """Mean of d/sigma + log(sigma) (the training loss; nats, sigma in metres)."""
    d, sigma = _check(d, sigma)
    return float(np.mean(d / sigma + np.log(sigma)))


def quantile(sigma, p):
    """Predictive p-quantile of the error under Exponential(mean=sigma)."""
    return -np.asarray(sigma, dtype=np.float64) * np.log1p(-np.asarray(p, dtype=np.float64))


def coverage(d, sigma, levels=DEFAULT_LEVELS) -> np.ndarray:
    """Empirical fraction of points with d <= q_p(sigma), for each level p.

    Perfect calibration gives coverage == levels; coverage below the diagonal means the
    uncertainty is overconfident.
    """
    d, sigma = _check(d, sigma)
    return np.array([np.mean(d <= quantile(sigma, p)) for p in levels])


def calibration_error(d, sigma, levels=DEFAULT_LEVELS) -> float:
    """Regression ECE: mean |coverage(p) - p| over levels (0 = perfectly calibrated)."""
    return float(np.mean(np.abs(coverage(d, sigma, levels) - np.asarray(levels))))


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x), dtype=np.float64)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv.ravel(), weights=ranks)
    return (sums / counts)[inv.ravel()]  # ties share their mean rank


def spearman(a, b) -> float:
    """Spearman rank correlation with average ranks for ties; NaN if either is constant."""
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    ra, rb = _average_ranks(a), _average_ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def sparsification(d, sigma, fractions=None) -> dict:
    """Sparsification curves (Ilg et al. 2018).

    Remove the fraction f of points with the highest sigma and report the mean error of
    the rest; the oracle removes by true error instead, and random removal stays flat.
    Curves are normalised by the mean error of all points. AUSE = area between the
    model curve and the oracle curve (0 = sigma ranks errors perfectly; random ordering
    gives roughly the area between the flat line and the oracle).
    """
    d, sigma = _check(d, sigma)
    if fractions is None:
        fractions = np.linspace(0.0, 0.99, 100)
    fractions = np.asarray(fractions, dtype=np.float64)
    n = len(d)
    base = d.mean()
    if n == 0 or base == 0:
        nan = np.full(len(fractions), np.nan)
        return dict(fractions=fractions, model=nan, oracle=nan, ause=float("nan"))

    def curve(order):  # order: indices sorted from most to least uncertain
        kept_sorted = d[order][::-1]  # least uncertain first
        csum = np.cumsum(kept_sorted)
        keep = np.maximum(1, np.round((1 - fractions) * n).astype(int))
        return csum[keep - 1] / keep / base

    model = curve(np.argsort(-sigma, kind="mergesort"))
    oracle = curve(np.argsort(-d, kind="mergesort"))
    ause = float(_trapezoid(model - oracle, fractions))
    return dict(fractions=fractions, model=model, oracle=oracle, ause=ause)


def uncertainty_report(d, sigma, levels=DEFAULT_LEVELS) -> dict:
    """All scalar uncertainty metrics in one dict (JSON-serialisable)."""
    d, sigma = _check(d, sigma)
    sp = sparsification(d, sigma)
    cov = coverage(d, sigma, levels)
    return dict(
        n=int(len(d)),
        mean_error=float(d.mean()),
        mean_sigma=float(sigma.mean()),
        nll=exponential_nll(d, sigma),
        calibration_error=float(np.mean(np.abs(cov - levels))),
        coverage={f"{p:.2f}": float(c) for p, c in zip(levels, cov)},
        spearman=spearman(sigma, d),
        ause=sp["ause"],
    )
