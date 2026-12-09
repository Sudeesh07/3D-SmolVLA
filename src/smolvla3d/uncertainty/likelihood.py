"""Error-likelihood families for completion uncertainty.

The sigma head predicts a per-point scale sigma (trained as the mean of an exponential). For each
family, the normalised error r = d / sigma follows a fixed distribution whose shape is fitted by
maximum likelihood on validation (calibration) scenes; evaluation scenes then get NLL and PIT
coverage. The constant-sigma oracle uses the same family with sigma = mean error, so the comparison
isolates what sigma adds. All distances in metres.

    exponential  r ~ Exp(1)                     (no shape parameter; the training loss)
    halfnormal   r ~ |N(0, s^2)|                s fitted
    gamma        r ~ Gamma(k, scale=th)         k, th fitted
    lognormal    log r ~ N(mu, s^2)             mu, s fitted
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from smolvla3d.uncertainty.calibration import DEFAULT_LEVELS

FAMILIES = ("exponential", "halfnormal", "gamma", "lognormal")
EPS = 1e-9


def _r(d, sigma):
    d, sigma = np.asarray(d, np.float64), np.asarray(sigma, np.float64)
    return np.maximum(d, EPS) / np.maximum(sigma, EPS), np.maximum(sigma, EPS)


def fit(family: str, d, sigma) -> dict:
    r, _ = _r(d, sigma)
    if family == "exponential":
        return dict(family=family)
    if family == "halfnormal":
        return dict(family=family, s=float(np.sqrt(np.mean(r ** 2))))
    if family == "gamma":
        k, _, th = stats.gamma.fit(r, floc=0.0)
        return dict(family=family, k=float(k), theta=float(th))
    if family == "lognormal":
        lr = np.log(r)
        return dict(family=family, mu=float(lr.mean()), s=float(lr.std()))
    raise ValueError(family)


def _dist(p: dict):
    f = p["family"]
    if f == "exponential":
        return stats.expon()
    if f == "halfnormal":
        return stats.halfnorm(scale=p["s"])
    if f == "gamma":
        return stats.gamma(p["k"], scale=p["theta"])
    if f == "lognormal":
        return stats.lognorm(p["s"], scale=np.exp(p["mu"]))
    raise ValueError(f)


def nll(p: dict, d, sigma) -> float:
    """Mean negative log-likelihood of d (nats, density in 1/m): -log f(r) + log sigma."""
    r, s = _r(d, sigma)
    return float(np.mean(-_dist(p).logpdf(r) + np.log(s)))


def pit(p: dict, d, sigma) -> np.ndarray:
    r, _ = _r(d, sigma)
    return _dist(p).cdf(r)


def coverage(p: dict, d, sigma, levels=DEFAULT_LEVELS) -> np.ndarray:
    u = pit(p, d, sigma)
    return np.array([(u <= q).mean() for q in levels])


def calibration_error(p: dict, d, sigma, levels=DEFAULT_LEVELS) -> float:
    return float(np.mean(np.abs(coverage(p, d, sigma, levels) - np.asarray(levels))))
