"""Post-hoc calibration of per-point uncertainty with isotonic regression (pure numpy).

Two calibrated quantities, both fitted on a calibration split and evaluated on a
disjoint split (never on the points they were fitted on):

1. **Confidence** c_i = P(d_i <= tau | score_i), e.g. tau = 5 mm. This is the [0, 1]
   per-point confidence the policy adapter consumes (a log-confidence attention bias).
   Fitted by isotonic regression of the indicator 1[d <= tau] on the score; the score
   can be any uncertainty signal (learned sigma, MC-dropout spread, distance to the
   nearest observed point), so heuristics and learned heads are calibrated the same way.
   Evaluated with binary reliability metrics (ECE, MCE, Brier).

2. **Recalibrated quantiles** of the error under the exponential model of
   uncertainty.calibration (Kuleshov et al. 2018): with PIT values
   u_i = F(d_i | sigma_i) = 1 - exp(-d_i / sigma_i), fit a monotone map R so that
   R(u) is uniform on the calibration split. Coverage at level p on new data is
   mean(R(u) <= p); the calibrated p-quantile of the error is F^-1(R^-1(p) | sigma).

`fit_isotonic` is the pool-adjacent-violators algorithm (weighted, ties in x pooled
first); predictions interpolate linearly between fitted points and are constant
beyond the ends (the same convention as scikit-learn's IsotonicRegression).
"""

from dataclasses import dataclass

import numpy as np

from smolvla3d.uncertainty.calibration import DEFAULT_LEVELS


def _pav(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted non-decreasing least-squares fit to y (already ordered by x)."""
    n = len(y)
    vals, wts, sizes = np.empty(n), np.empty(n), np.empty(n, dtype=np.int64)
    top = -1
    for i in range(n):
        top += 1
        vals[top], wts[top], sizes[top] = y[i], w[i], 1
        while top > 0 and vals[top - 1] > vals[top]:
            wt = wts[top - 1] + wts[top]
            vals[top - 1] = (vals[top - 1] * wts[top - 1] + vals[top] * wts[top]) / wt
            wts[top - 1] = wt
            sizes[top - 1] += sizes[top]
            top -= 1
    return np.repeat(vals[:top + 1], sizes[:top + 1])


@dataclass(frozen=True)
class IsotonicMap:
    x: np.ndarray  # strictly increasing knots
    y: np.ndarray  # fitted values at the knots (monotone)
    increasing: bool

    def __call__(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if not self.increasing:
            return np.interp(-x, -self.x[::-1], self.y[::-1])
        return np.interp(x, self.x, self.y)

    def to_dict(self) -> dict:
        return dict(x=self.x.tolist(), y=self.y.tolist(), increasing=self.increasing)

    @classmethod
    def from_dict(cls, d: dict) -> "IsotonicMap":
        return cls(np.asarray(d["x"], dtype=np.float64), np.asarray(d["y"], dtype=np.float64), bool(d["increasing"]))


def fit_isotonic(x, y, weights=None, increasing: bool = True, y_min: float | None = None,
                 y_max: float | None = None) -> IsotonicMap:
    """Monotone fit of y on x. Returns an IsotonicMap (knots at the unique x values)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    w = np.ones_like(x) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    if not (x.shape == y.shape == w.shape) or len(x) == 0:
        raise ValueError("x, y, weights must be non-empty and of equal length")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("x and y must be finite")
    xs = x if increasing else -x
    ux, inv = np.unique(xs, return_inverse=True)
    inv = inv.ravel()
    wsum = np.bincount(inv, weights=w)
    ymean = np.bincount(inv, weights=w * y) / wsum
    fitted = _pav(ymean, wsum)
    if y_min is not None or y_max is not None:
        fitted = np.clip(fitted, y_min, y_max)
    if increasing:
        return IsotonicMap(ux, fitted, True)
    return IsotonicMap(-ux[::-1], fitted[::-1], False)


# ---- 1. confidence P(d <= tau | score) --------------------------------------------

@dataclass(frozen=True)
class ConfidenceCalibrator:
    tau: float  # metres
    mapping: IsotonicMap

    @classmethod
    def fit(cls, score, d, tau: float = 0.005, higher_score_is_worse: bool = True) -> "ConfidenceCalibrator":
        label = (np.asarray(d, dtype=np.float64) <= tau).astype(np.float64)
        return cls(tau, fit_isotonic(score, label, increasing=not higher_score_is_worse, y_min=0.0, y_max=1.0))

    def __call__(self, score) -> np.ndarray:
        return np.clip(self.mapping(score), 0.0, 1.0)

    def to_dict(self) -> dict:
        return dict(tau=self.tau, mapping=self.mapping.to_dict())


def binary_reliability(prob, label, n_bins: int = 15) -> dict:
    """Equal-width reliability diagram data + ECE / MCE / Brier for predicted P(label = 1)."""
    p = np.asarray(prob, dtype=np.float64).ravel()
    y = np.asarray(label, dtype=np.float64).ravel()
    if p.shape != y.shape or len(p) == 0:
        raise ValueError("prob and label must be non-empty and of equal length")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must be in [0, 1]")
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins).astype(np.float64)
    conf = np.bincount(idx, weights=p, minlength=n_bins)
    acc = np.bincount(idx, weights=y, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        conf_m, acc_m = conf / count, acc / count
    gap = np.abs(acc_m - conf_m)
    nz = count > 0
    return dict(
        ece=float(np.sum(gap[nz] * count[nz]) / len(p)),
        mce=float(gap[nz].max()),
        brier=float(np.mean((p - y) ** 2)),
        base_rate=float(y.mean()),
        n=int(len(p)),
        bin_edges=edges.tolist(),
        bin_count=count.astype(int).tolist(),
        bin_confidence=[float(v) if c else None for v, c in zip(conf_m, nz)],
        bin_accuracy=[float(v) if c else None for v, c in zip(acc_m, nz)],
    )


# ---- 2. recalibrated quantiles under the exponential error model -------------------

def exponential_pit(d, sigma) -> np.ndarray:
    """u = F(d | sigma) = 1 - exp(-d / sigma) (probability integral transform)."""
    d = np.asarray(d, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    return -np.expm1(-d / sigma)


@dataclass(frozen=True)
class QuantileRecalibrator:
    mapping: IsotonicMap  # R: raw PIT -> calibrated PIT

    @classmethod
    def fit(cls, d, sigma) -> "QuantileRecalibrator":
        u = np.sort(exponential_pit(d, sigma))
        ecdf = np.arange(1, len(u) + 1, dtype=np.float64) / len(u)
        return cls(fit_isotonic(u, ecdf, increasing=True, y_min=0.0, y_max=1.0))

    def calibrated_pit(self, d, sigma) -> np.ndarray:
        return self.mapping(exponential_pit(d, sigma))

    def coverage(self, d, sigma, levels=DEFAULT_LEVELS) -> np.ndarray:
        u = self.calibrated_pit(d, sigma)
        return np.array([np.mean(u <= p) for p in levels])

    def calibration_error(self, d, sigma, levels=DEFAULT_LEVELS) -> float:
        return float(np.mean(np.abs(self.coverage(d, sigma, levels) - np.asarray(levels))))

    def quantile(self, sigma, p: float) -> np.ndarray:
        """Calibrated p-quantile of the error (metres) for each sigma."""
        y, x = self.mapping.y, self.mapping.x
        # R^-1(p): first knot where R reaches p (R is monotone, possibly flat)
        raw = float(np.interp(p, y, x)) if y[-1] > y[0] else float(x[0])
        raw = min(max(raw, 0.0), 1 - 1e-12)
        return -np.asarray(sigma, dtype=np.float64) * np.log1p(-raw)

    def to_dict(self) -> dict:
        return dict(mapping=self.mapping.to_dict())
