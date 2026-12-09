"""Compare uncertainty signals on equal terms (pure numpy).

Every signal (learned sigma, MC-dropout spread, distance to the nearest observed point,
...) is treated as a score where higher = less reliable. Points are split by *scene*
into a calibration half and an evaluation half (points of one scene are never on both
sides). For each signal, on the evaluation half:

  raw          uncertainty_report(d, score): NLL / coverage ECE / Spearman / AUSE. NLL and
               coverage use the score as an exponential mean, which only makes sense for
               signals in metres (all signals here are); a heuristic's raw calibration is
               expected to be poor, that is the point of the recalibrated rows.
  quantile     QuantileRecalibrator fitted on the calibration half: coverage ECE
  confidence   ConfidenceCalibrator P(d <= tau | score) fitted on the calibration half:
               binary ECE / MCE / Brier, next to the base-rate predictor (constant
               P = calibration-half frequency), which every useful signal must beat on
               Brier score.

Ranking metrics (Spearman, AUSE) do not change under monotone recalibration, so they
are reported once, from the raw rows.
"""

import numpy as np

from smolvla3d.uncertainty.calibration import DEFAULT_LEVELS, uncertainty_report
from smolvla3d.uncertainty.isotonic import ConfidenceCalibrator, QuantileRecalibrator, binary_reliability

SIGMA_FLOOR = 1e-5  # metres; heuristic scores can be exactly 0


def scene_split(scene_ids, calib_fraction: float = 0.5, seed: int = 0) -> np.ndarray:
    """Boolean mask: True = calibration point. Whole scenes go to one side."""
    scene_ids = np.asarray(scene_ids)
    scenes = np.unique(scene_ids)
    if len(scenes) < 2:
        raise ValueError("need at least two scenes to split calibration from evaluation")
    rng = np.random.default_rng(seed)
    n_cal = int(round(calib_fraction * len(scenes)))
    n_cal = min(max(n_cal, 1), len(scenes) - 1)
    calib_scenes = rng.choice(scenes, n_cal, replace=False)
    return np.isin(scene_ids, calib_scenes)


def _subsample(n: int, max_n: int | None, rng) -> np.ndarray:
    if max_n is None or n <= max_n:
        return np.arange(n)
    return np.sort(rng.choice(n, max_n, replace=False))


def compare_signals(d, signals: dict, scene_ids, tau: float = 0.005, levels=DEFAULT_LEVELS,
                    calib_fraction: float = 0.5, seed: int = 0, max_fit_points: int | None = 200_000,
                    groups=None) -> dict:
    """d (N,) errors in metres; signals {name: (N,) score}; scene_ids (N,).

    groups: optional (N,) labels (e.g. occlusion bins); metrics are also reported per
    group on the evaluation half (calibrators are always fitted on the whole calibration
    half). Returns {"split": ..., "signals": {name: {...}}, "rows": [flat rows for parquet]}.
    """
    d = np.asarray(d, dtype=np.float64).ravel()
    calib = scene_split(scene_ids, calib_fraction, seed)
    ev = ~calib
    rng = np.random.default_rng(seed)
    fit_idx = np.flatnonzero(calib)[_subsample(int(calib.sum()), max_fit_points, rng)]
    label_ev = (d[ev] <= tau).astype(np.float64)
    base_rate = float(np.mean(d[calib] <= tau))
    base = binary_reliability(np.full(int(ev.sum()), base_rate), label_ev)
    out = dict(split=dict(calib_points=int(calib.sum()), eval_points=int(ev.sum()),
                          calib_scenes=int(len(np.unique(np.asarray(scene_ids)[calib]))),
                          eval_scenes=int(len(np.unique(np.asarray(scene_ids)[ev]))), seed=seed, tau=tau),
               base_rate=dict(p=base_rate, brier=base["brier"], ece=base["ece"]), signals={})
    rows = [dict(signal="base_rate", group="all", tau=tau, conf_brier=base["brier"], conf_ece=base["ece"],
                 n=int(ev.sum()))]
    group_arr = None if groups is None else np.asarray(groups)
    for name, score in signals.items():
        s = np.maximum(np.asarray(score, dtype=np.float64).ravel(), SIGMA_FLOOR)
        if s.shape != d.shape:
            raise ValueError(f"signal {name!r} has shape {s.shape}, expected {d.shape}")
        qcal = QuantileRecalibrator.fit(d[fit_idx], s[fit_idx])
        ccal = ConfidenceCalibrator.fit(s[fit_idx], d[fit_idx], tau=tau)
        entry = {}
        selections = [("all", ev)]
        if group_arr is not None:
            selections += [(str(g), ev & (group_arr == g)) for g in np.unique(group_arr[ev])]
        for gname, sel in selections:
            if sel.sum() < 2:
                continue
            raw = uncertainty_report(d[sel], s[sel], levels)
            conf = binary_reliability(ccal(s[sel]), (d[sel] <= tau).astype(np.float64))
            rec = dict(n=int(sel.sum()), mean_error=raw["mean_error"], spearman=raw["spearman"], ause=raw["ause"],
                       raw_nll=raw["nll"], raw_coverage_ece=raw["calibration_error"],
                       recal_coverage_ece=qcal.calibration_error(d[sel], s[sel], levels),
                       conf_ece=conf["ece"], conf_mce=conf["mce"], conf_brier=conf["brier"],
                       conf_base_rate=conf["base_rate"])
            if gname == "all":
                rec["reliability"] = {k: conf[k] for k in ("bin_edges", "bin_count", "bin_confidence", "bin_accuracy")}
                rec["recal_coverage"] = qcal.coverage(d[sel], s[sel], levels).tolist()
                rec["raw_coverage"] = list(raw["coverage"].values())
            entry[gname] = rec
            rows.append(dict(signal=name, group=gname, tau=tau,
                             **{k: v for k, v in rec.items() if not isinstance(v, (dict, list))}))
        out["signals"][name] = entry
    out["levels"] = [float(x) for x in levels]
    out["rows"] = rows
    return out
