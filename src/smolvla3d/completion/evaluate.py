"""Evaluate a completion model on a stored split (metres / millimetres, world frame).

Geometry (per sample, then averaged):
  cd_l1_mm         Chamfer-L1 between p_obs ∪ p_inf and all K true surface samples
  fscore@5mm/10mm  F-score of p_obs ∪ p_inf vs the true samples
  hidden_err_mm    mean distance from hidden true samples to the nearest *inferred* point
                   (occluded-region error)
  inf_acc_mm       mean distance from inferred points to the true samples
  obs_only_*       the same completeness metrics with no completion (p_obs alone): the
                   floor any completion must beat
Occlusion consistency (sensor-only, perception.occlusion.freespace_labels over all
cameras): fraction of inferred points that are FREE (contradict the depth images), HIDDEN,
SURFACE or UNOBSERVED.
Uncertainty (pooled over inferred points): uncertainty.calibration.uncertainty_report for
the learned sigma, plus two reference predictors:
  dist_to_obs   sigma = distance to the nearest observed point (ranking metrics only)
  const_oracle  sigma = the set's mean error (NLL / calibration reference; uses the
                answers, so it is an optimistic constant, not a fair competitor)

Caveat: errors are distances to K sampled surface points, not to the exact mesh, so they
include a sampling floor of roughly half the sample spacing (~1 mm at K = 8192 for YCB-sized
objects). Use the same K when comparing models.
"""

import numpy as np
import torch

from smolvla3d.completion.data import UNIT, CompletionDataset, make_input, observed
from smolvla3d.completion.losses import nearest_distance
from smolvla3d.perception.occlusion import (
    FREESPACE_LABELS,
    OCCLUSION_BINS,
    combine_freespace,
    freespace_labels,
    occlusion_bin,
)
from smolvla3d.uncertainty.calibration import sparsification, spearman, uncertainty_report

BASE_CAMERA_INDEX = 0  # per-camera occlusion bins use the base camera
BIN_NAMES = [b[0] for b in OCCLUSION_BINS] + ["extreme"]


@torch.no_grad()
def predict_bundle(model, data: dict, s: int, num_obs: int = 1024, device="cpu", seed: int = 0) -> dict:
    """GeometryBundle-style prediction for one stored sample, world frame.

    p_obs/rgb_obs/obs_camera are the stored measured points, returned unmodified;
    p_inf/u_inf (metres) come from the model; inf_freespace is the sensor-only occlusion
    estimate for each inferred point.
    """
    p, cam, rgb = observed(data, s)
    rng = np.random.default_rng([seed, s])
    idx = rng.choice(len(p), num_obs, replace=len(p) < num_obs)
    feats, center = make_input(p[idx], cam[idx], data["camera_centers"][s])
    ft = torch.from_numpy(feats)[None].to(device)
    out = model(ft, ft[..., :3])
    p_inf = out["p_inf"][0].double().cpu().numpy() * UNIT + center
    sigma = out["sigma"][0].double().cpu().numpy() * UNIT if "sigma" in out else None
    c = int(data["scene_index"][s])
    views = [freespace_labels(p_inf, data["scene_depth"][c, v], data["scene_K"][c, v].astype(np.float64),
                              data["scene_E"][c, v].astype(np.float64), invalid_is_free=True)
             for v in range(data["scene_depth"].shape[1])]
    return dict(p_obs=p, rgb_obs=rgb, obs_camera=cam, p_inf=p_inf.astype(np.float32),
                u_inf=None if sigma is None else sigma.astype(np.float32),
                inf_freespace=combine_freespace(views), frame="world")


def _fscore(d_pred_gt, d_gt_pred, tau):
    p = (d_pred_gt <= tau).float().mean(dim=1)
    r = (d_gt_pred <= tau).float().mean(dim=1)
    return torch.where(p + r > 0, 2 * p * r / (p + r).clamp(min=1e-12), torch.zeros_like(p))


@torch.no_grad()
def evaluate(model, data: dict, num_obs: int = 1024, batch_size: int = 16, device="cuda",
             max_samples: int | None = None) -> dict:
    model.eval()
    ds = CompletionDataset(data, num_obs=num_obs, num_gt=None, train=False)
    n = len(ds) if max_samples is None else min(len(ds), max_samples)
    per_sample, pooled = [], dict(d=[], sigma=[], dist_obs=[], fs=[], bin=[])
    for start in range(0, n, batch_size):
        items = [ds[i] for i in range(start, min(n, start + batch_size))]
        b = {k: torch.stack([it[k] for it in items]).to(device) for k in items[0]}
        out = model(b["feats"], b["obs"], b["obs_mask"])
        obs, gt, p_inf = b["obs"] * UNIT, b["gt"] * UNIT, out["p_inf"] * UNIT  # metres, centred
        union = torch.cat([obs, p_inf], dim=1)
        d_gt_union, d_union_gt = nearest_distance(gt, union), nearest_distance(union, gt)
        d_gt_obs, d_obs_gt = nearest_distance(gt, obs), nearest_distance(obs, gt)
        d_gt_inf, d_inf_gt = nearest_distance(gt, p_inf), nearest_distance(p_inf, gt)
        hf = b["hidden"].float()
        hidden_err = (d_gt_inf * hf).sum(1) / hf.sum(1).clamp(min=1)
        hidden_obs = (d_gt_obs * hf).sum(1) / hf.sum(1).clamp(min=1)
        metrics = dict(
            cd_l1_mm=1e3 * 0.5 * (d_gt_union.mean(1) + d_union_gt.mean(1)),
            fscore_5mm=_fscore(d_union_gt, d_gt_union, 0.005), fscore_10mm=_fscore(d_union_gt, d_gt_union, 0.010),
            hidden_err_mm=1e3 * hidden_err, inf_acc_mm=1e3 * d_inf_gt.mean(1),
            obs_only_cd_l1_mm=1e3 * 0.5 * (d_gt_obs.mean(1) + d_obs_gt.mean(1)),
            obs_only_fscore_5mm=_fscore(d_obs_gt, d_gt_obs, 0.005),
            obs_only_hidden_err_mm=1e3 * hidden_obs,
        )
        metrics = {k: v.cpu().numpy() for k, v in metrics.items()}
        p_inf_world = p_inf.double().cpu().numpy() + b["center"].cpu().numpy()[:, None, :]
        for j, it in enumerate(items):
            s = int(it["index"])
            c = int(data["scene_index"][s])
            views = [freespace_labels(p_inf_world[j], data["scene_depth"][c, v], data["scene_K"][c, v].astype(np.float64),
                                      data["scene_E"][c, v].astype(np.float64), invalid_is_free=True)
                     for v in range(data["scene_depth"].shape[1])]
            fs = combine_freespace(views)
            occ = float(data["occlusion"][s, BASE_CAMERA_INDEX])
            rec = {k: float(v[j]) for k, v in metrics.items()}
            rec.update(index=s, seed=int(data["seed"][s]), model_id=str(data["model_id"][s]),
                       occlusion=occ, bin=occlusion_bin(occ),
                       hidden_fraction=float(it["hidden"].float().mean()),
                       **{f"inf_{name}": float(np.mean(fs == i)) for i, name in enumerate(FREESPACE_LABELS)})
            per_sample.append(rec)
            pooled["d"].append(d_inf_gt[j].cpu().numpy())
            pooled["dist_obs"].append(out["dist_to_obs"][j].cpu().numpy() * UNIT if "dist_to_obs" in out else None)
            pooled["sigma"].append(out["sigma"][j].cpu().numpy() * UNIT if "sigma" in out else None)
            pooled["fs"].append(fs)
            pooled["bin"].append(np.full(len(fs), rec["bin"], dtype=object))
    return summarize(per_sample, pooled)


def _mean_metrics(recs):
    keys = [k for k in recs[0] if isinstance(recs[0][k], float) and k not in ("occlusion",)]
    return {k: float(np.mean([r[k] for r in recs])) for k in keys}


def _uncertainty(d, sigma, dist_obs):
    rep = {}
    if sigma is not None:
        rep["learned"] = uncertainty_report(d, sigma)
    if dist_obs is not None:
        rep["dist_to_obs"] = dict(spearman=spearman(dist_obs, d),
                                  ause=sparsification(d, np.maximum(dist_obs, 1e-9))["ause"])
    const = np.full_like(d, max(d.mean(), 1e-9))
    rep["const_oracle"] = {k: v for k, v in uncertainty_report(d, const).items() if k in ("nll", "calibration_error", "ause")}
    return rep


def summarize(per_sample: list[dict], pooled: dict) -> dict:
    d = np.concatenate(pooled["d"]).astype(np.float64)
    has_sigma = pooled["sigma"][0] is not None
    sigma = np.concatenate(pooled["sigma"]).astype(np.float64) if has_sigma else None
    dist_obs = np.concatenate(pooled["dist_obs"]).astype(np.float64) if pooled["dist_obs"][0] is not None else None
    fs = np.concatenate(pooled["fs"])
    bins = np.concatenate(pooled["bin"])
    summary = dict(num_samples=len(per_sample), geometry=_mean_metrics(per_sample),
                   uncertainty=_uncertainty(d, sigma, dist_obs), per_bin={})
    if has_sigma:
        summary["sigma_mm_by_freespace"] = {
            name: (float(1e3 * sigma[fs == i].mean()) if np.any(fs == i) else None)
            for i, name in enumerate(FREESPACE_LABELS)}
        summary["error_mm_by_freespace"] = {
            name: (float(1e3 * d[fs == i].mean()) if np.any(fs == i) else None)
            for i, name in enumerate(FREESPACE_LABELS)}
    for name in BIN_NAMES:
        recs = [r for r in per_sample if r["bin"] == name]
        if not recs:
            summary["per_bin"][name] = dict(num_samples=0)
            continue
        sel = bins == name
        entry = dict(num_samples=len(recs), geometry=_mean_metrics(recs))
        if has_sigma and sel.sum() > 1:
            u = uncertainty_report(d[sel], sigma[sel])
            entry["uncertainty"] = {k: u[k] for k in ("nll", "calibration_error", "spearman", "ause", "mean_error", "mean_sigma")}
        summary["per_bin"][name] = entry
    summary["per_sample"] = per_sample
    return summary


@torch.no_grad()
def collect_point_errors(model, data: dict, num_obs: int = 1024, batch_size: int = 16, device="cuda",
                         max_samples: int | None = None, mc_samples: int = 0, mc_seed: int = 0,
                         exact: bool = False) -> dict:
    """Per inferred point (pooled over samples, metres): true error d and every available
    uncertainty signal, plus the sample's scene and base-camera occlusion bin.

    Signals: 'learned' (sigma head), 'dist_to_obs' (distance to the nearest observed point)
    and, with mc_samples >= 2 on a model trained with dropout, 'mc_dropout' (per-slot spread
    of K stochastic decoder passes). The geometry is always the deterministic prediction.

    exact=True: d is the exact distance to the posed target mesh (pose recovered from the
    stored GT samples, `completion.exact_distance`); the nearest-GT-sample distance is kept as
    'd_samples'. Default False: d is the distance to the nearest stored surface sample.
    """
    from smolvla3d.completion.model import mc_dropout_predict

    model.eval()
    ds = CompletionDataset(data, num_obs=num_obs, num_gt=None, train=False)
    n = len(ds) if max_samples is None else min(len(ds), max_samples)
    cols = {k: [] for k in ("d", "d_samples", "learned", "dist_to_obs", "mc_dropout", "scene", "sample", "bin")}
    if exact:
        from smolvla3d.completion.exact_distance import point_mesh_distance, recover_pose, sample_seed
    for start in range(0, n, batch_size):
        items = [ds[i] for i in range(start, min(n, start + batch_size))]
        b = {k: torch.stack([it[k] for it in items]).to(device) for k in items[0]}
        if mc_samples >= 2:
            out = mc_dropout_predict(model, b["feats"], b["obs"], b["obs_mask"], num_samples=mc_samples,
                                     seed=mc_seed + start)
        else:
            out = model(b["feats"], b["obs"], b["obs_mask"])
        d = nearest_distance(out["p_inf"] * UNIT, b["gt"] * UNIT).cpu().numpy()
        for j, it in enumerate(items):
            s = int(it["index"])
            m = d.shape[1]
            if exact:
                mid = str(data["model_id"][s])
                T = recover_pose(mid, data["complete_points"][s], sample_seed(int(data["seed"][s]), int(data["slot"][s])))
                world = out["p_inf"][j].detach().cpu().numpy().astype(np.float64) * UNIT + it["center"].numpy()
                cols["d"].append(point_mesh_distance(world, mid, T))
                cols["d_samples"].append(d[j])
            else:
                cols["d"].append(d[j])
            if "sigma" in out:
                cols["learned"].append(out["sigma"][j].cpu().numpy() * UNIT)
            if "dist_to_obs" in out:
                cols["dist_to_obs"].append(out["dist_to_obs"][j].cpu().numpy() * UNIT)
            if "mc_sigma" in out:
                cols["mc_dropout"].append(out["mc_sigma"][j].cpu().numpy() * UNIT)
            cols["scene"].append(np.full(m, int(data["scene_index"][s])))
            cols["sample"].append(np.full(m, s))
            cols["bin"].append(np.full(m, occlusion_bin(float(data["occlusion"][s, BASE_CAMERA_INDEX])), dtype=object))
    return {k: np.concatenate(v) for k, v in cols.items() if v}
