"""Fit and check the calibrated confidence c = P(d <= tau | sigma) of a trained fused completion model (`smolvla3d` env).

Runs the model on the validation split, computes the exact point-to-mesh error d of every inferred point, splits the
scenes in two halves (uncertainty.compare.scene_split, seed 0), fits an isotonic map sigma -> P(d <= tau) on the first
half and reports on the second half, for each tau:
  base rate P(d <= tau); reliability (expected calibration error, 15 bins); Brier score of c vs. the constant base rate
  (skill = 1 - Brier / Brier_const: > 0 means sigma carries information); AUROC of c for "d <= tau"; spread of c
  (5 / 50 / 95 % quantiles, share of points with c < 0.5).
A confidence that is ~1 everywhere is calibrated but useless to the policy, so the spread and skill matter as much as
the calibration error. Writes <out-dir>/report.json and <out-dir>/calibrator_tau<mm>mm.json (fitted on ALL val scenes,
for use by the policy; the held-out numbers above come from the half-split fit).

    PYTHONPATH=src python scripts/fit_confidence.py \
        --checkpoint $SMOLVLA3D_ROOT/outputs/completion_mv_v1/C_fused_4cams/best.pt \
        --data-root $SMOLVLA3D_ROOT/data/completion/v1 --out-dir $SMOLVLA3D_ROOT/outputs/confidence/C_fused_4cams
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_completion_mv import Model, prepare, to_dev  # noqa: E402

from smolvla3d.completion.data import UNIT, CompletionDataset, load_split  # noqa: E402
from smolvla3d.completion.exact_distance import point_mesh_distance, recover_pose, sample_seed  # noqa: E402
from smolvla3d.uncertainty.calibration import spearman  # noqa: E402
from smolvla3d.uncertainty.compare import scene_split  # noqa: E402
from smolvla3d.uncertainty.isotonic import ConfidenceCalibrator, binary_reliability  # noqa: E402
from smolvla3d.utils.run_info import add_smoke_flag, apply_smoke, git_info  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--taus-mm", type=float, nargs="+", default=[1.0, 2.0, 3.0, 5.0])
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--out-dir", required=True)
    add_smoke_flag(p)
    a = p.parse_args()
    a.smoke_overrides = apply_smoke(a, max_samples=16)
    return a


def auroc(score, label) -> float:
    """P(score of a positive > score of a negative), ties count 1/2 (Mann-Whitney)."""
    label = np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    from scipy.stats import rankdata

    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@torch.no_grad()
def collect(model, data, device, num_obs, max_samples):
    model.eval()
    ds = CompletionDataset(data, num_obs=num_obs, num_gt=None, train=False)
    n = len(ds) if max_samples is None else min(len(ds), max_samples)
    d_all, s_all, scene_all = [], [], []
    for b in DataLoader(torch.utils.data.Subset(ds, range(n)), batch_size=16, shuffle=False):
        b = to_dev(b, device)
        out, _ = model(b, data, device)
        for j in range(len(b["index"])):
            s = int(b["index"][j])
            mid = str(data["model_id"][s])
            T = recover_pose(mid, data["complete_points"][s], sample_seed(int(data["seed"][s]), int(data["slot"][s])))
            world = out["p_inf"][j].double().cpu().numpy() * UNIT + b["center"][j].cpu().numpy()
            d = point_mesh_distance(world, mid, T)
            d_all.append(d)
            s_all.append(out["sigma"][j].double().cpu().numpy() * UNIT)
            scene_all.append(np.full(len(d), int(data["seed"][s])))
    return np.concatenate(d_all), np.concatenate(s_all), np.concatenate(scene_all), n


def main():
    a = parse_args()
    if os.path.exists(a.out_dir) and os.listdir(a.out_dir):
        raise FileExistsError(f"{a.out_dir} is not empty")
    os.makedirs(a.out_dir, exist_ok=True)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    targs = ck["args"]
    if targs["model"] != "fused":
        raise ValueError("expects a --model fused checkpoint of scripts/train_completion_mv.py")
    device = "cuda"
    data = prepare(load_split(os.path.join(a.data_root, a.split)), targs["cameras"], targs["common_cameras"],
                   targs["min_common_points"])
    model = Model("fused", targs["num_inferred"], targs["features"], len(targs["cameras"])).to(device)
    model.load_state_dict(ck["model"])
    d, sigma, scene, n = collect(model, data, device, targs["num_obs"], a.max_samples)
    cal = scene_split(scene, seed=0)
    rep = dict(meta=dict(script="fit_confidence", args=vars(a), completion_args=targs, smoke=bool(a.smoke), **git_info()),
               samples=n, points=int(len(d)), error_mm=dict(mean=1e3 * float(d.mean()), median=1e3 * float(np.median(d)),
                                                            p90=1e3 * float(np.quantile(d, 0.9))),
               spearman_sigma_d=float(spearman(sigma, d)), per_tau={})
    for tau_mm in a.taus_mm:
        tau = tau_mm / 1e3
        cc = ConfidenceCalibrator.fit(sigma[cal], d[cal], tau=tau)
        c, y = cc(sigma[~cal]), d[~cal] <= tau
        base = float((d[cal] <= tau).mean())  # constant predictor: base rate of the fit half
        brier, brier_const = float(np.mean((c - y) ** 2)), float(np.mean((base - y) ** 2))
        rel = binary_reliability(c, y)
        rep["per_tau"][f"{tau_mm:g}mm"] = dict(
            base_rate=float(y.mean()), ece=float(rel["ece"]), brier=brier,
            brier_constant=brier_const, brier_skill=1 - brier / brier_const if brier_const > 0 else float("nan"),
            auroc=auroc(c, y), c_q05=float(np.quantile(c, 0.05)), c_median=float(np.median(c)),
            c_q95=float(np.quantile(c, 0.95)), frac_c_below_0_5=float((c < 0.5).mean()))
        full = ConfidenceCalibrator.fit(sigma, d, tau=tau)
        with open(os.path.join(a.out_dir, f"calibrator_tau{tau_mm:g}mm.json"), "w") as f:
            json.dump(dict(full.to_dict(), checkpoint=a.checkpoint, split=a.split, points=int(len(d)),
                           sigma_units="metres"), f)
    with open(os.path.join(a.out_dir, "report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "meta"}, indent=1))


if __name__ == "__main__":
    main()
