"""Train + evaluate completion and uncertainty with or without multi-view fusion (docs/METHOD.md §3.2-3.4; `smolvla3d` env).

Compares, on one v1 split (four cameras stored per scene):
  --model pointnet   the single-view-style CompletionNet (completion/model.py) on the points of --cameras (no fusion)
  --model fused      FusedCompletionNet reading a MultiViewSpatialFusion memory of the --cameras views
                     (token features: --features stem | vit | both; vit = frozen SmolVLA SigLIP features
                     precomputed by scripts/precompute_vision_features.py)
Every configuration trains and evaluates on the *same samples*: those with >= --min-common-points observed
points in the --common-cameras subset (default base + wrist, the smallest compared view set), so a model with
fewer views is never scored on objects it cannot see. Training budget = fixed epochs, same seed.

Evaluation (validation split; exact point-to-mesh error, completion.exact_distance):
  completion  mean / median exact error of inferred points, Chamfer-L1 (to GT samples), hidden-region error
  uncertainty likelihood families fitted on half of the val scenes, reported on the other half (NLL,
              calibration error; learned sigma vs the constant-sigma baseline), Spearman(sigma, d), AUSE
Writes <out-dir>/{best.pt, report.json}.

    PYTHONPATH=src python scripts/train_completion_mv.py --data-root $SMOLVLA3D_ROOT/data/completion/v1 \
        --model fused --cameras base_camera left_camera right_camera hand_camera --out-dir <dir>
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from smolvla3d.completion.data import UNIT, VISIBLE, CompletionDataset, load_split, select_cameras
from smolvla3d.completion.exact_distance import point_mesh_distance, recover_pose, sample_seed
from smolvla3d.completion.fused import FusedCompletionNet, fused_completion_losses
from smolvla3d.completion.losses import completion_losses, nearest_distance
from smolvla3d.completion.model import CompletionNet
from smolvla3d.fusion.model import MultiViewSpatialFusion
from smolvla3d.uncertainty import likelihood as lk
from smolvla3d.uncertainty.calibration import sparsification, spearman
from smolvla3d.uncertainty.compare import scene_split
from smolvla3d.utils.run_info import add_smoke_flag, apply_smoke, git_info


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", required=True)
    p.add_argument("--model", choices=["pointnet", "fused"], required=True)
    p.add_argument("--cameras", nargs="+", required=True)
    p.add_argument("--common-cameras", nargs="+", default=["base_camera", "hand_camera"])
    p.add_argument("--min-common-points", type=int, default=32)
    p.add_argument("--features", choices=["stem", "vit", "both"], default="both")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-obs", type=int, default=1024)
    p.add_argument("--num-gt", type=int, default=2048)
    p.add_argument("--num-inferred", type=int, default=1024)
    p.add_argument("--w-hidden", type=float, default=1.0)
    p.add_argument("--w-nll", type=float, default=0.1)
    p.add_argument("--w-mv", type=float, default=0.1)
    p.add_argument("--max-val-samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    add_smoke_flag(p)
    a = p.parse_args()
    a.smoke_overrides = apply_smoke(a, epochs=1, max_val_samples=16)
    return a


def prepare(data: dict, cameras, common, min_common):
    names = data["config"]["cameras"]
    cam_idx, common_idx = [names.index(c) for c in cameras], [names.index(c) for c in common]
    S = len(data["obs_offsets"]) - 1
    keep = np.array([np.isin(data["obs_camera"][data["obs_offsets"][s]:data["obs_offsets"][s + 1]], common_idx).sum()
                     >= min_common for s in range(S)])
    return select_cameras(data, cam_idx, keep=keep)


def scene_batch(data: dict, idx: torch.Tensor, device, features: bool):
    sc = data["scene_index"][idx.numpy()]
    rgb = torch.from_numpy(data["scene_rgb"][sc]).to(device).permute(0, 1, 4, 2, 3).float().div(255)
    depth = torch.from_numpy(data["scene_depth"][sc].astype(np.float32) / 1000.0).to(device)
    K = torch.from_numpy(data["scene_K"][sc]).to(device).float()
    E = torch.from_numpy(data["scene_E"][sc]).to(device).float()
    f = torch.from_numpy(np.asarray(data["scene_features"][sc], dtype=np.float32)).to(device) if features else None
    return dict(rgb=rgb, depth=depth, K=K, T_w2c=E), f


class Model(torch.nn.Module):
    def __init__(self, kind: str, num_inferred: int, features: str, num_views: int):
        super().__init__()
        self.kind = kind
        if kind == "pointnet":
            self.net = CompletionNet(num_inferred=num_inferred)
        else:
            self.uses_vit = features in ("vit", "both")
            self.fusion = MultiViewSpatialFusion(max_views=num_views, feat_dim=768 if self.uses_vit else None,
                                                 use_rgbd_stem=features in ("stem", "both"))
            self.net = FusedCompletionNet(num_inferred=num_inferred)

    def forward(self, b, data, device):
        if self.kind == "pointnet":
            return self.net(b["feats"], b["obs"], b["obs_mask"]), None
        views, f = scene_batch(data, b["index"], device, self.uses_vit)
        mem = self.fusion(**views, features=f)
        out = self.net(b["feats"], b["obs"], b["obs_mask"], b["center"].float(), mem,
                       views["depth"], views["K"], views["T_w2c"])
        return out, mem


def to_dev(b, device):
    return {k: (v.to(device) if k != "index" else v) for k, v in b.items()}


@torch.no_grad()
def evaluate(model, data, device, num_obs, max_samples=None):
    model.eval()
    ds = CompletionDataset(data, num_obs=num_obs, num_gt=None, train=False)
    n = len(ds) if max_samples is None else min(len(ds), max_samples)
    loader = DataLoader(torch.utils.data.Subset(ds, range(n)), batch_size=16, shuffle=False)
    cols = {k: [] for k in ("d", "sigma", "scene")}
    per_sample = []
    for b in loader:
        b = to_dev(b, device)
        out, _ = model(b, data, device)
        p_inf = out["p_inf"].double()
        d_samples = nearest_distance(out["p_inf"] * UNIT, b["gt"] * UNIT)
        d_gt_union = nearest_distance(b["gt"], torch.cat([b["obs"], out["p_inf"]], 1)) * UNIT
        d_gt_inf = nearest_distance(b["gt"], out["p_inf"]) * UNIT
        for j in range(len(b["index"])):
            s = int(b["index"][j])
            mid = str(data["model_id"][s])
            T = recover_pose(mid, data["complete_points"][s], sample_seed(int(data["seed"][s]), int(data["slot"][s])))
            world = p_inf[j].cpu().numpy() * UNIT + b["center"][j].cpu().numpy()
            d = point_mesh_distance(world, mid, T)
            hidden = b["hidden"][j].cpu().numpy()
            cd = 0.5 * (float(d_gt_union[j].mean()) + float(d_samples[j].mean()))
            hid = float(d_gt_inf[j][b["hidden"][j]].mean()) if hidden.any() else float("nan")
            per_sample.append(dict(cd=cd, hidden=hid, d_mean=float(d.mean()), occlusion_base=float(data["occlusion"][s, 0])))
            cols["d"].append(d)
            cols["sigma"].append(out["sigma"][j].double().cpu().numpy() * UNIT)
            cols["scene"].append(np.full(len(d), int(data["seed"][s])))
    d, sig, scene = (np.concatenate(cols[k]) for k in ("d", "sigma", "scene"))
    cal = scene_split(scene, seed=0)
    rep = dict(samples=n, points=int(len(d)),
               completion=dict(exact_error_mean_mm=1e3 * float(d.mean()), exact_error_median_mm=1e3 * float(np.median(d)),
                               chamfer_l1_mm=1e3 * float(np.mean([r["cd"] for r in per_sample])),
                               hidden_region_error_mm=1e3 * float(np.nanmean([r["hidden"] for r in per_sample])),
                               frac_within_5mm=float((d <= 0.005).mean())),
               uncertainty=dict(spearman=float(spearman(sig, d)), ause=float(sparsification(d, sig)["ause"]), families={}))
    const = np.full_like(d, d[cal].mean())
    for fam in lk.FAMILIES:
        e = {}
        for name, s_ in (("learned", sig), ("constant", const)):
            prm = lk.fit(fam, d[cal], s_[cal])
            e[name] = dict(nll=lk.nll(prm, d[~cal], s_[~cal]), calibration_error=lk.calibration_error(prm, d[~cal], s_[~cal]))
        rep["uncertainty"]["families"][fam] = e
    best = min(lk.FAMILIES, key=lambda f: lk.nll(lk.fit(f, d[cal], sig[cal]), d[cal], sig[cal]))
    rep["uncertainty"]["chosen_family"] = best
    model.train()
    return rep


def main():
    a = parse_args()
    if os.path.exists(a.out_dir) and os.listdir(a.out_dir):
        raise FileExistsError(f"{a.out_dir} is not empty")
    os.makedirs(a.out_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda"
    t0 = time.time()
    train = prepare(load_split(os.path.join(a.data_root, "train")), a.cameras, a.common_cameras, a.min_common_points)
    val = prepare(load_split(os.path.join(a.data_root, "val")), a.cameras, a.common_cameras, a.min_common_points)
    model = Model(a.model, a.num_inferred, a.features, len(a.cameras)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    ds = CompletionDataset(train, num_obs=a.num_obs, num_gt=a.num_gt, train=True, seed=a.seed)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(a.seed))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    total = a.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i, total) / total)))
    print(f"{a.model} cams={a.cameras} features={a.features}: train {len(ds)} / val {len(val['obs_offsets']) - 1} samples, "
          f"{n_params / 1e6:.2f} M params, load {time.time() - t0:.0f}s", flush=True)
    hist, t1 = [], time.time()
    for ep in range(a.epochs):
        ds.set_epoch(ep)
        losses = []
        for b in loader:
            b = to_dev(b, device)
            out, mem = model(b, train, device)
            if a.model == "pointnet":
                L = completion_losses(b["obs"], b["obs_mask"], out["p_inf"], b["gt"], b["hidden"], out["sigma"],
                                      w_hidden=a.w_hidden, w_nll=a.w_nll)
            else:
                L = fused_completion_losses(out, b["obs"], b["obs_mask"], b["gt"], b["hidden"], memory=mem,
                                            w_hidden=a.w_hidden, w_nll=a.w_nll, w_mv=a.w_mv)
            opt.zero_grad(set_to_none=True)
            L["total"].backward()
            opt.step()
            sched.step()
            losses.append({k: float(v) for k, v in L.items() if torch.is_tensor(v) and v.ndim == 0})
        mean = {k: float(np.mean([x[k] for x in losses])) for k in losses[0]}
        hist.append(dict(epoch=ep, **mean))
        print(f"epoch {ep} " + " ".join(f"{k} {v:.4f}" for k, v in mean.items()) +
              f" ({(time.time() - t1) / (ep + 1):.0f}s/epoch)", flush=True)
    torch.save(dict(model=model.state_dict(), args=vars(a)), os.path.join(a.out_dir, "best.pt"))
    rep = evaluate(model, val, device, a.num_obs, a.max_val_samples)
    report = dict(meta=dict(args=vars(a), smoke=bool(a.smoke), params=n_params, **git_info()),
                  train_samples=len(ds), train_seconds=round(time.time() - t1, 1), history=hist, val=rep)
    with open(os.path.join(a.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    u = rep["uncertainty"]
    g = u["families"]["gamma"]
    print(json.dumps(dict(completion=rep["completion"], spearman=u["spearman"], ause=u["ause"], chosen=u["chosen_family"],
                          gamma_learned=g["learned"], gamma_constant=g["constant"]), indent=1))


if __name__ == "__main__":
    main()
