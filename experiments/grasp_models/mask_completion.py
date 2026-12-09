"""Completion + confidence on target points selected by the learned target mask (no simulator mask), vs the oracle mask.

For held-out layouts (the test split of train.py), on the first frame: the mask head (target_mask.py) predicts the
target in the three static views; its pixels with depth above the table (z > 4 mm) are the target's observed points
(the wrist view contributes none: the head does not see it). The fused completion model then infers the hidden
surface with sigma and calibrated confidence, exactly as with oracle-mask points. Reports per episode: how many
predicted points lie on the true target (simulator ids, evaluation only), the mean confidence, and the distance
between the completions from predicted and from oracle points (median nearest-neighbour, both directions).

    PYTHONPATH=src python experiments/grasp_models/mask_completion.py --episodes 8 [--device cpu]
"""
import argparse
import json

import h5py
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F

from prepare import CAMS, E0, OUT
from target_mask import TargetMask
from train import split
from smolvla3d.perception.geometry import backproject
from smolvla3d.perception.geometry_pipeline import FUSION_CAMERAS, GeometryPipeline, stack_observations, target_observation
from smolvla3d.vla.geometry_smolvla import _camera
from smolvla3d.vla.smolvla_policy import load_agent
from smolvla3d.vla.vision_features import smolvla_patch_features
from smolvla3d.utils.paths import OUTPUTS

RUNS = str(OUTPUTS)
TABLE_Z = 0.004


def predicted_seg(logits, depth, K, E):
    """(3, 32, 32) mask logits of the static views -> (4, H, W) int seg in FUSION_CAMERAS order (1 = target; the
    wrist view is empty) with table pixels removed."""
    prob = torch.sigmoid(F.interpolate(logits[None].float(), size=depth.shape[1:], mode="bilinear",
                                       align_corners=False))[0].numpy()
    seg = np.zeros(depth.shape, np.int16)
    for v, cam in enumerate(FUSION_CAMERAS):
        if cam not in CAMS:
            continue
        mask = prob[CAMS.index(cam)] > 0.5
        pts, pix = backproject(depth[v], np.asarray(K[v], np.float64), np.asarray(E[v], np.float64), mask=mask)
        keep = pix[pts[:, 2] > TABLE_Z]
        seg[v][keep[:, 0], keep[:, 1]] = 1
    return seg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(1)
    rows = json.loads((OUT / "episodes.json").read_text())
    test = split(rows)["test"][: a.episodes]
    ck = torch.load(OUT / "mask_head.pt", weights_only=True)
    head = TargetMask(len(ck["vocab"])).eval()
    head.load_state_dict(ck["model"])
    pipe = GeometryPipeline(f"{RUNS}/trajectory_conf_v1/model/best.pt",
                            f"{RUNS}/trajectory_conf_v1/conf/calibrator_tau5mm.json", arm="e2u").to(a.device).eval()
    policy = load_agent(str(E0), device=a.device).policy
    out = []
    for i in test:
        r = rows[i]
        with h5py.File(r["file"], "r") as f:
            g = f[r["episode"]]
            depth = np.stack([g[f"obs/{c}/depth"][0] for c in FUSION_CAMERAS])
            seg = np.stack([g[f"obs/{c}/segmentation"][0] for c in FUSION_CAMERAS])
            KE = [_camera(g, c, 0) for c in FUSION_CAMERAS]
            rgb = torch.stack([torch.from_numpy(g[f"obs/{c}/rgb"][0]).permute(2, 0, 1) for c in FUSION_CAMERAS])
            target_id = int(g.attrs["target_seg_id"])
        K, E = np.stack([k for k, _ in KE]).astype(np.float32), np.stack([e for _, e in KE]).astype(np.float32)
        feats = torch.from_numpy(np.load(OUT / f"features_{r['seed']}.npy"))[None]
        with torch.no_grad():
            logits = head(feats, torch.tensor([ck["vocab"].index(r["task"])]))[0]
            pred = predicted_seg(logits, depth, K, E)
            rgb = rgb[None].float().div(255).to(a.device)
            vit = smolvla_patch_features(policy, rgb)
            res = {}
            for name, s, tid in (("predicted", pred, 1), ("oracle", seg, target_id)):
                obs = target_observation(depth, s, K, E, tid, num_obs=pipe.num_obs, rng=np.random.default_rng(0))
                if not obs["valid"]:
                    res[name] = None
                    continue
                c = pipe.perceive(rgb, torch.from_numpy(depth.astype(np.float32) / 1000)[None].to(a.device),
                                  torch.from_numpy(K)[None].to(a.device), torch.from_numpy(E)[None].to(a.device), vit,
                                  stack_observations([obs], a.device))
                res[name] = dict(n=int(obs["n_points"]), inf=c["inf_world"][0].cpu().numpy(),
                                 conf=c["confidence"][0].cpu().numpy())
        on_target = int(((pred == 1) & (seg == target_id)).sum()) / max(1, int((pred == 1).sum()))
        row = dict(episode=r["episode"], task=r["task"], predicted_pixels=int((pred == 1).sum()),
                   predicted_on_target=round(on_target, 3))
        if res["predicted"] and res["oracle"]:
            a_, b_ = res["predicted"]["inf"], res["oracle"]["inf"]
            row.update(n_pred=res["predicted"]["n"], n_oracle=res["oracle"]["n"],
                       conf_pred=round(float(res["predicted"]["conf"].mean()), 3),
                       conf_oracle=round(float(res["oracle"]["conf"].mean()), 3),
                       completion_gap_mm=round(1000 * float(np.median(np.r_[cKDTree(b_).query(a_)[0],
                                                                             cKDTree(a_).query(b_)[0]])), 1))
        out.append(row)
        print(json.dumps(row), flush=True)
    (OUT / "mask_completion.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
