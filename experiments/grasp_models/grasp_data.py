"""Training data for the 3D grasp head: completion + confidence on learned-mask target points, every demo first frame.

For each episode of episodes.json (first frame): mask head -> target pixels in the static views (table removed,
mask_completion.predicted_seg) -> observed points -> fused completion (inferred points, sigma, calibrated
confidence). The same is stored for the simulator's mask (oracle_*), for comparison only. Labels are the expert's
recorded grasp (training labels). Writes $SMOLVLA3D_ROOT/outputs/grasp_models/grasp_data.npz. GPU: a few minutes; CPU: ~30 s per episode.

    PYTHONPATH=src python experiments/grasp_models/grasp_data.py [--limit N] [--device cuda]
"""
import argparse
import json
import time

import h5py
import numpy as np
import torch

from mask_completion import RUNS, predicted_seg
from prepare import E0, OUT
from target_mask import TargetMask
from smolvla3d.perception.geometry_pipeline import FUSION_CAMERAS, GeometryPipeline, stack_observations, target_observation
from smolvla3d.vla.geometry_smolvla import _camera
from smolvla3d.vla.smolvla_policy import load_agent
from smolvla3d.vla.vision_features import smolvla_patch_features


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(OUT / "grasp_data.npz"))
    a = p.parse_args()
    rows = json.loads((OUT / "episodes.json").read_text())[: a.limit]
    ck = torch.load(OUT / "mask_head.pt", weights_only=True)
    head = TargetMask(len(ck["vocab"])).eval()
    head.load_state_dict(ck["model"])
    pipe = GeometryPipeline(f"{RUNS}/trajectory_conf_v1/model/best.pt",
                            f"{RUNS}/trajectory_conf_v1/conf/calibrator_tau5mm.json", arm="e2u").to(a.device).eval()
    policy = load_agent(str(E0), device=a.device).policy
    N, M = len(rows), pipe.num_obs
    data = {f"{s}{k}": np.zeros(shape, dt) for s in ("", "oracle_")
            for k, shape, dt in (("obs", (N, M, 3), np.float32), ("inf", (N, 1024, 3), np.float32),
                                 ("conf", (N, 1024), np.float32), ("sigma", (N, 1024), np.float32),
                                 ("n_obs", (N,), np.int32), ("valid", (N,), bool))}
    data.update(on_target=np.zeros(N, np.float32), grasp=np.zeros((N, 3), np.float32), closing=np.zeros((N, 3), np.float32))
    t0, handle, path = time.time(), None, None
    for i, r in enumerate(rows):
        if r["file"] != path:
            if handle is not None:
                handle.close()
            handle, path = h5py.File(r["file"], "r"), r["file"]
        g = handle[r["episode"]]
        depth = np.stack([g[f"obs/{c}/depth"][0] for c in FUSION_CAMERAS])
        seg = np.stack([g[f"obs/{c}/segmentation"][0] for c in FUSION_CAMERAS])
        KE = [_camera(g, c, 0) for c in FUSION_CAMERAS]
        K, E = np.stack([k for k, _ in KE]).astype(np.float32), np.stack([e for _, e in KE]).astype(np.float32)
        rgb = torch.stack([torch.from_numpy(g[f"obs/{c}/rgb"][0]).permute(2, 0, 1) for c in FUSION_CAMERAS])
        target_id = int(g.attrs["target_seg_id"])
        data["grasp"][i], data["closing"][i] = r["xyz"], r["closing"]
        with torch.no_grad():
            logits = head(torch.from_numpy(np.load(OUT / f"features_{r['seed']}.npy"))[None],
                          torch.tensor([ck["vocab"].index(r["task"])]))[0]
            pred = predicted_seg(logits, depth, K, E)
            data["on_target"][i] = ((pred == 1) & (seg == target_id)).sum() / max(1, (pred == 1).sum())
            rgb_t = rgb[None].float().div(255).to(a.device)
            vit = smolvla_patch_features(policy, rgb_t)
            for s, sg, tid in (("", pred, 1), ("oracle_", seg, target_id)):
                obs = target_observation(depth, sg, K, E, tid, num_obs=M, rng=np.random.default_rng(i))
                data[f"{s}valid"][i], data[f"{s}n_obs"][i] = obs["valid"], obs["n_points"]
                if not obs["valid"]:
                    continue
                c = pipe.perceive(rgb_t, torch.from_numpy(depth.astype(np.float32) / 1000)[None].to(a.device),
                                  torch.from_numpy(K)[None].to(a.device), torch.from_numpy(E)[None].to(a.device), vit,
                                  stack_observations([obs], a.device))
                data[f"{s}obs"][i] = obs["obs_world"]
                data[f"{s}inf"][i] = c["inf_world"][0].cpu().numpy()
                data[f"{s}conf"][i] = c["confidence"][0].cpu().numpy()
                data[f"{s}sigma"][i] = c["sigma_m"][0].cpu().numpy()
        if i % 100 == 0:
            print(f"{i}/{N} ({time.time() - t0:.0f} s) on-target {data['on_target'][i]:.2f} "
                  f"conf {data['conf'][i].mean():.3f} oracle {data['oracle_conf'][i].mean():.3f}", flush=True)
    handle.close()
    np.savez_compressed(a.out, **data)
    print(f"wrote {a.out}: valid {data['valid'].mean():.3f}, median on-target {np.median(data['on_target']):.3f}, "
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
