"""Per-control-step latency of the 3D perception pathway: none / selective / full completion.

Modes (all start from the current RGB-D + segmentation frame of both cameras; the target
mask is the oracle segmentation, i.e. object selection is not timed):
  none          back-project + fuse + voxelise the target's observed points (E1 input)
  target        none + completion of the target only (selective completion; B = 1)
  target_gated  none + occlusion gate (sensor-only occluding-contour ratio, base camera);
                completion only when the gate fires
  full          observed points of every scene object + batched completion of all of them
  target_mc     target + MC-dropout (K passes), only for checkpoints trained with dropout

Timing: smolvla3d.eval.latency.measure_latency (CUDA events, warm-up, N timed calls; host-side
numpy work inside a call is included). Calls cycle over the pre-rendered frames of
`--num-scenes` dev seeds, so gated timings mix gate-on and gate-off frames in the
proportion the gate fires on those scenes (reported).

Outputs (refuses to overwrite): <out-dir>/latency.json and latency.parquet.

Example (smolvla3d env, A6000/A40/A100 node):
  PYTHONPATH=src python scripts/benchmark_perception_latency.py \
      --checkpoint $SMOLVLA3D_ROOT/outputs/completion/smoke_v0/best.pt \
      --out-dir $SMOLVLA3D_ROOT/outputs/latency/perception_v0
"""

import argparse
import itertools
import json
import os
import platform

import gymnasium as gym
import numpy as np
import torch

import smolvla3d.envs.ouapick  # noqa: F401  (registers envs)
from smolvla3d.completion.data import make_input
from smolvla3d.data.demo_io import CAMERAS
from smolvla3d.eval.latency import measure_latency
from smolvla3d.eval.results import write_table
from smolvla3d.perception.geometry import backproject, voxel_downsample
from smolvla3d.perception.occlusion import occlusion_boundary_ratio, occlusion_gate
from smolvla3d.utils.run_info import add_smoke_flag, apply_smoke, git_info


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", default=None, help="completion checkpoint; omitted = random weights (timing only)")
    p.add_argument("--env-id", default="OUAPickClutter-v0")
    p.add_argument("--seed-start", type=int, default=0, help="dev seeds (0-999)")
    p.add_argument("--num-scenes", type=int, default=20)
    p.add_argument("--num-obs", type=int, default=1024)
    p.add_argument("--voxel", type=float, default=0.003)
    p.add_argument("--gate-threshold", type=float, default=0.15)
    p.add_argument("--mc-samples", type=int, default=8)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--out-dir", required=True)
    add_smoke_flag(p)
    args = p.parse_args()
    args.smoke_overrides = apply_smoke(args, num_scenes=3, warmup=3, iters=20)
    return args


def render_frames(env_id: str, seeds) -> list[dict]:
    env = gym.make(env_id, obs_mode="rgb+depth+segmentation", control_mode="pd_ee_delta_pose")
    frames = []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            u = env.unwrapped
            f = dict(seed=seed, target_id=int(u.target_segmentation_ids()[0]),
                     object_ids=[int(s.per_scene_id[0]) for s in u.obj_slots], cams={})
            for c in CAMERAS:
                d, prm = obs["sensor_data"][c], obs["sensor_param"][c]
                E = prm["extrinsic_cv"][0].cpu().numpy().astype(np.float64)
                f["cams"][c] = dict(depth=d["depth"][0, ..., 0].cpu().numpy().copy(),
                                    seg=d["segmentation"][0, ..., 0].cpu().numpy().copy(),
                                    K=prm["intrinsic_cv"][0].cpu().numpy().astype(np.float64), E=E,
                                    center=-E[:, :3].T @ E[:, 3])
            frames.append(f)
    finally:
        env.close()
    return frames


def observed_input(frame: dict, seg_id: int, num_obs: int, voxel: float, rng):
    pts, cams = [], []
    for k, c in enumerate(CAMERAS):
        cam = frame["cams"][c]
        p, _ = backproject(cam["depth"], cam["K"], cam["E"], mask=cam["seg"] == seg_id)
        pts.append(p)
        cams.append(np.full(len(p), k, dtype=np.int64))
    p, cam_idx = np.vstack(pts), np.concatenate(cams)
    if len(p) == 0:
        return None
    keep = voxel_downsample(p, voxel)
    p, cam_idx = p[keep], cam_idx[keep]
    idx = rng.choice(len(p), num_obs, replace=len(p) < num_obs)
    centers = np.stack([frame["cams"][c]["center"] for c in CAMERAS])
    feats, _ = make_input(p[idx], cam_idx[idx], centers)
    return feats


def main():
    args = parse_args()
    out_json = os.path.join(args.out_dir, "latency.json")
    if os.path.exists(out_json):
        raise FileExistsError(f"{out_json} exists; refusing to overwrite")
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda"
    torch.manual_seed(0)
    from smolvla3d.completion.model import CompletionNet, mc_dropout_predict

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        cfg = ckpt["config"]
        model = CompletionNet(num_inferred=cfg["num_inferred"], predict_sigma=not cfg.get("no_sigma", False),
                              dropout=cfg.get("dropout", 0.0))
        model.load_state_dict(ckpt["model"])
    else:
        model = CompletionNet()
    model = model.to(device).eval()

    frames = render_frames(args.env_id, range(args.seed_start, args.seed_start + args.num_scenes))
    rng = np.random.default_rng(0)
    gate_ratio = []
    for f in frames:
        base = f["cams"]["base_camera"]
        gate_ratio.append(occlusion_boundary_ratio(base["depth"], base["seg"] == f["target_id"]))
    gate_fires = [occlusion_gate(r, args.gate_threshold) for r in gate_ratio]

    def complete(feats_list):
        x = torch.from_numpy(np.stack(feats_list)).to(device)
        with torch.no_grad():
            out = model(x, x[..., :3])
        return out["p_inf"]

    cyc = itertools.cycle(range(len(frames)))

    def step_none():
        f = frames[next(cyc)]
        return observed_input(f, f["target_id"], args.num_obs, args.voxel, rng)

    def step_target():
        feats = step_none()
        return complete([feats]) if feats is not None else None

    def step_gated():
        i = next(cyc)
        f = frames[i]
        base = f["cams"]["base_camera"]
        feats = observed_input(f, f["target_id"], args.num_obs, args.voxel, rng)
        if occlusion_gate(occlusion_boundary_ratio(base["depth"], base["seg"] == f["target_id"]), args.gate_threshold):
            return complete([feats]) if feats is not None else None
        return feats

    def step_full():
        f = frames[next(cyc)]
        feats = [observed_input(f, sid, args.num_obs, args.voxel, rng) for sid in f["object_ids"]]
        feats = [x for x in feats if x is not None]
        return complete(feats) if feats else None

    def step_mc():
        feats = step_none()
        if feats is None:
            return None
        x = torch.from_numpy(feats[None]).to(device)
        return mc_dropout_predict(model, x, x[..., :3], num_samples=args.mc_samples)

    modes = dict(none=step_none, target=step_target, target_gated=step_gated, full=step_full)
    if model.dropout > 0:
        modes[f"target_mc{args.mc_samples}"] = step_mc
    results = {}
    for name, fn in modes.items():
        cyc = itertools.cycle(range(len(frames)))  # every mode sees the same frame sequence
        results[name] = measure_latency(fn, args.warmup, args.iters, device)
        print(f"{name:14s} median {results[name]['median_ms']:.2f} ms  p90 {results[name]['p90_ms']:.2f} ms", flush=True)

    meta = dict(script="benchmark_perception_latency", args=vars(args), smoke=bool(args.smoke), **git_info(),
                gpu=torch.cuda.get_device_name(), host=platform.node(), torch=torch.__version__,
                checkpoint=args.checkpoint, random_weights=args.checkpoint is None,
                model_params=sum(p.numel() for p in model.parameters()), model_dropout=model.dropout,
                seeds=[args.seed_start, args.seed_start + args.num_scenes - 1],
                objects_per_scene=float(np.mean([len(f["object_ids"]) for f in frames])),
                gate=dict(threshold=args.gate_threshold, fire_rate=float(np.mean(gate_fires)),
                          ratios=[None if not np.isfinite(r) else float(r) for r in gate_ratio]))
    report = dict(meta, results=results)
    with open(out_json, "w") as fo:
        json.dump(report, fo, indent=2)
    write_table([dict(mode=k, **v) for k, v in results.items()], os.path.join(args.out_dir, "latency.parquet"), meta)
    print(json.dumps(dict(gate=meta["gate"], smoke=meta["smoke"]), indent=2))


if __name__ == "__main__":
    main()
