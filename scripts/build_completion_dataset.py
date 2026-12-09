"""Build a completion / uncertainty dataset split from OUAPick scenes (ManiSkill data).

Each env seed gives one scene state (t = 0 after reset). Every object whose observed
point count passes --min-obs-points becomes one sample (generic completion is
instruction-free, so non-target objects are valid supervision). Per sample we store the
observed target points (sensor data), the true surface samples and their visibility
labels (privileged), and the pixel occlusion per camera from an amodal re-render.

Seed ranges (perception data; disjoint from demos 20000+/30000+ and policy eval 50000+):
  train 100000-139999   val 140000-144999   test 145000-149999

Example (smolvla3d env, A6000/A40/A100 node):
  PYTHONPATH=src python scripts/build_completion_dataset.py --split train --seed-start 100000 --num 600 \
      --out-dir $SMOLVLA3D_ROOT/data/completion/v0/train
"""

import argparse
import json
import subprocess
import time

import gymnasium as gym
import numpy as np

import smolvla3d.envs.ouapick  # noqa: F401  (registers envs)
from smolvla3d.completion.data import CompletionWriter
from smolvla3d.envs.amodal import render_views, segmentation_ids
from smolvla3d.perception.completion_data import build_completion_sample
from smolvla3d.perception.occlusion import occlusion_fraction
from smolvla3d.utils.run_info import add_smoke_flag, apply_smoke

SPLIT_SEEDS = dict(train=(100000, 139999), val=(140000, 144999), test=(145000, 149999))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", choices=list(SPLIT_SEEDS), required=True)
    p.add_argument("--seed-start", type=int, default=None, help="required unless --scenes")
    p.add_argument("--num", type=int, default=None, help="number of scene seeds (required unless --smoke)")
    p.add_argument("--env-id", default="OUAPickClutter-v0")
    p.add_argument("--env-kwargs", default="{}", help="JSON dict of extra env kwargs")
    p.add_argument("--num-complete", type=int, default=8192)
    p.add_argument("--voxel", type=float, default=0.003)
    p.add_argument("--min-obs-points", type=int, default=32, help="over all cameras")
    p.add_argument("--scenes", default=None,
                   help="scene list JSON ({'scenes': [{'seed': ..}, ..]}): build from these seeds instead of a seed "
                        "range (evaluation sets; --seed-start / --num are then ignored)")
    p.add_argument("--targets-only", action="store_true", help="keep only each episode's target object")
    p.add_argument("--cameras", nargs="+", default=None,
                   help="default: the env's static cameras + hand_camera (v1: base, left, right, hand)")
    p.add_argument("--out-dir", required=True)
    add_smoke_flag(p)
    args = p.parse_args()
    args.smoke_overrides = apply_smoke(args, num=5)
    if args.scenes is None and (args.num is None or args.seed_start is None):
        p.error("--seed-start and --num are required unless --scenes is given (--smoke sets --num)")
    return args


def episode_from_obs(u, obs, seed: int, cams) -> dict:
    """One-frame episode dict in demo_io layout (copied to numpy immediately)."""
    ep = {"obs": {}, "camera": {}}
    for cam in cams:
        d = obs["sensor_data"][cam]
        ep["obs"][cam] = {
            "rgb": d["rgb"][0].cpu().numpy().copy()[None],
            "depth": d["depth"][0, ..., 0].cpu().numpy().copy()[None],
            "segmentation": d["segmentation"][0, ..., 0].cpu().numpy().copy()[None],
        }
        prm = obs["sensor_param"][cam]
        ep["camera"][cam] = {k: prm[k][0].cpu().numpy().copy()[None] for k in ("intrinsic_cv", "extrinsic_cv")}
    ep["privileged"] = {"object_poses": np.stack([s.pose.raw_pose[0].cpu().numpy() for s in u.obj_slots])[None]}
    ep["attrs"] = dict(seed=seed, target_seg_id=int(u.target_segmentation_ids()[0]), target_idx=int(u.target_idx[0]),
                       target_model_id=u.target_model_ids()[0], instruction=u.instructions[0])
    return ep


def main():
    args = parse_args()
    if args.scenes:
        with open(args.scenes) as fh:
            listed = json.load(fh)["scenes"]
        if args.smoke:
            listed = listed[:5]
        jobs = [(int(sc["seed"]), sc.get("bin")) for sc in listed]
    else:
        lo, hi = SPLIT_SEEDS[args.split]
        if not (lo <= args.seed_start and args.seed_start + args.num - 1 <= hi):
            raise ValueError(f"seeds {args.seed_start}..{args.seed_start + args.num - 1} outside the {args.split} range {lo}..{hi}")
        jobs = [(seed, None) for seed in range(args.seed_start, args.seed_start + args.num)]
    env_kwargs = dict(obs_mode="rgb+depth+segmentation", control_mode="pd_ee_delta_pose", **json.loads(args.env_kwargs))
    env = gym.make(args.env_id, **env_kwargs)
    u = env.unwrapped
    cams = tuple(args.cameras or (list(u.static_cameras) + ["hand_camera"]))
    writer = CompletionWriter()
    skipped, t0 = 0, time.time()
    for i, (seed, scene_bin) in enumerate(jobs):
        obs, _ = env.reset(seed=seed)
        ep = episode_from_obs(u, obs, seed, cams)
        ids = segmentation_ids(u)
        scene = writer.add_scene(seed, np.stack([ep["obs"][c]["depth"][0] for c in cams]),
                                 np.stack([ep["camera"][c]["intrinsic_cv"][0] for c in cams]),
                                 np.stack([ep["camera"][c]["extrinsic_cv"][0] for c in cams]),
                                 rgb=np.stack([ep["obs"][c]["rgb"][0] for c in cams]))
        for slot, obj in enumerate(u.obj_slots):
            if args.targets_only and slot != int(u.target_idx[0]):
                continue
            seg_id = int(obj.per_scene_id[0])
            visible = [int((ep["obs"][c]["segmentation"][0] == seg_id).sum()) for c in cams]
            if sum(visible) == 0:
                skipped += 1
                continue
            sample = build_completion_sample(ep, 0, ids, cameras=cams, num_complete=args.num_complete, voxel=args.voxel,
                                             seed=seed * 16 + slot, target=(slot, seg_id, u.scene_model_ids[0][slot]),
                                             per_camera_voxel=True)
            if len(sample["p_obs"]) < args.min_obs_points:
                skipped += 1
                continue
            amodal = render_views(u, cameras=cams, hide_objects=True, hide_robot=True, keep_slot=slot)
            amodal_px = [int((amodal[c]["segmentation"] == seg_id).sum()) for c in cams]
            writer.add_sample(sample, scene, [occlusion_fraction(v, a) for v, a in zip(visible, amodal_px)],
                              visible, amodal_px)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(jobs)} scenes, {len(writer.samples)} samples, "
                  f"{skipped} skipped, {time.time() - t0:.0f}s", flush=True)
    env.close()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    path = writer.save(args.out_dir, dict(
        split=args.split, seeds=[min(j[0] for j in jobs), max(j[0] for j in jobs)], env_id=args.env_id,
        scenes_file=args.scenes, targets_only=bool(args.targets_only),
        occluded_scenes=int(sum(j[1] is not None for j in jobs)),
        env_kwargs=env_kwargs, cameras=list(cams), num_complete=args.num_complete, voxel=args.voxel, per_camera_voxel=True,
        min_obs_points=args.min_obs_points, skipped_objects=skipped, git_commit=commit, smoke=bool(args.smoke),
        git_dirty=bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()),
        source="env reset, t=0, every object with enough observed points as target"))
    occ = np.array([s["occlusion"][0] for s in writer.samples], dtype=float)
    print(json.dumps(dict(path=path, samples=len(writer.samples), scenes=len(writer.scenes), skipped=skipped,
                          base_occlusion_quantiles={q: float(np.nanquantile(occ, q)) for q in (0.25, 0.5, 0.75, 0.9)},
                          seconds=round(time.time() - t0)), indent=2))


if __name__ == "__main__":
    main()
