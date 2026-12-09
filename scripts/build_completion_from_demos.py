"""Build a completion / uncertainty split from demo frames across whole episodes (`smolvla3d` env).

Completion v1 holds only t = 0 scenes (objects resting, robot away). The policy also sees the target while the gripper
approaches, closes on and lifts it; there the v1 model's error grows from ~1 mm to ~27 mm and its confidence is
overconfident. This split samples `--frames-per-episode` steps per demo, one
uniformly inside each equal segment of the episode (so approach, grasp and lift are all covered), with the episode's
target as the object, in the same on-disk format as completion v1 (completion.data; four cameras, per-camera voxel
thinning, scene RGB for the fusion). Ground truth comes from the recorded per-step object poses. Pixel occlusion
fields (amodal re-render) are not computed here and are stored as NaN.

    PYTHONPATH=src python scripts/build_completion_from_demos.py --demos <shards...> --out-dir <dir>/train
"""

import argparse
import json
import subprocess
import time

import gymnasium as gym
import h5py
import numpy as np

import smolvla3d.envs.ouapick  # noqa: F401  (registers envs)
from smolvla3d.completion.data import CompletionWriter
from smolvla3d.envs.amodal import segmentation_ids
from smolvla3d.perception.completion_data import build_completion_sample
from smolvla3d.perception.geometry_pipeline import FUSION_CAMERAS
from smolvla3d.utils.run_info import add_smoke_flag, apply_smoke


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--demos", nargs="+", required=True)
    p.add_argument("--frames-per-episode", type=int, default=4)
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--num-complete", type=int, default=8192)
    p.add_argument("--voxel", type=float, default=0.003)
    p.add_argument("--min-obs-points", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    add_smoke_flag(p)
    a = p.parse_args()
    a.smoke_overrides = apply_smoke(a, max_episodes=3)
    return a


def robot_and_support_ids() -> dict:
    """Robot-link and table / ground segmentation ids. They are built before the objects, so they are the same for
    every K (checked on K = 5 and K = 12)."""
    out = []
    for K in (5, 12):
        env = gym.make("OUAPickClutter-v0", obs_mode="rgb+depth+segmentation", control_mode="pd_ee_delta_pose",
                       num_objects=K)
        env.reset(seed=0)
        ids = segmentation_ids(env.unwrapped)
        out.append(dict(robot=ids["robot"], support=ids["support"]))
        env.close()
    if out[0] != out[1]:
        raise RuntimeError(f"robot / support segmentation ids differ between K=5 and K=12: {out}")
    return out[0]


def frame_episode(g, t: int) -> dict:
    """The demo episode reduced to step t (demo_io layout, length-1 arrays)."""
    ep = {"obs": {}, "camera": {}}
    for c in FUSION_CAMERAS:
        ep["obs"][c] = {k: g[f"obs/{c}/{k}"][t][None] for k in ("rgb", "depth", "segmentation")}
        cam = {}
        for k in ("intrinsic_cv", "extrinsic_cv"):
            v = g[f"camera/{c}/{k}"]
            cam[k] = (v[t] if v.ndim == 3 else v[()])[None]
        ep["camera"][c] = cam
    ep["privileged"] = {"object_poses": g["privileged/object_poses"][t][None]}
    ep["attrs"] = {k: (g.attrs[k].item() if hasattr(g.attrs[k], "item") else g.attrs[k])
                   for k in ("seed", "target_idx", "target_seg_id", "target_model_id", "instruction")}
    return ep


def main():
    a = parse_args()
    base_ids = robot_and_support_ids()
    writer, skipped, n_eps, t0 = CompletionWriter(), 0, 0, time.time()
    rng = np.random.default_rng(a.seed)
    for path in a.demos:
        with h5py.File(path, "r") as f:
            for name in sorted(k for k in f if k.startswith("ep_")):
                if a.max_episodes is not None and n_eps >= a.max_episodes:
                    break
                g = f[name]
                n_eps += 1
                T = len(g["actions"])  # observations 0..T
                edges = np.linspace(0, T + 1, a.frames_per_episode + 1)
                steps = sorted({int(rng.integers(int(lo), max(int(lo) + 1, int(hi)))) for lo, hi in zip(edges[:-1], edges[1:])})
                ids = dict(base_ids, objects=json.loads(g.attrs["scene_seg_ids"]))
                seed, slot = int(g.attrs["seed"]), int(g.attrs["target_idx"])
                grasping = g["info/is_grasping_target"][()]
                for t in steps:
                    ep = frame_episode(g, t)
                    sample = build_completion_sample(ep, 0, ids, cameras=FUSION_CAMERAS, num_complete=a.num_complete,
                                                     voxel=a.voxel, seed=seed * 16 + slot, per_camera_voxel=True)
                    if len(sample["p_obs"]) < a.min_obs_points:
                        skipped += 1
                        continue
                    sample["meta"]["t"] = t
                    scene = writer.add_scene(seed, np.stack([ep["obs"][c]["depth"][0] for c in FUSION_CAMERAS]),
                                             np.stack([ep["camera"][c]["intrinsic_cv"][0] for c in FUSION_CAMERAS]),
                                             np.stack([ep["camera"][c]["extrinsic_cv"][0] for c in FUSION_CAMERAS]),
                                             rgb=np.stack([ep["obs"][c]["rgb"][0] for c in FUSION_CAMERAS]))
                    nan = [float("nan")] * len(FUSION_CAMERAS)
                    writer.add_sample(sample, scene, nan, [-1] * len(FUSION_CAMERAS), [-1] * len(FUSION_CAMERAS))
                    writer.samples[-1]["grasped"] = bool(grasping[t - 1]) if t > 0 else False
                if n_eps % 100 == 0:
                    print(f"{n_eps} episodes, {len(writer.samples)} samples, {skipped} skipped, {time.time() - t0:.0f}s",
                          flush=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    grasped = int(sum(s.pop("grasped") for s in writer.samples))
    path = writer.save(a.out_dir, dict(
        source="demo frames: one step per equal segment of each episode, episode target only", demos=a.demos,
        frames_per_episode=a.frames_per_episode, episodes=n_eps, cameras=list(FUSION_CAMERAS),
        num_complete=a.num_complete, voxel=a.voxel, per_camera_voxel=True, min_obs_points=a.min_obs_points,
        skipped_frames=skipped, grasped_samples=grasped, seed=a.seed, robot_ids=base_ids["robot"],
        support_ids=base_ids["support"], git_commit=commit, smoke=bool(a.smoke)))
    print(json.dumps(dict(path=path, samples=len(writer.samples), grasped_samples=grasped, episodes=n_eps,
                          skipped=skipped, seconds=round(time.time() - t0)), indent=2))


if __name__ == "__main__":
    main()
