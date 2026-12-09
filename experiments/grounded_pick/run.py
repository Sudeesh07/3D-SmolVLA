"""Instruction-grounded, completion-based picker with a scripted controller (built; not part of the reported results), and its comparison arms.

Perception runs once, on the first observation; the pose controller then executes the chosen grasp.

  1. ground    SmolVLA's frozen SigLIP features of the three static cameras + the instruction -> the RGB-D grasp
               heatmap head -> grasp point and yaw, refined on measured depth (experiments/grasp_models LiveGrasp)
  2. segment   per-camera instance masks (the simulator's, standing in for a class-agnostic segmenter): the object
               whose observed points lie nearest the grounded point is the target. Which object the instruction means
               is decided by step 1 only (arm confident_oracle uses the true target instead, to separate the two)
  3. complete  the target's observed depth points from all four cameras -> FusedCompletionNet (multi-view fusion on the
               same SigLIP features) -> inferred surface points with sigma -> isotonic confidence c = P(error <= tau)
  4. grasp     top-down parallel-jaw grasps (experts/topdown_grasp.py, the expert's own planner) on the target's points,
               every other object's observed points as obstacles
  5. execute   the scripted pose controller (ScriptedPicker.set_grasp): pre-grasp, descend, close, lift, hold

Arms (same scenes, same controller):
  expert            the privileged expert (ground-truth meshes): ceiling
  waypoint          step 1's grounded pose executed directly (the live measured-depth picker, live_demo.py)
  observed          steps 1-5, grasp planned on the observed target points only
  completed         ... on observed + all inferred points
  confident         ... on observed + inferred points with confidence >= --min-confidence
  confident_oracle  confident with the true target segment (no grounding error)
If no grasp is feasible on the chosen points, the grounded pose is executed instead (counted as fallback).
Each row records whether the right object was chosen and the grasp's distance to the expert's planned grasp
(evaluation only). Resumable: seeds already in <out>/<arm>.jsonl are skipped.

    PYTHONPATH=src python experiments/grounded_pick/run.py --arms expert waypoint observed confident \
        --seed-start 500 --episodes 100 --out $SMOLVLA3D_ROOT/outputs/grounded_pick/dev
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "grasp_models"))
from live_demo import LiveGrasp  # noqa: E402

from smolvla3d.eval.layouts import EnvPool, cell_for_seed, load_cells  # noqa: E402
from smolvla3d.eval.rollout import run_episode, summarize  # noqa: E402
from smolvla3d.experts.scripted_picker import ScriptedPicker  # noqa: E402
from smolvla3d.experts.topdown_grasp import GraspCandidate, sample_topdown_grasps  # noqa: E402
from smolvla3d.perception.geometry import backproject, voxel_downsample  # noqa: E402
from smolvla3d.perception.geometry_pipeline import (FUSION_CAMERAS, GeometryPipeline, stack_observations,  # noqa: E402
                                                target_observation)
from smolvla3d.vla.vision_features import smolvla_patch_features  # noqa: E402
from smolvla3d.utils.paths import OUTPUTS  # noqa: E402

ARMS = ("expert", "waypoint", "observed", "completed", "confident", "confident_oracle")
RUNS = str(OUTPUTS)


def object_points(depth, seg, K, E, ids, voxel=0.003):
    """{instance id: (N, 3) world points of that instance from every view, thinned on a 3 mm voxel grid}."""
    out = {}
    for i in ids:
        p = np.concatenate([backproject(depth[v], np.asarray(K[v], np.float64), np.asarray(E[v], np.float64),
                                        mask=seg[v] == i)[0] for v in range(len(depth))])
        out[i] = p[voxel_downsample(p, voxel)] if len(p) else p
    return out


def yaw_error_deg(closing_a, closing_b):
    a, b = (math.atan2(c[1], c[0]) for c in (closing_a, closing_b))
    return math.degrees(abs((a - b + math.pi / 2) % math.pi - math.pi / 2))


class GroundedPicker:
    def __init__(self, arm, grounding: LiveGrasp, pipeline: GeometryPipeline | None, min_confidence: float):
        self.arm, self.name = arm, f"grounded_pick_{arm}"
        self.grounding, self.pipeline, self.min_confidence = grounding, pipeline, min_confidence

    def reset(self, env, seed):
        u = env.unwrapped
        self.instruction = u.instructions[0]
        self.object_ids = [int(s.per_scene_id[0]) for s in u.obj_slots]
        self.true_target = int(u.target_segmentation_ids()[0])
        self.reference = ScriptedPicker(env, seed=seed).plan()  # the expert's grasp: evaluation only, never acted on
        self.controller = ScriptedPicker(env, seed=seed)
        self.rng = np.random.default_rng([seed, 7])
        self.info = None
        if self.arm == "expert":
            self.info = dict(fallback=self.controller.plan() is None)

    def act(self, obs):
        if self.info is None:
            self.info = self.plan(obs)
        if self.arm == "expert" and self.info["fallback"]:  # no feasible grasp: hold still with the gripper open
            return np.array([0, 0, 0, 0, 0, 0, 1], np.float32)
        return self.controller.act()

    @torch.no_grad()
    def complete(self, obs, depth, K, E, target_obs):
        dev = "cuda"
        rgb = torch.stack([torch.from_numpy(np.ascontiguousarray(obs["sensor_data"][c]["rgb"])).permute(2, 0, 1)
                           for c in FUSION_CAMERAS])[None].float().div(255).to(dev)
        vit = smolvla_patch_features(self.grounding.policy, rgb) if self.pipeline.uses_vit else None
        out = self.pipeline.perceive(rgb, torch.from_numpy(depth.astype(np.float32) / 1000.0)[None].to(dev),
                                     torch.from_numpy(K)[None].to(dev), torch.from_numpy(E)[None].to(dev), vit,
                                     stack_observations([target_obs], dev))
        return out["inf_world"][0].cpu().numpy(), out["confidence"][0].cpu().numpy(), out["sigma_m"][0].cpu().numpy()

    def plan(self, obs) -> dict:
        sd, sp = obs["sensor_data"], obs["sensor_param"]
        xyz, yaw = self.grounding.predict(obs, self.instruction)
        xyz = np.asarray(xyz, np.float64)
        grounded = GraspCandidate(xyz, np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([0.0, 0.0, -1.0]), 0., 0.)
        info = dict(grounded_xyz=xyz.tolist(), grounded_yaw=float(yaw))
        grasp, candidates = grounded, []
        if self.arm != "waypoint":
            depth = np.stack([sd[c]["depth"][..., 0] for c in FUSION_CAMERAS])
            seg = np.stack([sd[c]["segmentation"][..., 0] for c in FUSION_CAMERAS])
            K = np.stack([sp[c]["intrinsic_cv"] for c in FUSION_CAMERAS]).astype(np.float32)
            E = np.stack([sp[c]["extrinsic_cv"] for c in FUSION_CAMERAS]).astype(np.float32)
            points = object_points(depth, seg, K, E, self.object_ids)
            dist = {i: float(np.linalg.norm(p[:, :2] - xyz[:2], axis=1).min()) if len(p) else math.inf
                    for i, p in points.items()}
            target = self.true_target if self.arm == "confident_oracle" else min(dist, key=dist.get)
            target_pts = points[target]
            info.update(correct_object=target == self.true_target, grounded_to_object_mm=1000 * dist[target],
                        n_observed=int(len(target_pts)))
            if self.arm != "observed":
                target_obs = target_observation(depth, seg, K, E, target, num_obs=self.pipeline.num_obs, rng=self.rng)
                if target_obs["valid"]:
                    inferred, conf, sigma = self.complete(obs, depth, K, E, target_obs)
                    keep = conf >= self.min_confidence if self.arm.startswith("confident") else np.ones(len(conf), bool)
                    target_pts = np.vstack([target_pts, inferred[keep]])
                    info.update(mean_confidence=float(conf.mean()), median_sigma_mm=float(1000 * np.median(sigma)),
                                inferred_kept=int(keep.sum()), inferred_total=int(len(keep)))
            others = [p for i, p in points.items() if i != target and len(p)]
            obstacles = np.vstack(others) if others else np.zeros((0, 3))
            candidates = sample_topdown_grasps(target_pts, obstacles) if len(target_pts) else []
            if candidates:
                grasp = candidates[0]
        info.update(n_candidates=len(candidates), fallback=self.arm != "waypoint" and not candidates)
        grasp = self.controller.set_grasp(grasp)
        info.update(grasp_xyz=grasp.tcp_position.tolist(), grasp_closing=grasp.closing.tolist())
        if self.reference is not None:
            ref = self.reference
            info.update(grasp_xy_error_mm=float(1000 * np.linalg.norm(grasp.tcp_position[:2] - ref.tcp_position[:2])),
                        grasp_z_error_mm=float(1000 * (grasp.tcp_position[2] - ref.tcp_position[2])),
                        grasp_yaw_error_deg=yaw_error_deg(grasp.closing, ref.closing))
        return info


def summary_of(rows):
    placed = [r for r in rows if not r.get("layout_failed")]
    out = dict(overall=summarize(placed), layout_failed=len(rows) - len(placed))
    plans = [r["plan"] for r in placed]
    for key in ("correct_object", "fallback"):
        vals = [p[key] for p in plans if key in p]
        if vals:
            out[f"{key}_rate"] = float(np.mean(vals))
    for key in ("grasp_xy_error_mm", "grasp_z_error_mm", "grasp_yaw_error_deg", "mean_confidence", "n_observed",
                "inferred_kept"):
        vals = [p[key] for p in plans if key in p]
        if vals:
            out[f"median_{key}"] = float(np.median(vals))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--seed-start", type=int, default=500)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--layout-config", default="configs/demos/mixed_v1.yaml")
    p.add_argument("--completion-ckpt", default=f"{RUNS}/trajectory_conf_v1/model/best.pt")
    p.add_argument("--calibrator", default=f"{RUNS}/trajectory_conf_v1/conf/calibrator_tau5mm.json")
    p.add_argument("--min-confidence", type=float, default=0.5)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    grounding = LiveGrasp("cuda")
    pipeline = None
    if any(arm in ("completed", "confident", "confident_oracle") for arm in a.arms):
        pipeline = GeometryPipeline(a.completion_ckpt, a.calibrator, arm="e2u").to("cuda").eval()
    cells = load_cells(a.layout_config)
    pool = EnvPool("OUAPickClutter-v0", obs_mode="rgb+depth+segmentation", control_mode="pd_ee_delta_pose")
    summaries = {}
    for arm in a.arms:
        policy = GroundedPicker(arm, grounding, pipeline, a.min_confidence)
        path = a.out / f"{arm}.jsonl"
        done = {json.loads(l)["seed"] for l in path.read_text().splitlines()} if path.exists() else set()
        with path.open("a") as f:
            for seed in range(a.seed_start, a.seed_start + a.episodes):
                if seed in done:
                    continue
                cell, kwargs = cell_for_seed(seed, cells)
                env = pool.get(kwargs)
                try:
                    env.reset(seed=seed)
                except RuntimeError as e:  # K = 12 does not always fit: counted, as in scripts/eval_policy.py
                    if not str(e).startswith("could not place"):
                        raise
                    row = dict(seed=seed, cell=cell, layout_failed=True, error=str(e)[:200])
                else:
                    row = run_episode(env, policy, seed)
                    row.update(cell=cell, plan=policy.info)
                print(json.dumps(row), file=f, flush=True)
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        summaries[arm] = summary_of(rows)
        o = summaries[arm]["overall"]
        print(f"{arm}: n={o['episodes']} success {o['success']['rate']:.3f} {o['success']['wilson95']} clean "
              f"{o['clean_success']['rate']:.3f}  " + json.dumps({k: round(v, 3) for k, v in summaries[arm].items()
                                                                  if isinstance(v, float)}), flush=True)
    pool.close()
    (a.out / "summary.json").write_text(json.dumps(dict(args={k: str(v) for k, v in vars(a).items()}, arms=summaries),
                                                   indent=2))


if __name__ == "__main__":
    main()
