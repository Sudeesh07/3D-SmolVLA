"""The grasp-input SmolVLA (scripts/train_smolvla.py --oracle-waypoint) driven by a learned grasp model's prediction.

At the first step the RGB + depth waypoint head (live_demo.LiveGrasp) predicts the grasp position and yaw from the
live cameras and instruction; it replaces the expert's planned grasp as the policy's extra state for the whole
episode. Same dev seeds, layouts and n_action_steps as the oracle run's own evaluation, so the two success rates
differ only in where the waypoint comes from. Each row also records the predicted waypoint's distance to the
expert's planned grasp and, from the simulator's segmentation (measurement only, never given to the policy or the
predictors), which object's observed points lie nearest the predicted grasp. Resumable: seeds already in
<out>/episodes.jsonl are skipped.

    PYTHONPATH=src python experiments/grasp_models/predicted_oracle.py \
        --checkpoint <run>/policy_best_aim --out <run>/eval/predicted_waypoint
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import smolvla3d.envs.ouapick  # noqa: F401  (registers the task)
from live_demo import LiveGrasp
from prepare import CAMS, OUT
from smolvla3d.eval.layouts import EnvPool, cell_for_seed, load_cells
from smolvla3d.eval.rollout import run_episode, summarize
from smolvla3d.vla.smolvla_policy import OracleWaypointAgent, load_agent


class Grasp3D:
    """The 3D grasp path, learned models only: frozen SigLIP features + instruction -> target mask (target_mask.py)
    -> target depth points -> fused completion + calibrated confidence -> PointNet grasp head (grasp_head.py).
    Falls back to the RGB + depth waypoint head when the mask selects no depth points (counted). head: 'regress'
    (GraspHead) or 'vote' (GraspVote: per-point scores, the best point's grasp)."""

    def __init__(self, arm: str, fallback: LiveGrasp, device="cuda", head="regress"):
        from mask_completion import RUNS
        from grasp_head import GraspHead, GraspVote
        from target_mask import TargetMask
        from smolvla3d.perception.geometry_pipeline import GeometryPipeline

        self.fallback, self.device = fallback, device
        ck = torch.load(OUT / "mask_head.pt", weights_only=True, map_location=device)
        self.mask_vocab = ck["vocab"]
        self.mask = TargetMask(len(self.mask_vocab)).to(device).eval()
        self.mask.load_state_dict(ck["model"])
        name, cls = ("grasp_head", GraspHead) if head == "regress" else ("grasp_vote", GraspVote)
        ck = torch.load(OUT / f"{name}_{arm}.pt", weights_only=True, map_location=device)
        self.grasp_vocab = ck["vocab"]
        self.grasp = cls(len(self.grasp_vocab), arm).to(device).eval()
        self.grasp.load_state_dict(ck["model"])
        self.pipe = GeometryPipeline(f"{RUNS}/trajectory_conf_v1/model/best.pt",
                                     f"{RUNS}/trajectory_conf_v1/conf/calibrator_tau5mm.json", arm="e2u").to(device).eval()
        self.info = {}

    @torch.inference_mode()
    def predict(self, obs, instruction):
        from torch.nn import functional as F
        from mask_completion import predicted_seg
        from prepare import CAMS
        from smolvla3d.perception.geometry_pipeline import FUSION_CAMERAS, stack_observations, target_observation
        from smolvla3d.vla.vision_features import smolvla_patch_features

        sd, sp, dev = obs["sensor_data"], obs["sensor_param"], self.device
        policy = self.fallback.policy
        static = torch.as_tensor(np.stack([sd[c]["rgb"] for c in CAMS]), device=dev).permute(0, 3, 1, 2)[None].float() / 255
        feats = smolvla_patch_features(policy, static, pool=1)
        reduced = (F.layer_norm(feats.movedim(2, -1), (768,)) @ self.fallback.projection).movedim(-1, 2)
        logits = self.mask(reduced, torch.tensor([self.mask_vocab.index(instruction)], device=dev))[0].cpu()
        depth = np.stack([sd[c]["depth"][..., 0] for c in FUSION_CAMERAS])
        K = np.stack([sp[c]["intrinsic_cv"] for c in FUSION_CAMERAS]).astype(np.float32)
        E = np.stack([sp[c]["extrinsic_cv"] for c in FUSION_CAMERAS]).astype(np.float32)
        target = target_observation(depth, predicted_seg(logits, depth, K, E), K, E, 1, num_obs=self.pipe.num_obs,
                                    rng=np.random.default_rng(0))
        if not target["valid"]:
            self.info = dict(source="fallback_rgbd")
            return self.fallback.predict(obs, instruction)
        rgb = torch.as_tensor(np.stack([sd[c]["rgb"] for c in FUSION_CAMERAS]), device=dev).permute(0, 3, 1, 2)[None].float() / 255
        c = self.pipe.perceive(rgb, torch.from_numpy(depth.astype(np.float32) / 1000)[None].to(dev),
                               torch.from_numpy(K)[None].to(dev), torch.from_numpy(E)[None].to(dev),
                               smolvla_patch_features(policy, rgb), stack_observations([target], dev))
        pos, yaw_vec = self.grasp(torch.from_numpy(target["obs_world"])[None].to(dev), c["inf_world"].float(),
                                  c["confidence"].float(), torch.tensor([self.grasp_vocab.index(instruction)], device=dev))
        self.info = dict(source="grasp3d", n_observed=int(target["n_points"]),
                         mean_confidence=float(c["confidence"].mean()))
        return pos[0].cpu().numpy(), float(0.5 * torch.atan2(yaw_vec[0, 1], yaw_vec[0, 0]))


def landing(obs, xyz, object_ids, target_id) -> dict:
    """Measurement only: the object whose observed points (static cameras, simulator segmentation) lie nearest the
    predicted grasp in x / y, whether it is the instructed one, and the x / y distance to the instructed one."""
    from smolvla3d.perception.geometry import backproject

    sd, sp = obs["sensor_data"], obs["sensor_param"]
    points, ids = [], []
    for c in CAMS:
        seg = sd[c]["segmentation"][..., 0]
        p, rc = backproject(sd[c]["depth"][..., 0], sp[c]["intrinsic_cv"], sp[c]["extrinsic_cv"],
                            mask=np.isin(seg, object_ids))
        points.append(p)
        ids.append(seg[rc[:, 0], rc[:, 1]])
    p, ids = np.concatenate(points), np.concatenate(ids)
    d = np.linalg.norm(p[:, :2] - np.asarray(xyz)[:2], axis=1)
    on = ids == target_id
    return dict(landed_on_target=bool(ids[d.argmin()] == target_id),
                target_xy_mm=float(1000 * d[on].min()) if on.any() else None)


class PredictedWaypoint:
    name = "e0_oracle_predicted_waypoint"

    def __init__(self, agent: OracleWaypointAgent, predictor):
        self.agent, self.predictor = agent, predictor

    def reset(self, env, seed):
        self.agent.reset(env, seed)  # also plans the expert's grasp, kept as the reference
        self.expert = self.agent.grasp
        u = env.unwrapped
        self.instruction = u.instructions[0]
        self.target_id = int(u.target_segmentation_ids()[0])
        self.object_ids = [int(s.per_scene_id[0]) for s in u.obj_slots]
        self.waypoint = None

    def act(self, obs):
        if self.waypoint is None:
            xyz, yaw = self.predictor.predict(obs, self.instruction)
            xyz = np.asarray(xyz, np.float64)
            self.agent.grasp = (xyz, np.array([math.cos(yaw), math.sin(yaw), 0.0]))
            ex = math.atan2(self.expert[1][1], self.expert[1][0])
            self.waypoint = dict(xyz=xyz.tolist(), yaw=float(yaw), **getattr(self.predictor, "info", {}),
                                 xy_error_mm=float(1000 * np.linalg.norm(xyz[:2] - self.expert[0][:2])),
                                 z_error_mm=float(1000 * (xyz[2] - self.expert[0][2])),
                                 yaw_error_deg=math.degrees(abs((yaw - ex + math.pi / 2) % math.pi - math.pi / 2)),
                                 **landing(obs, xyz, self.object_ids, self.target_id))
        return self.agent.act(obs)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed-start", type=int, default=500)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--n-action-steps", type=int, default=10)
    p.add_argument("--source", default="rgbd", choices=["rgbd"] + [f"{k}_{arm}" for k in ("grasp3d", "grasp3dvote")
                                                                    for arm in ("observed", "completed", "confident")],
                   help="rgbd: the RGB + measured-depth waypoint head; grasp3d_<arm>: mask -> completion -> grasp head "
                        "(grasp3dvote_<arm>: the per-point grasp head)")
    a = p.parse_args()
    agent = load_agent(a.checkpoint, n_action_steps=a.n_action_steps)
    if not isinstance(agent, OracleWaypointAgent):
        raise ValueError(f"{a.checkpoint} is not an oracle-waypoint checkpoint")
    rgbd = LiveGrasp("cuda")
    kind, _, arm = a.source.partition("_")
    policy = PredictedWaypoint(agent, rgbd if a.source == "rgbd" else
                               Grasp3D(arm, rgbd, head="vote" if kind == "grasp3dvote" else "regress"))
    policy.name = f"e0_oracle_{a.source}"
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "episodes.jsonl"
    done = {json.loads(l)["seed"] for l in path.read_text().splitlines()} if path.exists() else set()
    cells = load_cells("configs/demos/mixed_v1.yaml")
    pool = EnvPool("OUAPickClutter-v0", obs_mode="rgb+depth+segmentation", control_mode="pd_ee_delta_pose")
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
                row.update(cell=cell, waypoint=policy.waypoint)
            print(json.dumps(row), file=f, flush=True)
            print(json.dumps(row), flush=True)
    pool.close()
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    placed = [r for r in rows if not r.get("layout_failed")]
    summary = dict(checkpoint=a.checkpoint, n_action_steps=a.n_action_steps, overall=summarize(placed),
                   layout_failed=len(rows) - len(placed),
                   waypoint_median=dict({k: float(np.median([r["waypoint"][k] for r in placed]))
                                         for k in ("xy_error_mm", "z_error_mm", "yaw_error_deg")}),
                   landed_on_target=float(np.mean([r["waypoint"].get("landed_on_target", np.nan) for r in placed])))
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    o = summary["overall"]
    print(f"n={o['episodes']} success {o['success']['rate']:.3f} {o['success']['wilson95']}  "
          f"layout_failed {summary['layout_failed']}  waypoint {summary['waypoint_median']}  "
          f"landed on target {summary['landed_on_target']:.3f}")


if __name__ == "__main__":
    main()
