"""Rollout videos for the project report: the same dev scenes for every model, four camera views per frame.

Each episode is one MP4: a banner (model, instruction, scene, step, then the outcome) over a 2 x 2 grid of the
front (base), wrist, left and right cameras. For models that are handed a grasp (the grasp-input SmolVLA with the
expert's grasp or with a predicted one) the grasp point and jaw direction are drawn on the three fixed cameras;
nothing is drawn for models that get no grasp. Torch is seeded with the scene seed, so reruns repeat.

    PYTHONPATH=src:experiments/grasp_models python experiments/report/render_videos.py \
        --policy rgbd --seeds 518 529 --out experiments/report/site/videos
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import gymnasium as gym
import imageio_ffmpeg
import numpy as np
import torch

import smolvla3d.envs.ouapick  # noqa: F401  (registers the task)
from smolvla3d.eval.layouts import EnvPool, cell_for_seed, load_cells
from smolvla3d.eval.rollout import ExpertPolicy, run_episode
from smolvla3d.utils.paths import OUTPUTS

RUNS = OUTPUTS / "smolvla"
POLICIES = {  # name: (banner label, layout config, checkpoint or None)
    "expert": ("Scripted expert (privileged; makes the training data)", "mixed_v1", None),
    "e0": ("Plain SmolVLA: cameras + instruction only", "mixed_v1", "e0_c4_mixed_v1_b32_s20k/policy_best"),
    "mask": ("SmolVLA + simulator target mask image (privileged)", "mixed_v1", "e0_c4m_mask_b32_s20k/policy_best_aim"),
    "oracle": ("Grasp-input SmolVLA + expert's grasp (upper bound)", "mixed_v1", "e0_c4_oracle_b32_s20k/policy_best_aim"),
    "rgbd": ("Grasp-input SmolVLA + RGB-D grasp head (no privileged input)", "mixed_v1",
             "e0_c4_oracle_b32_s20k/policy_best_aim"),
    "vote": ("Grasp-input SmolVLA + 3D path: mask, completion, per-point grasp", "mixed_v1",
             "e0_c4_oracle_b32_s20k/policy_best_aim"),
    "single": ("Plain SmolVLA trained on single-object scenes", "single_v1", "e0_c4_single_b32_s20k/policy_best_aim"),
    "e0_single": ("Plain SmolVLA (clutter-trained) on a single object", "single_v1",
                  "e0_c4_mixed_v1_b32_s20k/policy_best"),
}
TILE, BANNER = 256, 64
FPS, HOLD = 20, 30  # frames per second; final frame held 1.5 s with the outcome


def build(name):
    label, layouts, ckpt = POLICIES[name]
    if name == "expert":
        return ExpertPolicy(), label, layouts
    from smolvla3d.vla.smolvla_policy import load_agent

    agent = load_agent(str(RUNS / ckpt), n_action_steps=10)
    if name in ("rgbd", "vote"):
        from live_demo import LiveGrasp
        from predicted_oracle import Grasp3D, PredictedWaypoint

        rgbd = LiveGrasp("cuda")
        return PredictedWaypoint(agent, rgbd if name == "rgbd" else Grasp3D("completed", rgbd, head="vote")), label, layouts
    return agent, label, layouts


def text(img, s, y, color, scale=0.45):
    while scale > 0.3 and cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > img.shape[1] - 16:
        scale -= 0.02
    cv2.putText(img, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def grasp_of(policy):
    """(xyz, closing) the policy is acting on, or None."""
    if hasattr(policy, "agent") and getattr(policy, "waypoint", None) is not None:
        return policy.agent.grasp
    if type(policy).__name__ == "OracleWaypointAgent":
        return policy.grasp
    return None


class Recorder(gym.Wrapper):
    def start(self, policy, label, instruction, seed, cell):
        self.policy, self.label, self.instruction, self.seed, self.cell = policy, label, instruction, seed, cell
        self.frames, self.step_no = [], 0

    def tile(self, obs):
        sd, sp = obs["sensor_data"], obs["sensor_param"]
        grasp = grasp_of(self.policy)
        views = []
        for cam, tag in (("base_camera", "front"), ("hand_camera", "wrist"), ("left_camera", "left"), ("right_camera", "right")):
            img = np.ascontiguousarray(sd[cam]["rgb"][0].cpu().numpy())
            if grasp is not None and cam != "hand_camera":
                K = sp[cam]["intrinsic_cv"][0].cpu().numpy().astype(np.float64)
                E = sp[cam]["extrinsic_cv"][0].cpu().numpy().astype(np.float64)
                xyz, closing = np.asarray(grasp[0], np.float64), np.asarray(grasp[1], np.float64)
                pts = np.stack([xyz, xyz + 0.04 * closing, xyz - 0.04 * closing])
                cam_pts = pts @ E[:, :3].T + E[:, 3]
                uv = (cam_pts @ K.T)[:, :2] / cam_pts[:, 2:3]
                if np.all(cam_pts[:, 2] > 0):
                    p = [tuple(int(round(c)) for c in q) for q in uv]
                    cv2.line(img, p[1], p[2], (40, 220, 90), 2, cv2.LINE_AA)
                    cv2.circle(img, p[0], 5, (40, 220, 90), 2, cv2.LINE_AA)
            cv2.putText(img, tag, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            views.append(img)
        grid = np.concatenate([np.concatenate(views[:2], 1), np.concatenate(views[2:], 1)], 0)
        return grid

    def banner(self, outcome=None, color=(255, 255, 255)):
        b = np.full((BANNER, 2 * TILE, 3), 24, np.uint8)
        text(b, self.label, 17, (255, 255, 255))
        text(b, f'"{self.instruction}"   seed {self.seed}, {self.cell}, step {self.step_no}', 36, (200, 200, 200))
        if outcome:
            text(b, outcome, 56, color)
        return b

    def capture(self, obs):
        self.frames.append((self.tile(obs), self.step_no))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.capture(obs)
        return obs, info

    def step(self, action):
        result = self.env.step(action)
        self.step_no += 1
        self.capture(result[0])
        return result

    def write(self, path, row):
        ok = bool(row.get("success"))
        outcome = ("SUCCESS" + ("" if row.get("clean_success") else " (touched a neighbour)")) if ok else \
            "FAILED: " + str(row.get("failure", "")).replace("_", " ")
        color = (90, 230, 120) if ok else (255, 100, 90)
        writer = imageio_ffmpeg.write_frames(str(path), (2 * TILE, 2 * TILE + BANNER), fps=FPS, codec="libx264",
                                             quality=None, macro_block_size=16,
                                             output_params=["-crf", "28", "-preset", "medium", "-movflags", "+faststart"])
        writer.send(None)
        for i, (grid, step) in enumerate(self.frames):
            self.step_no = step
            last = i == len(self.frames) - 1
            frame = np.concatenate([self.banner(outcome if last else None, color), grid], 0)
            for _ in range(HOLD if last else 1):
                writer.send(np.ascontiguousarray(frame))
        writer.close()
        self.frames = []


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--policy", required=True, choices=sorted(POLICIES))
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    policy, label, layouts = build(a.policy)
    cells = load_cells(f"configs/demos/{layouts}.yaml")
    pool = EnvPool("OUAPickClutter-v0", obs_mode="rgb+depth+segmentation", control_mode="pd_ee_delta_pose")
    for seed in a.seeds:
        cell, kwargs = cell_for_seed(seed, cells)
        env = Recorder(pool.get(kwargs))
        env.start(policy, label, "", seed, cell)
        try:
            env.reset(seed=seed)
        except RuntimeError as e:
            print(json.dumps(dict(policy=a.policy, seed=seed, layout_failed=str(e)[:100])), flush=True)
            continue
        env.start(policy, label, env.unwrapped.instructions[0], seed, cell)  # run_episode resets the same scene
        torch.manual_seed(seed)
        np.random.seed(seed)
        row = run_episode(env, policy, seed)
        path = a.out / f"{a.policy}_seed{seed}.mp4"
        env.write(path, row)
        keep = {k: row.get(k) for k in ("seed", "target", "instruction", "num_objects", "layout_mode", "success",
                                         "clean_success", "grasp_success", "collided", "failure", "steps")}
        wp = getattr(policy, "waypoint", None)
        if isinstance(wp, dict):
            keep.update({k: wp.get(k) for k in ("xy_error_mm", "z_error_mm", "yaw_error_deg", "landed_on_target")})
        keep.update(policy=a.policy, label=label, cell=cell, video=path.name)
        with (a.out / "videos.jsonl").open("a") as f:
            print(json.dumps(keep), file=f)
        print(json.dumps(keep), flush=True)
    pool.close()


if __name__ == "__main__":
    main()
