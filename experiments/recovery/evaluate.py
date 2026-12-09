"""Evaluate normal and recovery starts on the same held-out layout/target pairs."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import cv2
import gymnasium as gym
import h5py
import imageio_ffmpeg
import numpy as np
import torch

import smolvla3d.envs.ouapick  # registers the simulator
from smolvla3d.eval.layouts import EnvPool, cell_for_seed, load_cells
from smolvla3d.eval.rollout import run_episode
from smolvla3d.experts.scripted_picker import GRIPPER_OPEN, Phase, ScriptedPicker
from smolvla3d.vla.smolvla_policy import load_agent
from smolvla3d.perception.geometry_pipeline import FUSION_CAMERAS, target_observation
from smolvla3d.experts.scripted_picker import POS_SCALE


class AlignThenAct:
    """On recovery starts, align the open gripper horizontally before handing off to the policy."""
    def __init__(self, agent):
        self.agent = agent
        self.name = agent.name + "_aligned"

    def reset(self, env, seed):
        self.agent.reset(env, seed)
        self.target_id = int(env.unwrapped.target_segmentation_ids()[0])
        self.steps = 0
        self.active = True
        self.rng = np.random.default_rng([seed, 23])

    def act(self, obs):
        if self.active:
            sd, sp = obs["sensor_data"], obs["sensor_param"]
            cloud = target_observation(
                np.stack([sd[c]["depth"][..., 0] for c in FUSION_CAMERAS]),
                np.stack([sd[c]["segmentation"][..., 0] for c in FUSION_CAMERAS]),
                np.stack([sp[c]["intrinsic_cv"] for c in FUSION_CAMERAS]),
                np.stack([sp[c]["extrinsic_cv"] for c in FUSION_CAMERAS]),
                self.target_id, rng=self.rng)
            pts = cloud["obs_world"]
            tcp = obs["extra"]["tcp_pose"][:3]
            delta = pts.mean(0)[:2] - tcp[:2]
            distance = np.linalg.norm(delta)
            if (cloud["n_points"] >= 32 and self.steps < 10 and distance > 0.005
                    and tcp[2] > np.percentile(pts[:, 2], 95) + 0.01):
                self.steps += 1
                action = np.zeros(7, np.float32)
                action[:2] = delta * min(1, 0.03 / distance) / POS_SCALE
                action[6] = GRIPPER_OPEN
                return action
            self.active = False
        return self.agent.act(obs)



class RecordedStart(gym.Wrapper):
    def __init__(self, env, episode, mode, video_path=None):
        super().__init__(env)
        self.episode = episode
        self.mode = mode
        self.goal = np.array(json.loads(episode.attrs["grasp_tcp_position"]))
        self.errors = []
        self.video_path = video_path
        self.frames = []

    def capture(self, obs):
        if self.video_path is None:
            return
        views = [obs["sensor_data"][cam]["rgb"][0].detach().cpu().numpy().copy()
                 for cam in ("base_camera", "hand_camera")]
        self.frames.append(np.concatenate(views, axis=1))

    def save_video(self, record):
        if self.video_path is None:
            return
        self.video_path.parent.mkdir(parents=True, exist_ok=True)
        label = f"{record['policy']} | {self.mode} | {record['instruction']}"
        result = f"success {record['success']} | clean {record['clean_success']} | grasp {record['grasp_success']}"
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", "512x300", "-r", "20", "-i", "-", "-c:v", "libx264",
                   "-threads", "2", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(self.video_path)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for frame in self.frames:
                canvas = np.zeros((300, 512, 3), dtype=np.uint8)
                canvas[44:] = frame
                cv2.putText(canvas, label[:70], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, .43,
                            (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(canvas, result, (4, 37), cv2.FONT_HERSHEY_SIMPLEX, .43,
                            (255, 255, 255), 1, cv2.LINE_AA)
                encoder.stdin.write(canvas.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError(f"Video encoding failed for {self.video_path}")
        self.frames.clear()

    def reset(self, *, seed, options):
        obs, info = self.env.reset(seed=seed, options=options)
        if self.mode == "recovery":
            picker = ScriptedPicker(self.env, seed=seed)
            grasp = picker.plan()
            np.testing.assert_allclose(grasp.tcp_position, self.goal, atol=0.001)
            offset = np.array(json.loads(self.episode.attrs["recovery_offset_m"]))
            offset[2] = self.episode.attrs["recovery_height_m"]
            picker.phases = [Phase("offset_start", self.goal + offset, GRIPPER_OPEN, 0.005, 60)]
            while picker.phase != "done":
                obs, _, term, trunc, info = self.env.step(picker.act())
                if bool(term[0] or trunc[0] or info["collided"][0]):
                    raise RuntimeError("Could not reproduce clean recovery start")
            if picker.log.phase_timeouts:
                raise RuntimeError("Offset setup timed out")
        tcp = obs["extra"]["tcp_pose"][0, :3].cpu().numpy()
        np.testing.assert_allclose(tcp, self.episode["obs/tcp_pose"][0, :3], atol=0.005)
        self.errors = [1000 * np.linalg.norm(tcp[:2] - self.goal[:2])]
        self.capture(obs)
        return obs, info

    def step(self, action):
        result = self.env.step(action)
        tcp = result[0]["extra"]["tcp_pose"][0, :2].cpu().numpy()
        self.errors.append(1000 * np.linalg.norm(tcp - self.goal[:2]))
        self.capture(result[0])
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--align", action="store_true")
    parser.add_argument("--action-steps", type=int, choices=(1, 10), default=10)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--videos", type=Path, help="Save actual model rollouts as front and wrist MP4 clips")
    args = parser.parse_args()
    run = args.run
    if (args.align or args.action_steps != 10 or args.split != "test") and args.out is None:
        parser.error("Specify --out for alternate rollouts to preserve the baseline")

    agent = load_agent(str(run / "policy"), n_action_steps=args.action_steps)
    cells = load_cells("configs/demos/mixed_v1.yaml")
    rows = []
    prefix = "test" if args.split == "test" else "fit"
    allowed = None
    if args.split == "validation":
        recorded = json.loads((run / "train_log.json").read_text())["val_episodes"]
        allowed = {entry.rsplit(":", 1)[1] for entry in recorded}
    for mode in ("standard", "recovery"):
        with h5py.File(Path(__file__).parent / "inputs" / f"{prefix}_{mode}.h5") as f:
            for name, ep in f.items():
                if allowed is not None and name not in allowed:
                    continue
                seed, slot = int(ep.attrs["seed"]), int(ep.attrs["target_idx"])
                pool = EnvPool("OUAPickClutter-v0", obs_mode="rgb+depth+segmentation", control_mode="pd_ee_delta_pose")
                try:
                    video_path = args.videos / f"{mode}_{name}.mp4" if args.videos else None
                    env = RecordedStart(pool.get(cell_for_seed(seed, cells)[1]), ep, mode, video_path)
                    torch.manual_seed(seed * 31 + slot)
                    actor = AlignThenAct(agent) if args.align and mode == "recovery" else agent
                    row = run_episode(env, actor, seed, target_slot=slot)
                    row["align_steps"] = actor.steps if isinstance(actor, AlignThenAct) else 0
                    row["action_steps"] = args.action_steps
                    row.update(start=mode, episode=name, initial_xy_mm=float(env.errors[0]),
                               xy_mm_after_10=float(env.errors[min(10, len(env.errors)-1)]))
                    rows.append(row)
                    env.save_video(row)
                finally:
                    pool.close()
    (args.out or run / "paired_rollouts.json").write_text(json.dumps(rows, indent=2))
    if args.videos:
        args.videos.mkdir(parents=True, exist_ok=True)
        with (args.videos / "index.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["episode", "start", "instruction", "success",
                                                   "clean_success", "grasp_success", "video"])
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row[key] for key in writer.fieldnames if key != "video"}
                                | {"video": f"{row['start']}_{row['episode']}.mp4"})


if __name__ == "__main__":
    main()
