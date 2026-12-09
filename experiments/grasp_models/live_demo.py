"""Run the trained RGB + depth waypoint picker on live simulator observations."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
from torch.nn import functional as F

from observed import DepthRefiner
from prepare import CAMS, E0, OUT
from train import Waypoints, decode, grid_coords, project
from smolvla3d.eval.layouts import EnvPool, cell_for_seed, load_cells
from smolvla3d.eval.rollout import run_episode
from smolvla3d.vla.smolvla_policy import load_agent
from smolvla3d.vla.vision_features import smolvla_patch_features


class LiveGrasp:
    def __init__(self, device):
        self.device = device
        self.policy = load_agent(str(E0), device=device).policy
        ck = torch.load(OUT / "head.pt", weights_only=True, map_location=device)
        self.vocab = ck["vocab"]
        self.head = Waypoints(len(self.vocab)).to(device).eval()
        self.head.load_state_dict(ck["model"])
        self.projection = torch.load(OUT / "projection.pt", weights_only=True, map_location=device)
        self.refiner = DepthRefiner()
        self.grid = torch.cartesian_prod(*(torch.arange(lo, hi + .001, .005, device=device)
                                          for lo, hi in [(-.20, .20), (-.27, .27), (.005, .18)]))

    @torch.inference_mode()
    def predict(self, obs, instruction):
        sd, sp = obs["sensor_data"], obs["sensor_param"]
        rgb = torch.as_tensor(np.stack([sd[c]["rgb"] for c in CAMS]), device=self.device)
        views = [(sd[c]["depth"].reshape(rgb.shape[1], rgb.shape[2]),
                  sp[c]["intrinsic_cv"], sp[c]["extrinsic_cv"]) for c in CAMS]
        features = smolvla_patch_features(self.policy, rgb.permute(0, 3, 1, 2)[None].float() / 255, pool=1)
        reduced = F.layer_norm(features.movedim(2, -1), (768,)) @ self.projection
        cam = torch.as_tensor(np.stack([K @ E for _, K, E in views]), device=self.device).float()
        projected = grid_coords(project(self.grid, cam)).transpose(0, 1).contiguous()
        task = torch.tensor([self.vocab.index(instruction)], device=self.device)
        output = self.head(reduced.movedim(-1, 2).half(), task)
        xyz, yaw = decode(output, self.grid, projected)
        angle = yaw.item()
        return self.refiner(views, xyz[0].cpu().numpy(), angle, instruction), angle


class LivePicker:
    name = "live_rgb_depth_waypoint"

    def __init__(self, predictor):
        self.predictor = predictor

    def reset(self, env, seed):
        from smolvla3d.experts.scripted_picker import ScriptedPicker
        self.controller = ScriptedPicker(env, seed=seed)
        self.instruction = env.unwrapped.instructions[0]
        self.pose = None

    def act(self, obs):
        from smolvla3d.experts.topdown_grasp import GraspCandidate
        if self.pose is None:
            xyz, yaw = self.predictor.predict(obs, self.instruction)
            self.pose = dict(xyz=xyz.tolist(), yaw=yaw)
            self.controller.set_grasp(GraspCandidate(xyz, np.array([np.cos(yaw), np.sin(yaw), 0.]),
                                                     np.array([0., 0., -1.]), 0., 0.))
        return self.controller.act()


def main():
    import gymnasium as gym
    import smolvla3d.envs.ouapick  # register the task

    class Video(gym.Wrapper):
        def capture(self, obs):
            images = [obs["sensor_data"][c]["rgb"][0].cpu().numpy() for c in ("base_camera", "hand_camera")]
            self.encoder.send(np.ascontiguousarray(np.concatenate(images, axis=1)))

        def reset(self, **kwargs):
            obs, info = self.env.reset(**kwargs)
            self.capture(obs)
            return obs, info

        def step(self, action):
            result = self.env.step(action)
            self.capture(result[0])
            return result

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=500)
    parser.add_argument("--episodes", type=int, default=12)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    picker = LivePicker(LiveGrasp("cuda"))
    cells = load_cells("configs/demos/mixed_v1.yaml")
    for seed in range(args.seed_start, args.seed_start + args.episodes):
        cell, kwargs = cell_for_seed(seed, cells)
        pool = EnvPool("OUAPickClutter-v0", obs_mode="rgb+depth", control_mode="pd_ee_delta_pose")
        movie = args.out / f"seed_{seed}.mp4"
        try:
            video = Video(pool.get(kwargs))
            video.encoder = imageio_ffmpeg.write_frames(str(movie), (512, 256), fps=20, codec="libx264")
            video.encoder.send(None)
            try:
                row = run_episode(video, picker, seed)
                row.update(waypoint=picker.pose, video=movie.name)
            finally:
                video.encoder.close()
        except RuntimeError as exc:
            if not str(exc).startswith("could not place"):
                raise
            row = dict(seed=seed, layout_failed=True, error=str(exc))
            movie.unlink(missing_ok=True)
        finally:
            pool.close()
        row["cell"] = cell
        with (args.out / "attempts.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
