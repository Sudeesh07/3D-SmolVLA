"""Measure matched-noise steering responses of the observed-geometry pilot checkpoint."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from smolvla3d.vla.geometry_smolvla import fusion_rgb, geometry_inputs, read_geometry_frame
from smolvla3d.vla.smolvla_policy import DemoFrames, CAMERA_SETS, load_agent
from smolvla3d.vla.vision_features import smolvla_patch_features

SHIFT_M = 0.030
COMMAND_MM = 100.0  # Panda pd_ee_delta_pose, root-frame translation


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--heldout-recovery", type=Path, help="Probe the first recorded offset frame of unseen layouts")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    device = args.device
    agent = load_agent(str(args.run / "policy"), device=device, n_action_steps=10)
    assert agent.pipeline.arm == "e1"
    config = agent.policy.config
    source = args.heldout_recovery or Path(__file__).parent / "inputs/pilot.h5"
    data = DemoFrames([str(source)], cameras=CAMERA_SETS["C4M"])
    validation = {s.rsplit(":", 1)[1] for s in json.loads((args.run / "train_log.json").read_text())["val_episodes"]}
    rows = []
    for i, path_name in enumerate(data.ep_names):
        path, episode = path_name.rsplit(":", 1)
        actions = data.actions_per_ep[i]
        close = int(np.flatnonzero(actions[:, 6] < 0)[0])
        t = 0 if args.heldout_recovery else close - 8
        assert t >= 0 and t + 10 <= len(actions)
        index = np.flatnonzero((data.ep_of == i) & (data.t_of == t))
        raw = data.sample(index, config.chunk_size)
        del raw["action"], raw["action_is_pad"]
        rgb = fusion_rgb({k: raw[k].to(device) for k in agent.cameras}, agent.cameras)
        batch = agent.pre(raw)
        frame = read_geometry_frame((path, episode, t, agent.pipeline.num_obs, [0, i, t]))
        geo = geometry_inputs([frame], device)
        assert frame["obs"]["n_points"] >= agent.pipeline.min_obs_points
        vit = smolvla_patch_features(agent.policy, rgb) if agent.pipeline.uses_vit else None
        with h5py.File(path, "r") as f:
            layout = int(f[episode].attrs["seed"])
        contexts = {"off": None}
        waypoints = {}
        for name, dx, dy in [("correct", 0, 0), ("xplus", SHIFT_M, 0), ("xminus", -SHIFT_M, 0),
                             ("yplus", 0, SHIFT_M), ("yminus", 0, -SHIFT_M)]:
            obs = dict(geo["obs"])
            obs["obs_world"] = obs["obs_world"] + obs["obs_world"].new_tensor([dx, dy, 0])
            contexts[name], diag = agent.pipeline(rgb, geo["depth_m"], geo["K"], geo["T_w2c"], vit, obs, geo["ee_pos"])
            if "waypoint" in diag:
                waypoints[name] = diag["waypoint"]
        for seed in [11, 41, 97]:
            noise = torch.randn((1, config.chunk_size, config.max_action_dim),
                                generator=torch.Generator().manual_seed(seed)).to(device)
            predictions = {}
            for name, context in contexts.items():
                agent.policy.reset()
                calls = agent.injector.calls
                inputs = dict(batch)
                if name in waypoints:
                    inputs["observation.state"] = torch.cat([batch["observation.state"], waypoints[name]], -1)
                with agent.injector.geometry(context):
                    chunk = agent.policy.predict_action_chunk(inputs, noise=noise.clone())
                assert (agent.injector.calls > calls) == (context is not None)
                cmd = agent.post(chunk[0, :10]).cpu().numpy()
                assert cmd.shape == (10, 7) and np.isfinite(cmd).all()
                predictions[name] = cmd
            if i == 0 and seed == 11:
                agent.policy.reset()
                inputs = dict(batch)
                if "correct" in waypoints:
                    inputs["observation.state"] = torch.cat([batch["observation.state"], waypoints["correct"]], -1)
                with agent.injector.geometry(contexts["correct"]):
                    repeated = agent.policy.predict_action_chunk(inputs, noise=noise.clone())
                np.testing.assert_allclose(agent.post(repeated[0, :10]).cpu().numpy(), predictions["correct"], atol=1e-5)
            for name, cmd in {**predictions, "expert": actions[t:t+10]}.items():
                xy = np.clip(cmd[:, :2], -1, 1).sum(axis=0) * COMMAND_MM
                rows.append(dict(layout=layout, episode=episode, split="test" if args.heldout_recovery else ("val" if episode in validation else "train"),
                                 frame=t, noise_seed=seed, condition=name, x_mm=float(xy[0]), y_mm=float(xy[1]),
                                 first_x_mm=float(np.clip(cmd[0, 0], -1, 1) * COMMAND_MM),
                                 first_y_mm=float(np.clip(cmd[0, 1], -1, 1) * COMMAND_MM)))
        print(episode, "done", flush=True)
    with (args.out / "commands.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
