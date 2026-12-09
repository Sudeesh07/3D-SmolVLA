"""Matched closed-loop rollouts. Simulator visibility is used only to score the baseline scenes."""
import json
import os
import tempfile
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

import smolvla3d.envs.ouapick
from smolvla3d.envs.amodal import render_views, segmentation_ids
from smolvla3d.eval.layouts import EnvPool, cell_for_seed, load_cells
from smolvla3d.eval.rollout import run_episode
from smolvla3d.perception.meshes import sample_posed_surface
from smolvla3d.perception.occlusion import occlusion_record, surface_visibility
from smolvla3d.vla.smolvla_policy import SmolVLAAgent
from policy_clouds import FUSION_CAMERAS, Perception
from train_policy_clouds import CLOUD, STEPS, agent_for


def visibility(env, obs, seed):
    u = env.unwrapped
    slot, tid = int(u.target_idx[0]), int(u.target_segmentation_ids()[0])
    ids = segmentation_ids(u)
    surface = sample_posed_surface(u.target_model_ids()[0], u.target_pose()[0].cpu().numpy(), 2048,
                                   seed=seed * 16 + slot)
    labels = []
    for hide in (False, True):
        views = render_views(u, cameras=FUSION_CAMERAS, hide_objects=hide, hide_robot=hide, keep_slot=slot)
        lab = {}
        for c in FUSION_CAMERAS:
            K, E = [obs["sensor_param"][c][k][0].cpu().numpy().astype(np.float64)
                    for k in ("intrinsic_cv", "extrinsic_cv")]
            lab[c] = surface_visibility(surface, views[c]["depth"], views[c]["segmentation"], K, E, tid,
                                        ids["objects"], ids["robot"], tol=.005, strict=True)
        labels.append(lab)
    record = occlusion_record(*labels, FUSION_CAMERAS)
    return dict(clutter_occ=float(record["clutter_occ"]) if record["clutter_occ_defined"] else None,
                clutter_bin=record["clutter_bin"], seen_in_scene=float(record["seen_in_scene"]))


class Rollout:
    def __init__(self, agent, adapter, perception, donor, waypoints):
        self.agent, self.adapter, self.perception, self.donor = agent, adapter, perception, donor
        self.waypoints = waypoints
        self.waypoints.mkdir(exist_ok=True)
        self.donors = sorted(donor)
        self.name = f"grasp_clouds_{adapter.arm}"

    def reset(self, env, seed):
        SmolVLAAgent.reset(self.agent, env, seed)
        self.seed = seed
        torch.manual_seed(seed)
        self.waypoint = None
        self.replans = 0
        self.donor_name = self.donors[np.random.default_rng(seed).integers(len(self.donors))]

    @torch.no_grad()
    def act(self, obs):
        if self.waypoint is None:
            path = self.waypoints / f"{self.seed}.json"
            if not path.exists():
                xyz, yaw = self.perception.grasp.predict(obs, self.agent.task)
                record = dict(task=self.agent.task, waypoint=[*np.asarray(xyz).tolist(), float(yaw)])
                with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as tmp:
                    json.dump(record, tmp)
                try:
                    os.link(tmp.name, path)
                except FileExistsError:
                    pass  # another evaluation worker published this scene's grasp
                finally:
                    Path(tmp.name).unlink()
            record = json.loads(path.read_text())
            if record["task"] != self.agent.task:
                raise ValueError(f"instruction mismatch at seed {self.seed}")
            self.waypoint = record["waypoint"]
            xyz, yaw = np.asarray(self.waypoint[:3]), self.waypoint[3]
            self.agent.grasp = xyz, np.array([np.cos(yaw), np.sin(yaw), 0])
        if not self.agent.policy._check_get_actions_condition() or self.adapter.arm == "baseline" or self.mode == "remove":
            return self.agent.act(obs)
        if self.mode == "shuffle":
            ep = self.donor[self.donor_name]
            t = min(self.replans, len(ep["ok"]) - 1)
            cloud = {k: ep[k][t] for k in CLOUD}
        else:
            cloud = self.perception.cloud(obs, self.agent.task)
        self.replans += 1
        tensors = {k: torch.as_tensor(v, device=self.agent.device)[None] for k, v in cloud.items()}
        ee = torch.as_tensor(obs["extra"]["tcp_pose"][:3], device=self.agent.device)[None]
        with self.adapter.context(tensors, ee, self.mode):
            return self.agent.act(obs)


def evaluate(root, arm):
    agent, adapter = agent_for(arm)
    ck = torch.load(root / arm / "checkpoint.pt", weights_only=True, map_location="cpu")
    if ck["arm"] != arm or ck["step"] != STEPS:
        raise RuntimeError("incomplete or mismatched training checkpoint")
    assert set(ck["model"]) == {n for n,p in agent.policy.named_parameters() if p.requires_grad}
    agent.policy.load_state_dict(ck["model"], strict=False)
    adapter.load_state_dict(ck["adapter"])
    adapter.eval()
    del ck
    cells = load_cells("configs/demos/mixed_v1.yaml")
    pool = EnvPool("OUAPickClutter-v0", obs_mode="rgb+depth+segmentation", control_mode="pd_ee_delta_pose")
    with h5py.File(root / "cache/00.h5", "r") as donor:
        policy = Rollout(agent, adapter, Perception(), donor, root / "dev_waypoints")
        for mode in modes(arm):
            policy.mode = mode
            path = root / arm / f"{mode}.jsonl"
            done = {json.loads(l)["seed"] for l in path.read_text().splitlines()} if path.exists() else set()
            with path.open("a") as out:
                for seed in range(500, 600):
                    if seed in done:
                        continue
                    cell, kwargs = cell_for_seed(seed, cells)
                    env = pool.get(kwargs)
                    try:
                        obs, _ = env.reset(seed=seed)
                    except RuntimeError as e:
                        if not str(e).startswith("could not place"):
                            raise
                        row = dict(seed=seed, cell=cell, layout_failed=True)
                    else:
                        vis = visibility(env, obs, seed) if arm == "baseline" else {}
                        row = run_episode(env, policy, seed)
                        row.update(cell=cell, waypoint=policy.waypoint, **vis)
                    print(json.dumps(row), file=out, flush=True)
                    print(arm, mode, seed, row.get("clean_success"), flush=True)
    pool.close()


def modes(arm):
    if arm == "baseline":
        return ["normal"]
    modes = ["normal", "remove", "shuffle"]
    if arm == "confident":
        modes.append("uniform_conf")
    return modes


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), sys.argv[2])

