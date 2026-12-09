"""SmolVLA + the 3D pathway (arms E1 / E2 / E2U): demo-frame geometry reader, batch assembly, save / load, and the
closed-loop agent. Thin glue between perception.geometry_pipeline (backbone-independent) and SmolVLA.

Training: images come from DemoFrames (RAM); depth, segmentation and camera parameters of the four fusion cameras
are read lazily from the demo HDF5 files by a process pool (`GeometryFrameReader`), which also extracts the target's
observed points (perception.geometry_pipeline.target_observation, the same function the rollout agent uses).
The frozen SigLIP features for the fusion come from the policy's own (frozen) vision encoder
(vla.vision_features.smolvla_patch_features), as in completion training.

Saved next to a SmolVLA checkpoint (save_pretrained dir): geometry.pt = tokenizer + injection-block weights + the
pipeline / injector configuration.
"""

from __future__ import annotations

import multiprocessing as mp
import os

import h5py
import numpy as np
import torch

from smolvla3d.perception.geometry_pipeline import (FUSION_CAMERAS, GeometryPipeline, stack_observations,
                                                target_observation)
from smolvla3d.vla.smolvla_policy import STATE_KEY, SmolVLAAgent, state_from

GEOMETRY_FILE = "geometry.pt"

# ---------------------------------------------------------------- demo frames (worker processes)

_FILES: dict = {}


def _file(path):
    if path not in _FILES:
        _FILES[path] = h5py.File(path, "r")
    return _FILES[path]


def _camera(g, cam, t):
    K, E = g[f"camera/{cam}/intrinsic_cv"], g[f"camera/{cam}/extrinsic_cv"]
    K = K[t] if K.ndim == 3 else K[()]
    E = E[t] if E.ndim == 3 else E[()]
    return K, E


def read_geometry_frame(job) -> dict:
    """job = (path, episode name, t, num_obs, rng seed list) -> arrays for one frame (worker-safe)."""
    path, name, t, num_obs, seed = job
    g = _file(path)[name]
    depth = np.stack([g[f"obs/{c}/depth"][t] for c in FUSION_CAMERAS])
    seg = np.stack([g[f"obs/{c}/segmentation"][t] for c in FUSION_CAMERAS])
    KE = [_camera(g, c, t) for c in FUSION_CAMERAS]
    K, E = np.stack([k for k, _ in KE]).astype(np.float32), np.stack([e for _, e in KE]).astype(np.float32)
    obs = target_observation(depth, seg, K, E, int(g.attrs["target_seg_id"]), num_obs=num_obs,
                             rng=np.random.default_rng(seed))
    return dict(depth=depth, K=K, E=E, ee=g["obs/tcp_pose"][t, :3].astype(np.float32), obs=obs)


class GeometryFrameReader:
    """Reads the geometry inputs of DemoFrames frame ids with a process pool; `submit` returns an async handle."""

    def __init__(self, data, num_obs: int, workers: int = 6, seed: int = 0):
        self.ep_names, self.ep_of, self.t_of = data.ep_names, data.ep_of, data.t_of
        self.num_obs, self.seed = num_obs, seed
        self.pool = mp.get_context("spawn").Pool(workers) if workers > 0 else None

    def _jobs(self, ids, step):
        jobs = []
        for i in np.asarray(ids).tolist():
            path, name = self.ep_names[self.ep_of[i]].rsplit(":", 1)
            jobs.append((path, name, int(self.t_of[i]), self.num_obs, [self.seed, int(i), int(step)]))
        return jobs

    def submit(self, ids, step: int):
        jobs = self._jobs(ids, step)
        if self.pool is None:
            res = [read_geometry_frame(j) for j in jobs]
            return _Done(res)
        return self.pool.map_async(read_geometry_frame, jobs)

    def read(self, ids, step: int) -> list[dict]:
        return self.submit(ids, step).get()

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()


class _Done:
    def __init__(self, v):
        self.v = v

    def get(self):
        return self.v


def geometry_inputs(frames: list[dict], device) -> dict:
    """Stack reader outputs into the tensors GeometryPipeline.forward takes (except rgb / vit)."""
    depth = torch.from_numpy(np.stack([f["depth"] for f in frames]).astype(np.float32) / 1000.0).to(device)
    return dict(depth_m=depth, K=torch.from_numpy(np.stack([f["K"] for f in frames])).to(device),
                T_w2c=torch.from_numpy(np.stack([f["E"] for f in frames])).to(device),
                ee_pos=torch.from_numpy(np.stack([f["ee"] for f in frames])).to(device),
                obs=stack_observations([f["obs"] for f in frames], device))


def fusion_rgb(images: dict, cameras: dict) -> torch.Tensor:
    """(B, V, 3, H, W) in [0, 1], views in FUSION_CAMERAS order, from a batch keyed by policy image keys."""
    by_cam = {cam: key for key, cam in cameras.items()}
    missing = [c for c in FUSION_CAMERAS if c not in by_cam]
    if missing:
        raise ValueError(f"the 3D pathway needs all four cameras; the policy has no {missing} (use --cameras C4)")
    return torch.stack([images[by_cam[c]] for c in FUSION_CAMERAS], 1)


def geometry_context(pipeline: GeometryPipeline, policy, rgb: torch.Tensor, geo: dict):
    from smolvla3d.vla.vision_features import smolvla_patch_features

    vit = smolvla_patch_features(policy, rgb) if pipeline.uses_vit else None
    return pipeline(rgb, geo["depth_m"], geo["K"], geo["T_w2c"], vit, geo["obs"], geo["ee_pos"])


# ---------------------------------------------------------------- save / load

def save_geometry(path_dir: str, pipeline: GeometryPipeline, injector, extra: dict | None = None):
    torch.save(dict(meta=pipeline.meta, layer_indices=list(injector.layer_indices), tokenizer=pipeline.tokenizer.state_dict(),
                    injector=injector.state_dict(), **(extra or {})), os.path.join(path_dir, GEOMETRY_FILE))


def build_geometry(policy, meta: dict, layer_indices=None, device="cuda"):
    from smolvla3d.vla.smolvla_injection import attach_geometry_injection

    pipeline = GeometryPipeline(meta["completion_ckpt"], meta["calibrator"], meta["arm"], d_geo=meta["d_geo"],
                                min_obs_points=meta["min_obs_points"], waypoint=meta.get("waypoint", False)).to(device)
    injector = attach_geometry_injection(policy, d_geo=meta["d_geo"], layer_indices=layer_indices, device=device)
    return pipeline, injector


def load_geometry(policy, path_dir: str, device="cuda"):
    ck = torch.load(os.path.join(path_dir, GEOMETRY_FILE), map_location="cpu", weights_only=False)
    pipeline, injector = build_geometry(policy, ck["meta"], ck["layer_indices"], device)
    pipeline.tokenizer.load_state_dict(ck["tokenizer"])
    injector.load_state_dict(ck["injector"])
    pipeline.eval()
    injector.eval()
    return pipeline, injector


# ---------------------------------------------------------------- closed loop

class SmolVLAGeometryAgent(SmolVLAAgent):
    """SmolVLAAgent + the 3D pathway (env obs_mode 'rgb+depth+segmentation'). Geometry is computed only when the
    policy predicts a new chunk; the target's instance id comes from the env (oracle mask, as in training)."""

    def __init__(self, policy, preprocess, postprocess, pipeline, injector, device="cuda", name=None):
        super().__init__(policy, preprocess, postprocess, device=device, name=name or f"smolvla_{pipeline.arm}")
        self.pipeline, self.injector = pipeline, injector
        self.target_id, self.last_diag, self.rng = None, None, np.random.default_rng(0)

    def reset(self, env, seed: int) -> None:
        super().reset(env, seed)
        self.target_id = int(env.unwrapped.target_segmentation_ids()[0])
        self.rng = np.random.default_rng([seed, 7])
        self.last_diag = None

    @torch.no_grad()
    def act(self, obs) -> np.ndarray:
        images = self.policy_images(obs)
        batch = dict(images)
        batch[STATE_KEY] = torch.from_numpy(state_from(obs["agent"]["qpos"], obs["extra"]["tcp_pose"]))[None]
        batch["task"] = [self.task]
        batch = self.pre(batch)
        if not self.policy._check_get_actions_condition():
            return self.post(self.policy.select_action(batch))[0].float().cpu().numpy()
        sd, sp = obs["sensor_data"], obs["sensor_param"]
        depth = np.stack([sd[c]["depth"][..., 0] for c in FUSION_CAMERAS])
        seg = np.stack([sd[c]["segmentation"][..., 0] for c in FUSION_CAMERAS])
        K = np.stack([sp[c]["intrinsic_cv"] for c in FUSION_CAMERAS]).astype(np.float32)
        E = np.stack([sp[c]["extrinsic_cv"] for c in FUSION_CAMERAS]).astype(np.float32)
        frame = dict(depth=depth, K=K, E=E, ee=np.asarray(obs["extra"]["tcp_pose"][:3], np.float32),
                     obs=target_observation(depth, seg, K, E, self.target_id, num_obs=self.pipeline.num_obs, rng=self.rng))
        geo = geometry_inputs([frame], self.device)
        rgb = fusion_rgb({k: v.to(self.device) for k, v in images.items()}, self.cameras)
        ctx, diag = geometry_context(self.pipeline, self.policy, rgb, geo)
        self.last_diag = dict(n_obs_points=int(frame["obs"]["n_points"]),
                              mean_confidence=float(diag["confidence"].mean()) if "confidence" in diag else None)
        if "waypoint" in diag:
            batch[STATE_KEY] = torch.cat([batch[STATE_KEY], diag["waypoint"]], dim=-1)
        with self.injector.geometry(ctx):
            action = self.policy.select_action(batch)
        return self.post(action)[0].float().cpu().numpy()
