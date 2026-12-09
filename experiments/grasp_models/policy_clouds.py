"""Frozen camera predictions for training and live grasp-conditioned policies."""
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from live_demo import LiveGrasp
from mask_completion import predicted_seg
from prepare import CAMS, OUT, ROOT
from target_mask import TargetMask
from smolvla3d.perception.geometry_pipeline import (
    FUSION_CAMERAS, GeometryPipeline, stack_observations, target_observation,
)
from smolvla3d.vla.geometry_smolvla import _camera
from smolvla3d.vla.smolvla_policy import oracle_waypoint, state_from
from smolvla3d.vla.vision_features import smolvla_patch_features

BASE = ROOT / "outputs/smolvla/e0_c4_oracle_b32_s20k/policy_best_aim"
FILES = sorted((ROOT / "data/demos/canon_v1").glob("*.h5"))
STRIDE = 10
CHUNK = 50


def recorded_obs(group, t):
    sensors, params = {}, {}
    for cam in FUSION_CAMERAS:
        sensors[cam] = dict(rgb=group[f"obs/{cam}/rgb"][t], depth=group[f"obs/{cam}/depth"][t])
        K, E = _camera(group, cam, t)
        params[cam] = dict(intrinsic_cv=K, extrinsic_cv=E)
    return dict(sensor_data=sensors, sensor_param=params)


class Perception:
    def __init__(self, device="cuda"):
        self.device = device
        self.grasp = LiveGrasp(device)
        ck = torch.load(OUT / "mask_head.pt", map_location=device, weights_only=True)
        self.vocab = ck["vocab"]
        self.mask = TargetMask(len(self.vocab)).to(device).eval()
        self.mask.load_state_dict(ck["model"])
        root = ROOT / "outputs/trajectory_conf_v1"
        self.pipe = GeometryPipeline(str(root / "model/best.pt"), str(root / "conf/calibrator_tau5mm.json"),
                                     arm="e2u").to(device).eval()

    @torch.inference_mode()
    def cloud(self, obs, task):
        sd, sp = obs["sensor_data"], obs["sensor_param"]
        cams = FUSION_CAMERAS
        def tensor(x):
            return torch.as_tensor(x, device=self.device)
        rgb = tensor(np.stack([sd[c]["rgb"] for c in cams])).permute(0, 3, 1, 2)[None].float() / 255
        depth = np.stack([np.asarray(sd[c]["depth"]).reshape(rgb.shape[-2:]) for c in cams])
        K, E = [np.stack([sp[c][key] for c in cams]).astype(np.float32)
                for key in ("intrinsic_cv", "extrinsic_cv")]
        fine = smolvla_patch_features(self.grasp.policy, rgb, pool=1)
        static = fine[:, [cams.index(c) for c in CAMS]].movedim(2, -1)
        reduced = (F.layer_norm(static, (768,)) @ self.grasp.projection).movedim(-1, 2)
        logits = self.mask(reduced, tensor([self.vocab.index(task)]))[0].cpu()
        target = target_observation(depth, predicted_seg(logits, depth, K, E), K, E, 1,
                                    num_obs=self.pipe.num_obs, rng=np.random.default_rng(0))
        obs3d = stack_observations([target], self.device)
        coarse = F.avg_pool2d(fine.flatten(0, 1), 2).unsqueeze(0)
        pred = self.pipe.perceive(rgb, tensor(depth.astype(np.float32) / 1000)[None], tensor(K)[None],
                                  tensor(E)[None], coarse, obs3d)
        features = {k: pred["memory"][k] for k in ("tokens", "anchors", "valid")}
        features.update(observed=obs3d["obs_world"], inferred=pred["inf_world"],
                        conf=pred["confidence"], ok=pred["obs_ok"])
        return {k: v[0].cpu().numpy() for k, v in features.items()}


def prepare(root, shard):
    if len(FILES) != 12:
        raise RuntimeError(f"expected 12 canon_v1 shards, found {len(FILES)}")
    source = FILES[shard]
    cache = root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / f"{shard:02d}.h5"
    if dest.exists():
        return
    perception = Perception()
    forbidden = {r["seed"] for r in json.loads((OUT / "episodes.json").read_text())}
    temp = dest.with_suffix(".partial")
    with h5py.File(source, "r") as src, h5py.File(temp, "w") as out:
        out.attrs["source"] = str(source)
        for name in sorted(k for k in src if k.startswith("ep_")):
            group = src[name]
            seed, task = int(group.attrs["seed"]), str(group.attrs["instruction"])
            if seed in forbidden or 500 <= seed < 600:
                raise RuntimeError(f"layout overlap: {seed}")
            ep = out.create_group(name)
            ep.attrs.update(seed=seed, task=task)
            actions = group["actions"][:]
            for i, t in enumerate(range(0, len(actions), STRIDE)):
                obs = recorded_obs(group, t)
                if t == 0:
                    xyz, yaw = perception.grasp.predict(obs, task)
                    closing = np.array([np.cos(yaw), np.sin(yaw), 0])
                tcp = group["obs/tcp_pose"][t]
                rows = perception.cloud(obs, task)
                chunk = actions[t:t + CHUNK]
                rows.update(rgb=np.stack([obs["sensor_data"][c]["rgb"] for c in FUSION_CAMERAS]),
                            state=state_from(group["obs/qpos"][t], tcp), ee=tcp[:3],
                            waypoint=oracle_waypoint(xyz, closing, tcp[:3]),
                            action=np.pad(chunk, ((0, CHUNK-len(chunk)), (0, 0))),
                            pad=np.arange(CHUNK) >= len(chunk))
                for key, value in rows.items():
                    if i == 0:
                        ep.create_dataset(key, (len(range(0, len(actions), STRIDE)), *value.shape),
                                          dtype=value.dtype)
                    ep[key][i] = value
            print("cached", name, seed, flush=True)
    temp.replace(dest)



if __name__ == "__main__":
    import sys
    prepare(Path(sys.argv[1]), int(sys.argv[2]))
