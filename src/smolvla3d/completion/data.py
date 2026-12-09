"""Completion datasets: on-disk format, network input normalisation, torch Dataset.

On-disk format (one `samples.npz` per split directory, written by
scripts/build_completion_dataset.py, no pickled objects):

  per sample s (S samples; one target object in one scene state)
    obs_points    (sum N_s, 3) f32  observed target points, world frame (sensor data only)
    obs_rgb       (sum N_s, 3) u8
    obs_camera    (sum N_s,)   i8   camera index per point (provenance)
    obs_offsets   (S + 1,)     i64  sample s owns obs_*[obs_offsets[s]:obs_offsets[s+1]]
    complete_points (S, K, 3) f32   true surface samples at the true pose (privileged)
    complete_label  (S, K)    i8    SURFACE_LABELS fused over cameras
    complete_label_per_view (S, C, K) i8
    camera_centers  (S, C, 3) f32
    occlusion, visible_px, amodal_px (S, C)  pixel occlusion per camera (amodal render)
    scene_index (S,) i64, seed, slot, t (S,) i64, model_id (S,) str, is_episode_target (S,) bool
  per scene state c (shared by its samples)
    scene_depth (Sc, C, H, W) i16 mm, scene_K (Sc, C, 3, 3), scene_E (Sc, C, 3, 4), scene_seed (Sc,)

Network frame: world axes (gravity-aligned; the table top is z = 0) translated to the
observed centroid and divided by UNIT. Per-point input features (IN_DIM = 7):
  [x, y, z] relative position / UNIT, [vx, vy, vz] unit viewing ray from the point's
  camera, [h] height above the table / UNIT.
The viewing ray tells the network which side of the object each camera saw.
"""

import json
import os

import numpy as np

from smolvla3d.perception.occlusion import VISIBLE

UNIT = 0.1  # metres per network unit
IN_DIM = 7

ARRAY_KEYS_PER_SAMPLE = (
    "complete_points", "complete_label", "complete_label_per_view", "camera_centers",
    "occlusion", "visible_px", "amodal_px", "scene_index", "seed", "slot", "t", "model_id",
    "is_episode_target",
)


def make_input(p_obs: np.ndarray, obs_camera: np.ndarray, camera_centers: np.ndarray, center=None):
    """World-frame observed points -> (features (N, IN_DIM) f32, centre (3,) f64)."""
    p = np.asarray(p_obs, dtype=np.float64)
    if center is None:
        center = p.mean(axis=0)
    rel = (p - center) / UNIT
    ray = p - np.asarray(camera_centers, dtype=np.float64)[np.asarray(obs_camera, dtype=np.int64)]
    ray /= np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-9)
    feats = np.concatenate([rel, ray, p[:, 2:3] / UNIT], axis=1)
    return feats.astype(np.float32), np.asarray(center, dtype=np.float64)


def to_world(points_net, center) -> np.ndarray:
    return np.asarray(points_net, dtype=np.float64) * UNIT + np.asarray(center, dtype=np.float64)


class CompletionWriter:
    """Accumulates samples and scene states, then writes one split (refuses to overwrite)."""

    def __init__(self):
        self.samples, self.scenes = [], []

    def add_scene(self, seed: int, depth, K, E, rgb=None) -> int:
        scene = dict(scene_depth=np.asarray(depth, np.int16), scene_K=np.asarray(K, np.float32),
                     scene_E=np.asarray(E, np.float32), scene_seed=int(seed))
        if rgb is not None:
            scene["scene_rgb"] = np.asarray(rgb, np.uint8)  # (V, H, W, 3): multi-view fusion input (v1)
        self.scenes.append(scene)
        return len(self.scenes) - 1

    def add_sample(self, sample: dict, scene_index: int, occlusion, visible_px, amodal_px):
        m = sample["meta"]
        self.samples.append(dict(
            obs_points=sample["p_obs"], obs_rgb=sample["rgb_obs"], obs_camera=sample["obs_camera"],
            complete_points=sample["p_complete"], complete_label=sample["complete_label"],
            complete_label_per_view=sample["complete_label_per_view"], camera_centers=sample["camera_centers"],
            occlusion=np.asarray(occlusion, np.float32), visible_px=np.asarray(visible_px, np.int64),
            amodal_px=np.asarray(amodal_px, np.int64), scene_index=scene_index, seed=int(m["seed"]),
            slot=int(m["target_slot"]), t=int(m["t"]), model_id=m["target_model_id"],
            is_episode_target=bool(m["is_episode_target"]),
        ))

    def save(self, out_dir: str, config: dict):
        path = os.path.join(out_dir, "samples.npz")
        if os.path.exists(path):
            raise FileExistsError(f"{path} exists; refusing to overwrite")
        if not self.samples:
            raise ValueError("no samples to save")
        os.makedirs(out_dir, exist_ok=True)
        lengths = [len(s["obs_points"]) for s in self.samples]
        arrays = dict(
            obs_points=np.concatenate([s["obs_points"] for s in self.samples]).astype(np.float32),
            obs_rgb=np.concatenate([s["obs_rgb"] for s in self.samples]).astype(np.uint8),
            obs_camera=np.concatenate([s["obs_camera"] for s in self.samples]).astype(np.int8),
            obs_offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
        )
        for k in ARRAY_KEYS_PER_SAMPLE:
            arrays[k] = np.stack([np.asarray(s[k]) for s in self.samples])
        for k in ("scene_depth", "scene_K", "scene_E", "scene_seed", "scene_rgb"):
            if all(k in c for c in self.scenes):
                arrays[k] = np.stack([np.asarray(c[k]) for c in self.scenes])
        np.savez(path, **arrays)
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(dict(config, num_samples=len(self.samples), num_scenes=len(self.scenes)), f, indent=2)
        return path


def load_split(split_dir: str) -> dict:
    with np.load(os.path.join(split_dir, "samples.npz")) as z:
        data = {k: z[k] for k in z.files}
    with open(os.path.join(split_dir, "config.json")) as f:
        data["config"] = json.load(f)
    feats = os.path.join(split_dir, "scene_features.npy")
    if os.path.exists(feats):  # frozen image-encoder features per scene view (scripts/precompute_vision_features.py)
        data["scene_features"] = np.load(feats, mmap_mode="r")
    return data


def subset_split(data: dict, n: int) -> dict:
    """The first n samples of a loaded split (scene arrays are shared, so scene_index stays valid)."""
    total = len(data["obs_offsets"]) - 1
    n = min(n, total)
    out = dict(data)
    end = int(data["obs_offsets"][n])
    for k in ("obs_points", "obs_rgb", "obs_camera"):
        out[k] = data[k][:end]
    out["obs_offsets"] = data["obs_offsets"][:n + 1]
    for k in ARRAY_KEYS_PER_SAMPLE:
        out[k] = data[k][:n]
    out["config"] = dict(data["config"], subset_first_n=n)
    return out


def select_cameras(data: dict, cams: list[int], keep: np.ndarray | None = None) -> dict:
    """Restrict a loaded split to a subset of cameras (indices into config["cameras"]), as if only those
    cameras existed: observed points of other cameras are dropped (stored per camera, see
    `build_completion_sample(per_camera_voxel=True)`), camera indices are renumbered, and the visibility
    label is recomputed from the chosen views (VISIBLE if any chosen view saw the point, else the first chosen
    view's label, as `perception.occlusion.combine_views`). `keep` (bool per sample) selects samples, e.g. the
    samples every compared configuration can see. Scene arrays are subset on their view axis."""
    from smolvla3d.perception.occlusion import combine_views

    cams = list(cams)
    remap = np.full(int(data["obs_camera"].max()) + 1, -1, dtype=np.int16)
    remap[cams] = np.arange(len(cams))
    S = len(data["obs_offsets"]) - 1
    keep = np.ones(S, bool) if keep is None else np.asarray(keep, bool)
    pts, rgb, cam, lengths, idx = [], [], [], [], np.nonzero(keep)[0]
    for s in idx:
        p, c, r = observed(data, s)
        m = np.isin(c, cams)
        pts.append(p[m]); rgb.append(r[m]); cam.append(remap[c[m]].astype(np.int8)); lengths.append(int(m.sum()))
    out = dict(data)
    out["obs_points"], out["obs_rgb"], out["obs_camera"] = np.concatenate(pts), np.concatenate(rgb), np.concatenate(cam)
    out["obs_offsets"] = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    for k in ARRAY_KEYS_PER_SAMPLE:
        out[k] = data[k][idx]
    lpv = data["complete_label_per_view"][idx][:, cams]
    out["complete_label_per_view"] = lpv
    out["complete_label"] = np.stack([combine_views(list(l)) for l in lpv])
    for k in ("camera_centers", "occlusion", "visible_px", "amodal_px"):
        out[k] = data[k][idx][:, cams]
    for k in ("scene_depth", "scene_K", "scene_E", "scene_rgb"):
        if k in data:
            out[k] = data[k][:, cams]
    if "scene_features" in data:
        out["scene_features"] = data["scene_features"][:, cams]
    out["config"] = dict(data["config"], selected_cameras=[data["config"]["cameras"][c] for c in cams],
                         selected_samples=int(len(idx)))
    out["source_index"] = idx
    return out


def observed(data: dict, s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b = data["obs_offsets"][s], data["obs_offsets"][s + 1]
    return data["obs_points"][a:b], data["obs_camera"][a:b], data["obs_rgb"][a:b]


try:
    import torch
    from torch.utils.data import Dataset

    class CompletionDataset(Dataset):
        """Fixed-size tensors for training/evaluation.

        Observed points are resampled to `num_obs` (all points kept when there are
        fewer, padded by repetition; repetition does not change a max-pooled encoder).
        Ground truth is subsampled to `num_gt` points (None = all K, for evaluation).
        `train=False` makes every draw deterministic per sample index.
        """

        def __init__(self, data: dict, num_obs: int = 1024, num_gt: int | None = 2048, train: bool = True,
                     seed: int = 0):
            self.data, self.num_obs, self.num_gt, self.train, self.seed = data, num_obs, num_gt, train, seed
            self.epoch = 0

        def __len__(self):
            return len(self.data["obs_offsets"]) - 1

        def set_epoch(self, epoch: int):
            self.epoch = epoch

        def _rng(self, i):
            return np.random.default_rng([self.seed, i, self.epoch if self.train else 0, int(self.train)])

        def __getitem__(self, i):
            rng = self._rng(i)
            p, cam, _ = observed(self.data, i)
            n = len(p)
            if n >= self.num_obs:
                idx = rng.choice(n, self.num_obs, replace=False)
            else:
                idx = np.concatenate([np.arange(n), rng.choice(n, self.num_obs - n, replace=True)])
            feats, center = make_input(p[idx], cam[idx], self.data["camera_centers"][i])
            gt = self.data["complete_points"][i]
            hidden = self.data["complete_label"][i] != VISIBLE
            if self.num_gt is not None and self.num_gt < len(gt):
                g = rng.choice(len(gt), self.num_gt, replace=False)
                gt, hidden = gt[g], hidden[g]
            return dict(
                feats=torch.from_numpy(feats),
                obs=torch.from_numpy(feats[:, :3].copy()),
                obs_mask=torch.ones(self.num_obs, dtype=torch.bool),
                gt=torch.from_numpy(((gt - center) / UNIT).astype(np.float32)),
                hidden=torch.from_numpy(hidden),
                center=torch.from_numpy(center),
                index=torch.tensor(i),
            )
except ImportError:  # numpy-only consumers (e.g. the dataset builder) don't need torch
    pass
