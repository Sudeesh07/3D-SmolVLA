"""SmolVLA on OUAPick: demo data, feature config and the closed-loop policy adapter.

Runs in the `smolvla3d-vla` env. Thin wrapper over LeRobot (backbone-independence: nothing in the
geometry pathway imports this).

Features (plain SmolVLA "E0": RGB + proprioception; the 3D-token arms E1 / E2 / E2U add geometry on top):
    camera set C2 (the E0 pilot): observation.images.camera1 = base_camera, observation.images.camera2 = hand_camera
    camera set C4: observation.images.<cam> for base_camera, left_camera, right_camera, hand_camera
    each (3, 256, 256) RGB, float in [0, 1]; a checkpoint's camera mapping is read back from its config (camera_map)
    observation.state            qpos (9) + tcp_pose (7) = 16, MEAN_STD-normalised with demo stats
    action                       7-D normalised pd_ee_delta_pose (as executed by the expert)
Chunks of `chunk_size` (50) actions per frame; steps past the episode end are padding
(`action_is_pad`), excluded from the loss. Demos are read straight from our HDF5 files (layout v2 or v3),
so no LeRobot dataset conversion (which needs the uninstalled `lerobot[dataset]` extra) is involved.
"""

from __future__ import annotations

import json
import os

import h5py
import numpy as np
import torch

CAMERA_SETS = {
    "C2": {"observation.images.camera1": "base_camera", "observation.images.camera2": "hand_camera"},
    "C4": {f"observation.images.{c}": c for c in ("base_camera", "left_camera", "right_camera", "hand_camera")},
}
MASK_CAMERA = "target_mask"
CAMERA_SETS["C4M"] = {**CAMERA_SETS["C4"], "observation.images.target_mask": MASK_CAMERA}


def target_mask_view(segmentations, target_id):
    """Tile downsampled base, left, right and wrist instance masks into one RGB input."""
    masks = [(seg[..., ::2, ::2] == target_id) for seg in segmentations]
    top = np.concatenate(masks[:2], axis=-1)
    bottom = np.concatenate(masks[2:], axis=-1)
    mask = np.concatenate((top, bottom), axis=-2).astype(np.uint8) * 255
    return np.repeat(mask[..., None], 3, axis=-1)


CAMERAS = CAMERA_SETS["C2"]  # default; the E0 pilot checkpoint uses these keys
STATE_KEY, ACTION_KEY = "observation.state", "action"
STATE_DIM, ACTION_DIM = 16, 7


def state_from(qpos: np.ndarray, tcp_pose: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(qpos, np.float32), np.asarray(tcp_pose, np.float32)], axis=-1)


def augment_state(state: torch.Tensor, noise_std: float = 0.0, dropout: float = 0.0,
                  generator: torch.Generator | None = None) -> torch.Tensor:
    """Training-only regularisation of the *normalised* state (B, D) against the proprioception shortcut: add
    N(0, noise_std^2) per dim, then replace the whole state of a sample with 0 (= the training mean) with
    probability `dropout`. Both 0 returns the input unchanged."""
    if noise_std == 0.0 and dropout == 0.0:
        return state
    out = state
    if noise_std > 0.0:
        out = out + noise_std * torch.randn(out.shape, generator=generator, device=out.device, dtype=out.dtype)
    if dropout > 0.0:
        keep = torch.rand(out.shape[0], generator=generator, device=out.device) >= dropout
        out = out * keep[:, None].to(out.dtype)
    return out


def shift_images(images: torch.Tensor, pad: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Training-only random shift of (B, 3, H, W) images: replicate-pad by `pad` pixels and crop back to H x W at a
    random offset per sample (the random-crop augmentation of DrQ / Diffusion Policy). pad 0 returns the input."""
    if pad == 0:
        return images
    B, _, H, W = images.shape
    padded = torch.nn.functional.pad(images, (pad,) * 4, mode="replicate")
    dx, dy = torch.randint(0, 2 * pad + 1, (2, B), generator=generator).tolist()
    return torch.stack([padded[i, :, dy[i]:dy[i] + H, dx[i]:dx[i] + W] for i in range(B)])


ORACLE_FILE = "oracle_waypoint.json"  # in a policy directory: the policy takes the expert's grasp as extra state
ORACLE_DIM = 5


def oracle_waypoint(grasp_position, grasp_closing, tcp_position) -> np.ndarray:
    """The expert's planned grasp as extra policy input (..., 5), appended to the *normalised* state: offset from the
    TCP to the grasp point / 0.1 m (one unit = one full-scale action step) and cos / sin of twice the closing-axis
    yaw (u and -u are the same grasp)."""
    g, c, p = (np.asarray(x, np.float32) for x in (grasp_position, grasp_closing, tcp_position))
    yaw = np.arctan2(c[..., 1], c[..., 0])
    return np.concatenate([(g - p) / 0.1, np.stack([np.cos(2 * yaw), np.sin(2 * yaw)], -1)], -1).astype(np.float32)


class DemoFrames:
    """All frames of one or more demo files in RAM (uint8 images), indexable by global frame id.

    Images are written into preallocated arrays (a first pass reads only episode lengths), so peak memory is the
    size of the images once: frames x cameras x 196 KB (C4 on the 648 v3 demos: ~33 GB)."""

    def __init__(self, paths: list[str], max_episodes: int | None = None, cameras: dict | None = None,
                 coverage: bool = False):
        """coverage: also load the target's coverage of each image token block (vla.grounding labels), (N, V, 64)."""
        self.cameras = dict(cameras or CAMERAS)
        index = []  # (path, episode name, T, labelled frame indices or None)
        for path in paths:
            with h5py.File(path, "r") as f:
                for name in sorted(k for k in f.keys() if k.startswith("ep_")):
                    if max_episodes is not None and len(index) >= max_episodes:
                        break
                    g = f[name]
                    # DAgger rollouts (scripts/dagger_rollouts.py): only frames with an expert label are used, and
                    # each frame's target is its own expert chunk (labels/action_chunks), not the executed actions
                    ts = np.flatnonzero(g["labels/labeled"][:]) if "labels" in g else None
                    if ts is not None and len(ts) == 0:
                        continue
                    index.append((path, name, int(g["actions"].shape[0]), ts))
        N = sum(T if ts is None else len(ts) for _, _, T, ts in index)
        if N == 0:
            raise ValueError(f"no demo frames in {paths}")
        with h5py.File(index[0][0], "r") as f:
            shape = f[index[0][1]][f"obs/{next(iter(self.cameras.values()))}/rgb"].shape[1:]
        self.images = {k: np.empty((N,) + tuple(shape), np.uint8) for k in self.cameras}
        self.state = np.empty((N, STATE_DIM), np.float32)
        cov_cams = [c for c in self.cameras.values() if c != MASK_CAMERA]
        self.coverage = np.zeros((N, len(cov_cams), 64), np.float16) if coverage else None
        self.actions_per_ep, self.tasks, self.ep_names = [], [], []
        # per labelled episode: (action chunks (n, C, 7), chunk lengths (n,)) of its used frames, else None
        self.chunks_per_ep = []
        self.ep_of, self.t_of = np.empty(N, np.int64), np.empty(N, np.int64)
        self.row_of = np.empty(N, np.int64)  # position of a frame among its episode's used frames
        self.ep_len = np.array([T for _, _, T, _ in index])
        pos, open_path, f = 0, None, None
        layout_seeds = []
        try:
            for e, (path, name, T, ts) in enumerate(index):
                if path != open_path:
                    if f is not None:
                        f.close()
                    f, open_path = h5py.File(path, "r"), path
                g = f[name]
                n = T if ts is None else len(ts)
                frames = np.s_[:T] if ts is None else ts
                for key, cam in self.cameras.items():
                    if cam == MASK_CAMERA:
                        masks = [g[f"obs/{c}/segmentation"][frames] for c in CAMERA_SETS["C4"].values()]
                        self.images[key][pos:pos + n] = target_mask_view(masks, int(g.attrs["target_seg_id"]))
                        continue
                    if f"obs/{cam}/rgb" not in g:
                        raise KeyError(f"{path}:{name} has no {cam} images (camera set needs {list(self.cameras.values())})")
                    if ts is None:
                        g[f"obs/{cam}/rgb"].read_direct(self.images[key], np.s_[:T], np.s_[pos:pos + T])
                    else:
                        self.images[key][pos:pos + n] = g[f"obs/{cam}/rgb"][ts]
                self.state[pos:pos + n] = state_from(g["obs/qpos"][frames], g["obs/tcp_pose"][frames])
                if coverage:
                    from smolvla3d.vla.grounding import coverage_blocks

                    tid = int(g.attrs["target_seg_id"])
                    for v, cam in enumerate(cov_cams):
                        self.coverage[pos:pos + n, v] = coverage_blocks(g[f"obs/{cam}/segmentation"][frames] == tid)
                if ts is None:
                    self.actions_per_ep.append(g["actions"][:].astype(np.float32))
                    self.chunks_per_ep.append(None)
                    self.t_of[pos:pos + n] = np.arange(T)
                else:
                    chunks = g["labels/action_chunks"][ts].astype(np.float32)
                    self.actions_per_ep.append(chunks[:, 0])  # first label per used frame (normalisation stats)
                    self.chunks_per_ep.append((chunks, g["labels/chunk_len"][ts].astype(np.int64)))
                    self.t_of[pos:pos + n] = ts
                self.tasks.append(str(g.attrs["instruction"]))
                self.ep_of[pos:pos + n], self.row_of[pos:pos + n] = e, np.arange(n)
                self.ep_names.append(f"{path}:{name}")
                layout_seeds.append(int(g.attrs["seed"]) if "seed" in g.attrs else -1 - e)
                pos += n
        finally:
            if f is not None:
                f.close()
        # episodes of the same layout (several targets of one seed) form one group, numbered in order of first
        # appearance; with one episode per seed this is simply arange(num_episodes)
        firsts = {}
        self.group_of_ep = np.array([firsts.setdefault(s, len(firsts)) for s in layout_seeds], np.int64)

    def __len__(self):
        return len(self.state)

    @property
    def num_episodes(self):
        return len(self.ep_len)

    def stats(self) -> dict:
        acts = np.concatenate(self.actions_per_ep)
        out = {}
        for key, x in ((STATE_KEY, self.state), (ACTION_KEY, acts)):
            out[key] = dict(mean=torch.tensor(x.mean(0)), std=torch.tensor(np.maximum(x.std(0), 1e-3)),
                            min=torch.tensor(x.min(0)), max=torch.tensor(x.max(0)))
        return out

    def sample(self, idx: np.ndarray, chunk: int) -> dict:
        """Raw (unnormalised) batch for frame ids `idx`."""
        B = len(idx)
        act = np.zeros((B, chunk, ACTION_DIM), np.float32)
        pad = np.ones((B, chunk), bool)
        for j, i in enumerate(idx):
            e, t = self.ep_of[i], self.t_of[i]
            labelled = self.chunks_per_ep[e] if self.chunks_per_ep else None
            if labelled is None:
                a = self.actions_per_ep[e][t: t + chunk]
            else:  # DAgger frame: the expert's own chunk from this state
                r = self.row_of[i]
                a = labelled[0][r, : min(int(labelled[1][r]), chunk)]
            act[j, : len(a)] = a
            pad[j, : len(a)] = False
        batch = {k: torch.from_numpy(self.images[k][idx]).permute(0, 3, 1, 2).float() / 255.0 for k in self.cameras}
        batch[STATE_KEY] = torch.from_numpy(self.state[idx])
        batch[ACTION_KEY] = torch.from_numpy(act)
        batch["action_is_pad"] = torch.from_numpy(pad)
        batch["task"] = [self.tasks[self.ep_of[i]] for i in idx]
        return batch


def camera_map(config) -> dict:
    """Image feature key -> env camera name for a SmolVLA config (C2 pilot keys or observation.images.<cam>)."""
    out = {}
    for key, feat in config.input_features.items():
        if not key.startswith("observation.images."):
            continue
        out[key] = CAMERA_SETS["C2"].get(key, key[len("observation.images."):])
    return out


def make_config(model_id: str = "lerobot/smolvla_base", cameras: dict | None = None, **overrides):
    """smolvla_base's config with OUAPick features (the chosen camera set, 16-D state, 7-D action)."""
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    cfg = SmolVLAConfig.from_pretrained(model_id)
    cfg.input_features = {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)) for k in (cameras or CAMERAS)}
    cfg.input_features[STATE_KEY] = PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,))
    cfg.output_features = {ACTION_KEY: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))}
    cfg.empty_cameras = 0
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


class SmolVLAAgent:
    """`smolvla3d.eval.rollout.Policy` for a fine-tuned SmolVLA checkpoint (env obs_mode='rgb').

    Executes `n_action_steps` actions of each predicted chunk (receding horizon via LeRobot's
    action queue)."""

    def __init__(self, policy, preprocess, postprocess, device="cuda", name="smolvla_e0", cameras: dict | None = None):
        self.policy, self.pre, self.post, self.device, self.name = policy, preprocess, postprocess, device, name
        self.cameras = dict(cameras or camera_map(policy.config))
        self.task = ""

    def reset(self, env, seed: int) -> None:
        self.policy.reset()
        self.task = env.unwrapped.instructions[0]
        if MASK_CAMERA in self.cameras.values():
            self.mask_id = int(env.unwrapped.target_segmentation_ids()[0])

    def policy_images(self, obs):
        sd = obs["sensor_data"]
        images = {}
        for key, cam in self.cameras.items():
            if cam == MASK_CAMERA:
                rgb = target_mask_view([sd[c]["segmentation"][..., 0] for c in CAMERA_SETS["C4"].values()],
                                       self.mask_id)
            else:
                rgb = sd[cam]["rgb"]
            images[key] = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255)[None]
        return images

    @torch.no_grad()
    def act(self, obs) -> np.ndarray:
        batch = self.policy_images(obs)
        batch[STATE_KEY] = torch.from_numpy(state_from(obs["agent"]["qpos"], obs["extra"]["tcp_pose"]))[None]
        batch["task"] = [self.task]
        batch = self.pre(batch)
        extra = self.extra_state(obs)
        if extra is not None:
            batch[STATE_KEY] = torch.cat([batch[STATE_KEY], extra.to(batch[STATE_KEY])], dim=-1)
        action = self.policy.select_action(batch)
        action = self.post(action)
        return action[0].float().cpu().numpy()

    def extra_state(self, obs) -> torch.Tensor | None:
        """(1, k) values appended to the normalised state; None for E0."""
        return None


class OracleWaypointAgent(SmolVLAAgent):
    """E0 trained with the expert's grasp as extra state (train_smolvla.py --oracle-waypoint): a diagnostic upper
    bound for "can the action expert reach a target it is handed". At reset the scripted picker plans the grasp
    exactly as when the demos were recorded (same seed and expert options); every step oracle_waypoint() of it is
    appended to the normalised state."""

    def __init__(self, *args, expert_options: dict | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.expert_options = dict(expert_options or {})
        self.grasp = None

    def reset(self, env, seed: int) -> None:
        from smolvla3d.experts.scripted_picker import ScriptedPicker

        super().reset(env, seed)
        grasp = ScriptedPicker(env, seed=seed, **self.expert_options).plan()
        if grasp is None:  # no feasible grasp (the expert fails these layouts too): the target's centre, closing along x
            self.grasp = (env.unwrapped.target_pose()[0, :3].cpu().numpy(), np.array([1.0, 0.0, 0.0]))
        else:
            self.grasp = (grasp.tcp_position, grasp.closing)

    def extra_state(self, obs) -> torch.Tensor:
        return torch.from_numpy(oracle_waypoint(*self.grasp, obs["extra"]["tcp_pose"][:3]))[None]


def load_agent(checkpoint_dir: str, device: str = "cuda", n_action_steps: int | None = None) -> SmolVLAAgent:
    """Load a policy saved by scripts/train_smolvla.py (<out-dir>/policy) with its processors."""
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(checkpoint_dir).to(device).eval()
    from smolvla3d.vla.lora import LORA_FILE, load_adapters

    if os.path.exists(os.path.join(checkpoint_dir, LORA_FILE)):  # trained with --lora-rank: re-apply the adapters
        load_adapters(policy.model.vlm_with_expert.get_vlm_model().text_model,
                      torch.load(os.path.join(checkpoint_dir, LORA_FILE), map_location=device, weights_only=True))
    if n_action_steps is not None:
        policy.config.n_action_steps = n_action_steps
    pre, post = make_pre_post_processors(policy.config, checkpoint_dir,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    if os.path.exists(os.path.join(checkpoint_dir, "geometry.pt")):  # 3D arm (E1 / E2 / E2U)
        from smolvla3d.vla.geometry_smolvla import SmolVLAGeometryAgent, load_geometry

        pipeline, injector = load_geometry(policy, checkpoint_dir, device=device)
        return SmolVLAGeometryAgent(policy, pre, post, pipeline, injector, device=device)
    if os.path.exists(os.path.join(checkpoint_dir, ORACLE_FILE)):
        with open(os.path.join(checkpoint_dir, ORACLE_FILE)) as f:
            meta = json.load(f)
        return OracleWaypointAgent(policy, pre, post, device=device, expert_options=meta["expert_options"])
    return SmolVLAAgent(policy, pre, post, device=device)
