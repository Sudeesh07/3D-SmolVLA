"""Offline aim check for SmolVLA checkpoints: does the first predicted chunk head for the instructed object?

On the first frame of held-out episodes (the expert's own state, so drift plays no part), with one fixed
flow-matching noise sample shared by every frame, the commanded x / y displacement of the first HORIZON actions
(each clipped to the controller's [-1, 1], times 0.1 m) is compared with

  * the expert's commanded displacement over the same steps (err_m: median distance; the checkpoint criterion),
  * the offset from the TCP to the expert's grasp point (corr_x / corr_y: Pearson correlation over episodes),
  * itself on other instructions of the same layout (swap_pred_m vs swap_expert_m: median distance between the
    predictions for two targets of one scene; same images and state, only the instruction differs).

Flow-matching validation loss can fall while all three stay at chance: E0 on the mixed_v1 demos reached its lowest
validation loss with corr 0.08 / 0.00 and swap 7.6 cm (expert 37 cm).

A frame's prediction depends slightly on its batch: instructions are padded to the longest in the batch, which moved
one E0 prediction by 2 mm (of 20 cm) against predicting it alone. Compare numbers computed with the same batching.
"""

from __future__ import annotations

import json

import h5py
import numpy as np
import torch

from smolvla3d.vla.smolvla_policy import ACTION_KEY, CAMERA_SETS, MASK_CAMERA, STATE_KEY, state_from, target_mask_view

HORIZON = 20  # steps of the chunk summed (the expert's approach to the pre-grasp takes ~15-20 steps)
NOISE_SEED = 11


def commanded_xy(actions: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    """(B, T, 7) unnormalised pd_ee_delta_pose actions -> (B, 2) commanded x / y displacement (m) of the first steps."""
    return np.clip(actions[:, :horizon, :2], -1.0, 1.0).sum(1) * 0.1


@torch.no_grad()
def predict_chunks(policy, pre, post, raw: dict, extra: torch.Tensor | None = None) -> np.ndarray:
    """Unnormalised (B, chunk, 7) action chunks for a raw batch (images, state, task), all with the same noise."""
    batch = pre(raw)
    state = batch[STATE_KEY]
    if extra is not None:
        batch[STATE_KEY] = torch.cat([state, extra.to(state)], dim=-1)
    cfg = policy.config
    noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=torch.Generator().manual_seed(NOISE_SEED))
    noise = noise.expand(len(raw["task"]), -1, -1).to(state.device)
    with torch.autocast(state.device.type, dtype=torch.bfloat16, enabled=state.device.type == "cuda"):
        chunk = policy.predict_action_chunk(batch, noise=noise)
    B, T, D = chunk.shape
    return post(chunk.reshape(B * T, D)).reshape(B, T, -1).float().cpu().numpy()


def aim_report(pred_xy: np.ndarray, expert_xy: np.ndarray, goal_xy: np.ndarray, groups: np.ndarray) -> dict:
    err = np.linalg.norm(pred_xy - expert_xy, axis=1)
    corr = [float(np.corrcoef(pred_xy[:, k], goal_xy[:, k])[0, 1]) for k in range(2)]
    swap_pred, swap_expert = [], []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                swap_pred.append(np.linalg.norm(pred_xy[idx[i]] - pred_xy[idx[j]]))
                swap_expert.append(np.linalg.norm(expert_xy[idx[i]] - expert_xy[idx[j]]))
    return dict(n=int(len(err)), err_m=float(np.median(err)), mean_err_m=float(err.mean()), corr_x=corr[0],
                corr_y=corr[1], swap_pairs=len(swap_pred),
                swap_pred_m=float(np.median(swap_pred)) if swap_pred else None,
                swap_expert_m=float(np.median(swap_expert)) if swap_expert else None)


def first_frames(identifiers: list[str], cameras: dict) -> dict:
    """t = 0 inputs and references of demo episodes ('<path>:<episode>'): raw policy batch, expert actions
    (n, HORIZON, 7), grasp tcp position and closing axis (n, 3), layout group per episode (n,)."""
    raw = {k: [] for k in cameras}
    state, tasks, actions, grasp, closing, seeds = [], [], [], [], [], []
    for ident in identifiers:
        path, name = ident.rsplit(":", 1)
        with h5py.File(path, "r") as f:
            g = f[name]
            for key, cam in cameras.items():
                if cam == MASK_CAMERA:
                    masks = [g[f"obs/{c}/segmentation"][:1] for c in CAMERA_SETS["C4"].values()]
                    raw[key].append(target_mask_view(masks, int(g.attrs["target_seg_id"]))[0])
                else:
                    raw[key].append(g[f"obs/{cam}/rgb"][0])
            state.append(state_from(g["obs/qpos"][0], g["obs/tcp_pose"][0]))
            tasks.append(str(g.attrs["instruction"]))
            actions.append(g["actions"][:HORIZON].astype(np.float32))
            grasp.append(json.loads(g.attrs["grasp_tcp_position"]))
            closing.append(json.loads(g.attrs["grasp_closing"]))
            seeds.append(int(g.attrs["seed"]))
    batch = {k: torch.from_numpy(np.stack(v)).permute(0, 3, 1, 2).float() / 255.0 for k, v in raw.items()}
    batch[STATE_KEY] = torch.from_numpy(np.stack(state))
    batch["task"] = tasks
    _, groups = np.unique(seeds, return_inverse=True)
    return dict(raw=batch, expert=np.stack(actions), grasp=np.array(grasp, np.float32),
                closing=np.array(closing, np.float32), groups=groups)


def subset(raw: dict, sl: slice) -> dict:
    return {k: v[sl] for k, v in raw.items() if k != ACTION_KEY}
