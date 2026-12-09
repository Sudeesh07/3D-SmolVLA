"""Does a LoRA + grounding SmolVLA mark the *instructed* object on the first frame? (offline, held-out episodes)

The training log's grounding accuracy averages over every frame, including frames where the gripper is already at the
target. Here only t = 0 frames of held-out episodes are used, and layouts recorded with several targets give an
instruction swap: identical images and state, only the instruction differs.

Per tapped layer, over cameras that see the instructed target:
  own     the highest-scoring token is on the instructed target
  other   it is on another target of the same layout (swap pairs only)
  same    the two instructions of a pair put their highest-scoring token on the same token
Labels come from the simulator's segmentation (evaluation only).
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import h5py
import numpy as np
import torch

from smolvla3d.vla.grounding import GroundingHeads, StateTap, coverage_blocks
from smolvla3d.vla.smolvla_policy import ACTION_KEY, CAMERA_SETS, MASK_CAMERA, load_agent
from smolvla3d.vla.aim import first_frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=str(OUTPUTS / "smolvla/e0_c4_lora_ground_read_b32_s20k"))
    p.add_argument("--checkpoint", default="policy_best")
    p.add_argument("--max-episodes", type=int, default=141)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    torch.manual_seed(0)
    cams = CAMERA_SETS["C4"]
    view_cams = [c for c in cams.values() if c != MASK_CAMERA]
    ckpt = os.path.join(a.run, a.checkpoint)
    agent = load_agent(ckpt, device=a.device)
    policy = agent.policy
    text_model = policy.model.vlm_with_expert.get_vlm_model().text_model
    saved = torch.load(os.path.join(ckpt, "grounding_heads.pt"), map_location="cpu", weights_only=True)
    heads = GroundingHeads(saved["layers"], text_model.config.hidden_size)
    heads.load_state_dict(saved["heads"])
    heads.to(a.device)
    heads.eval()
    tap = StateTap(text_model, saved["layers"])

    idents = json.load(open(os.path.join(a.run, "train_log.json")))["val_episodes"][:a.max_episodes]
    ff = first_frames(idents, cams)
    seg_ids, scene = [], []
    for ident in idents:
        path, name = ident.rsplit(":", 1)
        with h5py.File(path, "r") as f:
            g = f[name]
            seg_ids.append(int(g.attrs["target_seg_id"]))
            scene.append(np.stack([g[f"obs/{c}/segmentation"][0] for c in view_cams]))  # (V, 256, 256)
    n = len(idents)
    raw = ff["raw"]
    raw[ACTION_KEY] = torch.zeros(n, policy.config.chunk_size, 7)
    raw["action_is_pad"] = torch.zeros(n, policy.config.chunk_size, dtype=torch.bool)
    top = {L: [] for L in saved["layers"]}
    with torch.no_grad():
        for s in range(0, n, a.batch):
            sub = {k: (v[s:s + a.batch] if not isinstance(v, list) else v[s:s + a.batch]) for k, v in raw.items()}
            with tap.capture() as states, torch.autocast(a.device.split(":")[0], dtype=torch.bfloat16,
                                                         enabled=a.device.startswith("cuda")):
                policy.forward(agent.pre(sub))
            for L, lg in heads(states, len(view_cams)).items():
                top[L].append(lg.argmax(-1).cpu().numpy())  # (b, V)
            print(f"{min(s + a.batch, n)}/{n}", flush=True)
    top = {L: np.concatenate(v) for L, v in top.items()}

    def cov(i, seg_id):  # (V, 64) coverage of object seg_id in episode i's first frame
        return np.stack([coverage_blocks(scene[i][v][None] == seg_id)[0] for v in range(len(view_cams))]).astype(np.float32)

    own = {i: cov(i, seg_ids[i]) for i in range(n)}
    groups = ff["groups"]
    report = {}
    for L in saved["layers"]:
        t = top[L]
        hit = [own[i][v, t[i, v]] > 0 for i in range(n) for v in range(len(view_cams)) if own[i][v].sum() > 0]
        per_cam = defaultdict(list)
        for i in range(n):
            for v in range(len(view_cams)):
                if own[i][v].sum() > 0:
                    per_cam[view_cams[v]].append(own[i][v, t[i, v]] > 0)
        o_hit, o_other, o_same, pairs = [], [], [], 0
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)
            for i in idx:
                for j in idx:
                    if i == j or seg_ids[i] == seg_ids[j]:
                        continue
                    pairs += 1
                    other = cov(i, seg_ids[j])
                    for v in range(len(view_cams)):
                        if own[i][v].sum() > 0 and other[v].sum() > 0:
                            o_hit.append(own[i][v, t[i, v]] > 0)
                            o_other.append(other[v, t[i, v]] > 0)
                            o_same.append(t[i, v] == t[j, v])
        report[L] = dict(own=float(np.mean(hit)), n_views=len(hit),
                         own_by_camera={c: float(np.mean(x)) for c, x in per_cam.items()},
                         swap_pairs=pairs // 2, swap_views=len(o_hit),
                         swap_own=float(np.mean(o_hit)) if o_hit else None,
                         swap_other=float(np.mean(o_other)) if o_other else None,
                         swap_same_token=float(np.mean(o_same)) if o_same else None)
        print(L, json.dumps(report[L]), flush=True)
    out = os.path.join(a.run, f"grounding_probe_{a.checkpoint}.json")
    json.dump(dict(checkpoint=ckpt, episodes=n, layers=report), open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
