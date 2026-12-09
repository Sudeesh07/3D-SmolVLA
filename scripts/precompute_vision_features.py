"""Precompute frozen SmolVLA (SigLIP) patch features for every scene view of a completion split (`smolvla3d-vla` env).

The fusion's image features come from the VLA's frozen image encoder (docs/METHOD.md §3.2). They never change during
training, so they are computed once per scene view and stored next to the split as scene_features.npy:
(num_scenes, V, 768, 16, 16) float16, in the split's camera order. `completion.data.load_split` attaches them.

    HF_HOME=$SMOLVLA3D_ROOT/hf_cache PYTHONPATH=src python \
        scripts/precompute_vision_features.py --split-dir $SMOLVLA3D_ROOT/data/completion/v1/train
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from smolvla3d.vla.vision_features import smolvla_patch_features


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--model-id", default="lerobot/smolvla_base")
    ap.add_argument("--batch-scenes", type=int, default=8)
    ap.add_argument("--pool", type=int, default=2)
    a = ap.parse_args()
    out = os.path.join(a.split_dir, "scene_features.npy")
    if os.path.exists(out):
        raise FileExistsError(out)
    from lerobot.policies.smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(a.model_id).cuda().eval()
    with np.load(os.path.join(a.split_dir, "samples.npz")) as z:
        rgb = z["scene_rgb"]  # (S, V, H, W, 3) uint8
    t0 = time.time()
    feats = []
    for i in range(0, len(rgb), a.batch_scenes):
        x = torch.from_numpy(rgb[i:i + a.batch_scenes]).cuda().permute(0, 1, 4, 2, 3).float().div(255)
        feats.append(smolvla_patch_features(policy, x, pool=a.pool).half().cpu().numpy())
    feats = np.concatenate(feats)
    np.save(out, feats)
    with open(os.path.join(a.split_dir, "scene_features.json"), "w") as f:
        json.dump(dict(model_id=a.model_id, pool=a.pool, shape=list(feats.shape), dtype="float16",
                       seconds=round(time.time() - t0, 1)), f, indent=2)
    print(out, feats.shape, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
