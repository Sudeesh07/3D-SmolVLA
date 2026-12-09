"""Frozen SmolVLA vision-encoder patch features for the multi-view fusion (docs/METHOD.md §3.2; `smolvla3d-vla` env).

As in 3DVLA, the fusion's token features come from the VLA's own frozen image encoder, so the 3D pathway
reads the same visual representation the policy was pretrained on. This is the only SmolVLA-specific
piece of the fusion pathway.

SmolVLA preprocessing (lerobot 0.6.1): resize-with-pad to 512 x 512, scale to [-1, 1]; the SigLIP vision
transformer (SmolVLM2) has patch 16, so a 512^2 image gives a 32 x 32 grid of 768-d features. A square 256^2
view maps each feature to an 8 x 8 pixel block; average-pooling `pool` x `pool` blocks gives one feature per
(8 * pool) x (8 * pool) patch, i.e. pool = 2 matches the fusion's default 16 x 16 patches (16 x 16 grid).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def smolvla_patch_features(policy, images: torch.Tensor, pool: int = 2) -> torch.Tensor:
    """images (B, V, 3, H, W) in [0, 1] (square) -> (B, V, 768, 32 / pool, 32 / pool), float32."""
    from lerobot.policies.smolvla.modeling_smolvla import resize_with_pad

    B, V, C, H, W = images.shape
    if H != W:
        raise ValueError("square views only (resize-with-pad would shift the patch grid)")
    vm = policy.model.vlm_with_expert.get_vlm_model().vision_model
    w, h = policy.config.resize_imgs_with_padding  # SmolVLA stores (width, height); the helper takes (height, width)
    x = resize_with_pad(images.reshape(B * V, C, H, W).float(), h, w, pad_value=0)
    x = x * 2.0 - 1.0
    feats = vm(pixel_values=x.to(vm.dtype)).last_hidden_state.float()  # (BV, n*n, 768)
    n = int(round(feats.shape[1] ** 0.5))
    feats = feats.view(B * V, n, n, -1).permute(0, 3, 1, 2)  # row-major patch grid
    if pool > 1:
        feats = F.avg_pool2d(feats, pool)
    return feats.reshape(B, V, feats.shape[1], feats.shape[2], feats.shape[3])
