"""Lift image patches to 3D (torch, batched; METHOD.md §3.2).

Each camera image is cut into non-overlapping p x p patches. A patch gets one 3D anchor: the measured 3D
point of its *median-depth valid pixel*, back-projected with the same convention as
`perception.geometry.backproject` (pixel (r, c) has centre (c + 0.5, r + 0.5)), then mapped to the world
frame. Being a real surface sample, the anchor lies on the observed surface (exactly, for a planar patch)
and, like the median, is robust at depth discontinuities where a patch straddles foreground and background.
A patch is valid when at least `min_valid` of its pixels have depth; invalid patches keep a zero anchor
and are masked everywhere downstream.

Shapes: depth (B, V, H, W) metres (0 = invalid); K (B, V, 3, 3); T_w2c (B, V, 3, 4) or (B, V, 4, 4) OpenCV
world -> camera. Returns anchors (B, V*P, 3), valid (B, V*P), view_id (B, V*P), ray (B, V*P, 3) unit
world-frame viewing direction, pix (B, V*P, 2) patch-centre pixel (col, row).
"""

from __future__ import annotations

import torch


def patch_grid(H: int, W: int, p: int, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Patch-centre pixel coordinates (u = col, v = row), each (H//p * W//p,), row-major."""
    if H % p or W % p:
        raise ValueError(f"image {H}x{W} not divisible by patch {p}")
    v, u = torch.meshgrid(torch.arange(H // p, device=device), torch.arange(W // p, device=device), indexing="ij")
    return (u.reshape(-1) * p + p / 2.0).float(), (v.reshape(-1) * p + p / 2.0).float()


def lift_patches(depth: torch.Tensor, K: torch.Tensor, T_w2c: torch.Tensor, patch: int = 16,
                 min_valid: float = 0.5) -> dict:
    B, V, H, W = depth.shape
    p = patch
    d = depth.reshape(B, V, H // p, p, W // p, p).permute(0, 1, 2, 4, 3, 5).reshape(B, V, -1, p * p)
    valid_px = d > 0
    frac = valid_px.float().mean(-1)
    # median of valid depths: invalid pixels are pushed to +inf, then the lower median of the valid ones
    n_valid = valid_px.sum(-1)
    d_sorted, order = torch.where(valid_px, d, torch.full_like(d, float("inf"))).sort(dim=-1)
    idx = ((n_valid - 1).clamp(min=0) // 2)[..., None]
    z = d_sorted.gather(-1, idx).squeeze(-1)
    valid = (frac >= min_valid) & (n_valid > 0)
    z = torch.where(valid, z, torch.zeros_like(z))

    u, v = patch_grid(H, W, p, depth.device)  # pixel centre of the patch (already +p/2)
    fx, fy = K[..., 0, 0, None], K[..., 1, 1, None]
    cx, cy = K[..., 0, 2, None], K[..., 1, 2, None]
    # anchor = the measured 3D point of the median-depth pixel (a real surface sample, robust at edges)
    k = order.gather(-1, idx).squeeze(-1)  # in-patch pixel index (row-major within the patch)
    um = u - p / 2.0 + (k % p).float() + 0.5
    vm = v - p / 2.0 + torch.div(k, p, rounding_mode="floor").float() + 0.5
    x = (um - cx) / fx * z
    y = (vm - cy) / fy * z
    p_cam = torch.stack([x, y, z], dim=-1)  # (B, V, P, 3)
    R, t = T_w2c[..., :3, :3], T_w2c[..., :3, 3]
    p_world = torch.einsum("bvij,bvpj->bvpi", R.transpose(-1, -2), p_cam - t[:, :, None, :])
    centre = -torch.einsum("bvij,bvj->bvi", R.transpose(-1, -2), t)  # camera centre, world
    dirs_cam = torch.stack([(u - cx) / fx, (v - cy) / fy, torch.ones_like(u - cx)], dim=-1)
    ray = torch.einsum("bvij,bvpj->bvpi", R.transpose(-1, -2), dirs_cam)
    ray = ray / ray.norm(dim=-1, keepdim=True)
    p_world = torch.where(valid[..., None], p_world, torch.zeros_like(p_world))
    P = p_world.shape[2]
    view_id = torch.arange(V, device=depth.device)[None, :, None].expand(B, V, P)
    return dict(anchors=p_world.reshape(B, V * P, 3), valid=valid.reshape(B, V * P),
                view_id=view_id.reshape(B, V * P), ray=ray.reshape(B, V * P, 3),
                pix=torch.stack([u, v], -1)[None, None].expand(B, V, P, 2).reshape(B, V * P, 2),
                camera_centre=centre)
