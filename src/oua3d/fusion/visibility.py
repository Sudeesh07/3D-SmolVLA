"""Per-point multi-view visibility counts (torch, batched; docs/METHOD.md §3.2 and §3.4).

Torch counterpart of `perception.occlusion.freespace_labels` / `combine_freespace` for use inside the
network: every query point is projected into every view and compared with the measured depth at its
pixel (centre pixel, no neighbourhood test):

    surface  |z - D| <= tol        the view measured this point
    hidden   z > D + tol           behind the measured surface: unobservable from this view
    free     z < D - tol           the view saw through this point (contradiction)
    (out of view / invalid depth: none of the three)

Returns per point the fractions over views [surface, hidden, free] (B, Q, 3) and a "jointly hidden" flag
(hidden in at least one view, measured and seen-through in none).
"""

from __future__ import annotations

import torch


def visibility_counts(points: torch.Tensor, depth: torch.Tensor, K: torch.Tensor, T_w2c: torch.Tensor,
                      tol: float = 0.005) -> dict:
    """points (B, Q, 3) world metres; depth (B, V, H, W) metres (0 = invalid); K (B, V, 3, 3); T_w2c (B, V, 3|4, 4)."""
    B, V, H, W = depth.shape
    R, t = T_w2c[..., :3, :3], T_w2c[..., :3, 3]
    pc = torch.einsum("bvij,bqj->bvqi", R, points) + t[:, :, None, :]  # (B, V, Q, 3)
    z = pc[..., 2]
    zs = z.clamp(min=1e-6)
    col = K[..., 0, 0, None] * pc[..., 0] / zs + K[..., 0, 2, None]
    row = K[..., 1, 1, None] * pc[..., 1] / zs + K[..., 1, 2, None]
    c, r = col.floor().long(), row.floor().long()
    inside = (z > 0) & (c >= 0) & (c < W) & (r >= 0) & (r < H)
    flat = (r.clamp(0, H - 1) * W + c.clamp(0, W - 1))
    d = torch.gather(depth.reshape(B, V, H * W), 2, flat)
    known = inside & (d > 0)
    surf = known & ((z - d).abs() <= tol)
    hid = known & (z > d + tol)
    free = known & (z < d - tol)
    frac = torch.stack([surf, hid, free], -1).float().mean(1)  # (B, Q, 3) over views
    jointly_hidden = hid.any(1) & ~surf.any(1) & ~free.any(1)
    return dict(fractions=frac, jointly_hidden=jointly_hidden, surface=surf, hidden=hid, free=free)
