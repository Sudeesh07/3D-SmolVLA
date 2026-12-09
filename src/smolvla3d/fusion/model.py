"""Multi-view spatial fusion encoder (docs/METHOD.md §3.2; backbone-independent, torch only).

Tokens. Every camera's RGB-D image is split into p x p patches (fusion.lift). A patch token is

    x_m = W_patch [rgb, depth / u, valid]_patch  +  W_feat f_m  +  E_view[v_m]  +  E_ray(r_m)  +  E_abs(a_m)

where f_m is an optional external feature map aligned with the patch grid: as in 3DVLA, the frozen
image encoder of the VLA itself (SmolVLA's SigLIP patch features, `vla/vision_features.py`, 768-d,
2x2-pooled to one feature per 16 x 16 patch of a 256^2 view). Either source can be switched off.

with a_m its lifted 3D anchor (world frame, metres), r_m the unit viewing ray, and

    E_abs(a) = LN( W2 GELU( W1 [a/u, sin(2^k pi a/u), cos(2^k pi a/u)]_{k<F} + b1 ) + b2 )

an absolute 3D embedding (Fourier features of the 3DVLA Eq. 1 form). u = 0.1 m is the length unit.

Fusion. L pre-LN Transformer layers of self-attention over the tokens of *all* views jointly. Queries
and keys are rotated by a continuous 3D rotary embedding of the anchors (RoPE3D below), so attention
logits depend on anchor *differences* a_i - a_j: two patches that see the same physical point from
different cameras get the same relative geometry regardless of which camera they came from (explicit
cross-view correspondence), and a global translation of the scene leaves attention unchanged.
Invalid patches (no depth) are masked as keys and return zeros.

Output: the fused memory tokens (B, N, d) with anchors, validity and view ids. Downstream (docs/METHOD.md §6), the
memory is sampled at observed / inferred object points (k-nearest anchors) and FPS-subsampled into
scene tokens for the zero-init injection blocks.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from smolvla3d.fusion.lift import lift_patches

UNIT = 0.1  # metres per network unit (same as completion.data.UNIT)


def fourier3d(x: torch.Tensor, num_freqs: int) -> torch.Tensor:
    """(..., 3) -> (..., 3 + 6 F): [x, sin(2^k pi x), cos(2^k pi x)] for k < F."""
    freqs = (2.0 ** torch.arange(num_freqs, device=x.device, dtype=x.dtype)) * math.pi
    xf = x[..., None] * freqs  # (..., 3, F)
    return torch.cat([x, xf.sin().flatten(-2), xf.cos().flatten(-2)], dim=-1)


class AbsPosEmbed3D(nn.Module):
    def __init__(self, d: int, num_freqs: int = 6):
        super().__init__()
        self.num_freqs = num_freqs
        self.net = nn.Sequential(nn.Linear(3 + 6 * num_freqs, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        return self.net(fourier3d(p / UNIT, self.num_freqs))


def rope3d(x: torch.Tensor, pos: torch.Tensor, base: float = 100.0) -> torch.Tensor:
    """Continuous 3D rotary embedding. x (B, H, N, dh) with dh divisible by 6; pos (B, N, 3) in network
    units. The head dimension is split into three equal blocks, one per axis; block a rotates pairs of
    channels by angles pos_a * base^(-2i/D_a). Then <rope(q, p_i), rope(k, p_j)> depends on p_i - p_j only."""
    B, H, N, dh = x.shape
    if dh % 6:
        raise ValueError(f"head dim {dh} must be divisible by 6 for 3D RoPE")
    da = dh // 3
    inv = base ** (-torch.arange(0, da, 2, device=x.device, dtype=torch.float32) / da)  # (da/2,)
    out = []
    for a in range(3):
        xa = x[..., a * da:(a + 1) * da].float()
        ang = pos[:, None, :, a, None].float() * inv  # (B, 1, N, da/2)
        cos, sin = ang.cos(), ang.sin()
        x1, x2 = xa[..., 0::2], xa[..., 1::2]
        rot = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
        out.append(rot)
    return torch.cat(out, dim=-1).to(x.dtype)


class FusionLayer(nn.Module):
    def __init__(self, d: int, heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        if d % heads or (d // heads) % 6:
            raise ValueError(f"d={d}, heads={heads}: head dim must be an integer divisible by 6")
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, int(mlp_ratio * d)), nn.GELU(), nn.Linear(int(mlp_ratio * d), d))
        self.dropout = dropout

    def forward(self, x: torch.Tensor, pos: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        B, N, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = rope3d(q, pos), rope3d(k, pos)
        # keys; a sample with no valid token attends to everything (its outputs are zeroed below), so no NaNs
        mask = (valid | ~valid.any(dim=1, keepdim=True))[:, None, None, :]
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                              dropout_p=self.dropout if self.training else 0.0)
        x = x + self.out(attn.transpose(1, 2).reshape(B, N, d))
        x = x + self.mlp(self.ln2(x))
        return x * valid[..., None]


class MultiViewSpatialFusion(nn.Module):
    """RGB-D views -> fused, view-consistent 3D token memory."""

    def __init__(self, d: int = 192, layers: int = 4, heads: int = 4, patch: int = 16, max_views: int = 4,
                 num_freqs: int = 6, min_valid: float = 0.5, use_view_embedding: bool = True,
                 feat_dim: int | None = None, use_rgbd_stem: bool = True):
        super().__init__()
        if not use_rgbd_stem and feat_dim is None:
            raise ValueError("need the RGB-D stem, external features (feat_dim), or both")
        self.patch, self.min_valid, self.d = patch, min_valid, d
        # rgb (3) + depth/u + valid
        self.stem = nn.Conv2d(5, d, kernel_size=patch, stride=patch) if use_rgbd_stem else None
        self.feat_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d)) if feat_dim else None
        self.view_emb = nn.Embedding(max_views, d) if use_view_embedding else None
        self.ray_emb = nn.Linear(3, d)
        self.pos_emb = AbsPosEmbed3D(d, num_freqs)
        self.layers = nn.ModuleList(FusionLayer(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor, K: torch.Tensor, T_w2c: torch.Tensor,
                features: torch.Tensor | None = None) -> dict:
        """rgb (B, V, 3, H, W) in [0, 1]; depth (B, V, H, W) metres (0 = invalid); K (B, V, 3, 3);
        T_w2c (B, V, 3|4, 4) OpenCV world -> camera; features (B, V, C, H/p, W/p) optional, aligned
        with the patch grid (required if the model was built with feat_dim)."""
        B, V, _, H, W = rgb.shape
        lifted = lift_patches(depth, K, T_w2c, self.patch, self.min_valid)
        tok = torch.zeros(B, lifted["anchors"].shape[1], self.d, device=rgb.device, dtype=rgb.dtype)
        if self.stem is not None:
            valid_px = (depth > 0).float()
            img = torch.cat([rgb, (depth / UNIT)[:, :, None], valid_px[:, :, None]], dim=2).reshape(B * V, 5, H, W)
            tok = tok + self.stem(img).flatten(2).transpose(1, 2).reshape(B, -1, self.d)  # (B, V*P, d), view-major
        if self.feat_proj is not None:
            if features is None:
                raise ValueError("this fusion model expects external features")
            if features.shape[-2:] != (H // self.patch, W // self.patch):
                raise ValueError(f"feature grid {tuple(features.shape[-2:])} != patch grid {(H // self.patch, W // self.patch)}")
            f = features.flatten(3).transpose(2, 3).reshape(B, -1, features.shape[2])  # view-major, row-major
            tok = tok + self.feat_proj(f.to(tok.dtype))
        anchors, valid = lifted["anchors"], lifted["valid"]
        tok = tok + self.ray_emb(lifted["ray"]) + self.pos_emb(anchors)
        if self.view_emb is not None:
            tok = tok + self.view_emb(lifted["view_id"])
        tok = tok * valid[..., None]
        pos = anchors / UNIT
        for layer in self.layers:
            tok = layer(tok, pos, valid)
        tok = self.norm(tok) * valid[..., None]
        return dict(tokens=tok, anchors=anchors, valid=valid, view_id=lifted["view_id"])


def sample_memory(memory: dict, points: torch.Tensor, k: int = 8, point_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Inverse-distance-weighted features of the k nearest valid memory anchors for each query point.
    points (B, Q, 3) world metres -> (B, Q, d). Used to give object points multi-view context (docs/METHOD.md §6)."""
    tok, anc, valid = memory["tokens"], memory["anchors"], memory["valid"]
    d = torch.cdist(points, anc).masked_fill(~valid[:, None, :], float("inf"))
    k = min(k, anc.shape[1])
    dist, idx = d.topk(k, dim=-1, largest=False)
    w = 1.0 / (dist.clamp(min=1e-3))
    w = torch.where(torch.isfinite(dist), w, torch.zeros_like(w))
    w = w / w.sum(-1, keepdim=True).clamp(min=1e-9)
    feats = torch.gather(tok[:, None].expand(-1, points.shape[1], -1, -1), 2,
                         idx[..., None].expand(-1, -1, -1, tok.shape[-1]))
    out = (w[..., None] * feats).sum(2)
    return out if point_mask is None else out * point_mask[..., None]


def cross_view_contrastive(memory: dict, eps: float = 0.01, temperature: float = 0.07,
                           max_tokens: int = 1024, generator: torch.Generator | None = None) -> torch.Tensor:
    """L_mv (docs/METHOD.md §3.2): InfoNCE that pulls together tokens of *different* views whose anchors lie within
    eps metres (the same physical surface seen twice) against all other-view tokens. Returns 0 when a batch
    has no cross-view pair. Subsamples to max_tokens per sample to bound the O(N^2) cost."""
    tok, anc, valid, view = memory["tokens"], memory["anchors"], memory["valid"], memory["view_id"]
    losses = []
    for b in range(tok.shape[0]):
        idx = valid[b].nonzero().squeeze(-1)
        if len(idx) > max_tokens:
            idx = idx[torch.randperm(len(idx), generator=generator, device=idx.device)[:max_tokens]]
        if len(idx) < 2:
            continue
        z = F.normalize(tok[b, idx].float(), dim=-1)
        a, v = anc[b, idx], view[b, idx]
        other = v[:, None] != v[None, :]
        pos = other & (torch.cdist(a, a) < eps)
        has = pos.any(1)
        if not has.any():
            continue
        logits = (z @ z.t()) / temperature
        logits = logits.masked_fill(~other, float("-inf"))  # negatives: other-view tokens only
        logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        pos_logp = torch.logsumexp(logp.masked_fill(~pos, float("-inf")), dim=1) - torch.log(pos.sum(1).clamp(min=1))
        losses.append(-pos_logp[has].mean())
    return torch.stack(losses).mean() if losses else tok.sum() * 0.0
