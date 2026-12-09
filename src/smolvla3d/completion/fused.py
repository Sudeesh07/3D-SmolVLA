"""Completion + uncertainty connected to the multi-view fused memory (docs/METHOD.md §3.3-3.4).

Inspired by 3DVLA's coordinate-driven predictor (3D position queries reading a fused multi-view memory),
but predicting explicit *points* supervised by posed meshes instead of latent features:

  1. point features   each observed point of the object gets the fused multi-view feature of its k nearest
                      memory anchors (fusion.model.sample_memory), projected and concatenated to its 7
                      geometric channels (completion.data)
  2. encoder          two-stage PointNet with masked max-pool (as CompletionNet) -> object code g
  3. coarse decoder   MLP(g) -> M coarse points
  4. query refiner    every coarse point is a 3D *position query*: q_j = MLP(Fourier(x_j / u)) + W g.
                      L blocks of [cross-attention to the memory tokens, self-attention among queries, MLP],
                      with 3D RoPE on queries (positions x_j) and keys (memory anchors / other queries), so
                      the query reads the views by *relative* 3D position. Output: a bounded refinement
                      x_j <- x_j + alpha * tanh(W h_j), alpha = 2 cm (as 3DVLA's bounded coordinate
                      refinement), and the query feature h_j
  5. sigma head       softplus(MLP([sg(h_j), sg(W_g g), sg(d(x_j, P_obs)), visibility fractions of x_j]))
                      + sigma_min; visibility = fraction of views that measured / hide / see through x_j
                      (fusion.visibility), so a point hidden from every camera can be less certain

Invariants as CompletionNet: the model only adds points; observed points are never returned modified;
with detach_sigma the uncertainty head sees detached inputs (geometry identical with or without it).
Outputs are in the network frame of completion.data (centred on the observed centroid, unit u = 0.1 m),
so completion.losses applies unchanged; `p_coarse` allows deep supervision of the coarse stage.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from smolvla3d.completion.data import IN_DIM, UNIT
from smolvla3d.completion.losses import completion_losses
from smolvla3d.completion.model import _mlp1d, masked_max
from smolvla3d.fusion.model import cross_view_contrastive, fourier3d, rope3d, sample_memory
from smolvla3d.fusion.visibility import visibility_counts


class _RopeAttention(nn.Module):
    def __init__(self, d_q: int, d_kv: int, d: int, heads: int):
        super().__init__()
        if d % heads or (d // heads) % 6:
            raise ValueError(f"d={d}, heads={heads}: head dim must be divisible by 6")
        self.h, self.dh = heads, d // heads
        self.q, self.k, self.v, self.o = nn.Linear(d_q, d), nn.Linear(d_kv, d), nn.Linear(d_kv, d), nn.Linear(d, d_q)

    def forward(self, x, pos_x, kv, pos_kv, kv_mask):
        B, Nq, _ = x.shape
        Nk = kv.shape[1]
        q = rope3d(self.q(x).view(B, Nq, self.h, self.dh).transpose(1, 2), pos_x)
        k = rope3d(self.k(kv).view(B, Nk, self.h, self.dh).transpose(1, 2), pos_kv)
        v = self.v(kv).view(B, Nk, self.h, self.dh).transpose(1, 2)
        mask = (kv_mask | ~kv_mask.any(1, keepdim=True))[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(out.transpose(1, 2).reshape(B, Nq, -1))


class QueryRefinerBlock(nn.Module):
    def __init__(self, d: int, d_mem: int, heads: int):
        super().__init__()
        self.ln_c, self.ln_m, self.ln_s, self.ln_f = nn.LayerNorm(d), nn.LayerNorm(d_mem), nn.LayerNorm(d), nn.LayerNorm(d)
        self.cross = _RopeAttention(d, d_mem, d, heads)
        self.self_attn = _RopeAttention(d, d, d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, h, pos, mem, mem_pos, mem_mask):
        h = h + self.cross(self.ln_c(h), pos, self.ln_m(mem), mem_pos, mem_mask)
        hs = self.ln_s(h)
        h = h + self.self_attn(hs, pos, hs, pos, torch.ones(h.shape[:2], dtype=torch.bool, device=h.device))
        return h + self.mlp(self.ln_f(h))


class FusedCompletionNet(nn.Module):
    def __init__(self, d_mem: int = 192, num_inferred: int = 1024, global_dim: int = 1024, d_phi: int = 32,
                 d_query: int = 192, refine_layers: int = 2, heads: int = 4, alpha: float = 0.02, k_mem: int = 8,
                 predict_sigma: bool = True, detach_sigma: bool = True, sigma_min: float = 1e-3, num_freqs: int = 6):
        super().__init__()
        self.num_inferred, self.alpha, self.k_mem, self.num_freqs = num_inferred, alpha, k_mem, num_freqs
        self.predict_sigma, self.detach_sigma, self.sigma_min = predict_sigma, detach_sigma, sigma_min
        self.phi = nn.Sequential(nn.LayerNorm(d_mem), nn.Linear(d_mem, d_phi))
        self.enc1 = _mlp1d([IN_DIM + d_phi, 128, 256])
        self.enc2 = _mlp1d([512, 512, global_dim])
        self.decoder = nn.Sequential(nn.Linear(global_dim, 1024), nn.ReLU(inplace=True), nn.Linear(1024, 1024),
                                     nn.ReLU(inplace=True), nn.Linear(1024, num_inferred * 3))
        self.q_pos = nn.Sequential(nn.Linear(3 + 6 * num_freqs, d_query), nn.GELU(), nn.Linear(d_query, d_query))
        self.q_glob = nn.Linear(global_dim, d_query)
        self.blocks = nn.ModuleList(QueryRefinerBlock(d_query, d_mem, heads) for _ in range(refine_layers))
        self.offset = nn.Linear(d_query, 3)
        nn.init.zeros_(self.offset.weight)  # refinement starts at 0: the coarse prediction
        nn.init.zeros_(self.offset.bias)
        if predict_sigma:
            self.sigma_head = nn.Sequential(nn.Linear(2 * d_query + 1 + 3, 256), nn.ReLU(inplace=True),
                                            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Linear(128, 1))

    def forward(self, feats: torch.Tensor, obs: torch.Tensor, obs_mask: torch.Tensor, center: torch.Tensor,
                memory: dict, depth: torch.Tensor | None = None, K: torch.Tensor | None = None,
                T_w2c: torch.Tensor | None = None) -> dict:
        """feats (B, N, 7), obs (B, N, 3) network frame, obs_mask (B, N), center (B, 3) world metres (the
        network-frame origin), memory from MultiViewSpatialFusion; depth / K / T_w2c (all views) enable the
        visibility input of the sigma head (zeros otherwise)."""
        B = feats.shape[0]
        c = center[:, None, :].to(obs.dtype)
        obs_w = obs * UNIT + c
        phi = self.phi(sample_memory(memory, obs_w, k=self.k_mem, point_mask=obs_mask))
        x = torch.cat([feats, phi], dim=-1).transpose(1, 2)
        f = self.enc1(x)
        g1 = masked_max(f, obs_mask)
        g = masked_max(self.enc2(torch.cat([f, g1[:, :, None].expand_as(f)], 1)), obs_mask)
        coarse = self.decoder(g).view(B, self.num_inferred, 3)  # network frame
        coarse_w = coarse * UNIT + c
        pos = coarse_w / UNIT  # RoPE positions in network units, same frame as the memory anchors
        gq = self.q_glob(g)[:, None, :]
        h = self.q_pos(fourier3d(pos, self.num_freqs)) + gq
        mem_pos = memory["anchors"] / UNIT
        for blk in self.blocks:
            h = blk(h, pos, memory["tokens"], mem_pos, memory["valid"])
        p_inf_w = coarse_w + self.alpha * torch.tanh(self.offset(h))
        p_inf = (p_inf_w - c) / UNIT
        out = dict(p_inf=p_inf, p_coarse=coarse, query_features=h)
        if depth is not None:
            vis = visibility_counts(p_inf_w.detach(), depth, K, T_w2c)
            vis_frac, out["jointly_hidden"] = vis["fractions"], vis["jointly_hidden"]
        else:
            vis_frac = torch.zeros(B, self.num_inferred, 3, device=feats.device, dtype=feats.dtype)
        out["visibility"] = vis_frac
        if self.predict_sigma:
            d_obs = torch.cdist(p_inf, obs).masked_fill(~obs_mask[:, None, :], float("inf")).min(-1).values
            inputs = [h, gq.expand(-1, self.num_inferred, -1), d_obs[..., None], vis_frac]
            if self.detach_sigma:
                inputs = [t.detach() for t in inputs]
            out["sigma"] = F.softplus(self.sigma_head(torch.cat(inputs, -1)).squeeze(-1)) + self.sigma_min
            out["dist_to_obs"] = d_obs.detach()
        return out


def fused_completion_losses(out: dict, obs, obs_mask, gt, hidden, memory: dict | None = None, w_hidden: float = 1.0,
                            w_nll: float = 0.1, w_coarse: float = 0.5, w_mv: float = 0.1) -> dict:
    """completion.losses on the refined points (incl. the detached sigma NLL), + deep supervision of the
    coarse points (Chamfer + hidden) + the cross-view contrastive loss on the fused memory (docs/METHOD.md §3.3)."""
    main = completion_losses(obs, obs_mask, out["p_inf"], gt, hidden, out.get("sigma"), w_hidden=w_hidden, w_nll=w_nll)
    coarse = completion_losses(obs, obs_mask, out["p_coarse"], gt, hidden, None, w_hidden=w_hidden)
    total = main["total"] + w_coarse * coarse["total"]
    res = dict(main, coarse=coarse["total"])
    if memory is not None and w_mv > 0:
        res["mv"] = cross_view_contrastive(memory)
        total = total + w_mv * res["mv"]
    res["total"] = total
    return res
