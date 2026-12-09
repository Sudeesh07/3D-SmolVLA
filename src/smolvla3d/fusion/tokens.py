"""Geometry tokens for the policy (docs/METHOD.md §6; backbone-independent, torch only).

Inspired by 3DVLA's spatially-conditioned geometry aggregation, but keeping measured and inferred
geometry as separate, provenance-tagged tokens:

  scene tokens     G_s memory tokens of the multi-view fusion, farthest-point sampled over valid anchors
  observed tokens  per referenced object, G_o FPS centres over its observed points; a mini-PointNet over the
                   k same-stream neighbours (offsets / u + fused memory features at the neighbours)
  inferred tokens  the same over the completion's inferred points, + MLP(mean calibrated confidence)
                   + MLP(mean interaction relevance) of the group

Every token adds E_prov[scene | obs | inf] + E_role[context | manipulated | reference] + PE(anchor - p_ee), an
end-effector-relative Fourier encoding (3DVLA §3.4.1). Output feeds vla.injection: tokens (B, G, d_geo),
is_inferred, confidence (1 for non-inferred), key_mask; `to_context` builds the GeometryContext, with the
log-confidence attention bias + global gate for arm E2U, or neither for arms E1 and E2.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from smolvla3d.fusion.model import UNIT, fourier3d, sample_memory
from smolvla3d.vla.injection import GeometryContext, GlobalConfidenceGate, log_confidence_bias

PROV_SCENE, PROV_OBS, PROV_INF = 0, 1, 2
ROLE_CONTEXT, ROLE_MANIP, ROLE_REF = 0, 1, 2


def farthest_point_sample(points: torch.Tensor, mask: torch.Tensor, G: int) -> tuple[torch.Tensor, torch.Tensor]:
    """points (B, N, 3), mask (B, N) -> indices (B, G), valid (B, G). Deterministic: starts from the first valid
    point. If a sample has fewer than G valid points, the extra slots repeat a valid index and are marked invalid."""
    B, N, _ = points.shape
    idx = torch.zeros(B, G, dtype=torch.long, device=points.device)
    n_valid = mask.sum(1)
    first = torch.where(mask.any(1), mask.float().argmax(1), torch.zeros_like(n_valid))
    dist = torch.full((B, N), float("inf"), device=points.device)
    dist = dist.masked_fill(~mask, -1.0)
    cur = first
    for g in range(G):
        idx[:, g] = cur
        d = (points - points[torch.arange(B), cur][:, None, :]).norm(dim=-1)
        dist = torch.where(mask, torch.minimum(dist, d), dist)
        cur = dist.argmax(1)
    valid = torch.arange(G, device=points.device)[None, :] < n_valid[:, None]
    return idx, valid


class _LocalEncoder(nn.Module):
    def __init__(self, d_in: int, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, x, mask):  # x (B, G, k, d_in), mask (B, G, k)
        f = self.net(x).masked_fill(~mask[..., None], float("-inf")).max(2).values
        return torch.where(torch.isfinite(f), f, torch.zeros_like(f))


class GeometryTokenizer(nn.Module):
    def __init__(self, d_geo: int = 128, d_mem: int = 192, scene_tokens: int = 64, object_tokens: int = 32,
                 k: int = 16, num_freqs: int = 6, d_phi: int = 32):
        super().__init__()
        self.G_s, self.G_o, self.k, self.num_freqs = scene_tokens, object_tokens, k, num_freqs
        self.scene_proj = nn.Sequential(nn.LayerNorm(d_mem), nn.Linear(d_mem, d_geo))
        self.phi = nn.Sequential(nn.LayerNorm(d_mem), nn.Linear(d_mem, d_phi))
        self.local = _LocalEncoder(3 + d_phi, d_geo)
        self.prov = nn.Embedding(3, d_geo)
        self.role = nn.Embedding(3, d_geo)
        self.pe = nn.Sequential(nn.Linear(3 + 6 * num_freqs, d_geo), nn.GELU(), nn.Linear(d_geo, d_geo))
        self.conf = nn.Sequential(nn.Linear(1, d_geo), nn.GELU(), nn.Linear(d_geo, d_geo))
        self.rel = nn.Sequential(nn.Linear(1, d_geo), nn.GELU(), nn.Linear(d_geo, d_geo))
        self.out_norm = nn.LayerNorm(d_geo)
        self.gate = GlobalConfidenceGate()

    def _pe(self, p, ee):
        return self.pe(fourier3d((p - ee[:, None, :]) / UNIT, self.num_freqs))

    def _object_tokens(self, pts, mask, memory, ee, extra=None):
        """pts (B, N, 3) world, mask (B, N); extra: dict of per-point scalars to average per group."""
        B = pts.shape[0]
        idx, valid = farthest_point_sample(pts, mask, self.G_o)
        centres = torch.gather(pts, 1, idx[..., None].expand(-1, -1, 3))
        d = torch.cdist(centres, pts).masked_fill(~mask[:, None, :], float("inf"))
        k = min(self.k, pts.shape[1])
        dist, nn_idx = d.topk(k, dim=-1, largest=False)
        nb_mask = torch.isfinite(dist) & valid[..., None]
        nb = torch.gather(pts[:, None].expand(-1, self.G_o, -1, -1), 2, nn_idx[..., None].expand(-1, -1, -1, 3))
        phi = self.phi(sample_memory(memory, nb.reshape(B, -1, 3), k=4)).view(B, self.G_o, k, -1)
        tok = self.local(torch.cat([(nb - centres[:, :, None]) / UNIT, phi], -1), nb_mask)
        means = {}
        for name, val in (extra or {}).items():
            v = torch.gather(val[:, None].expand(-1, self.G_o, -1), 2, nn_idx)
            w = nb_mask.float()
            means[name] = (v * w).sum(-1) / w.sum(-1).clamp(min=1)
        return tok, centres, valid, means

    def forward(self, memory: dict, ee_pos: torch.Tensor, objects: list[dict]) -> dict:
        """memory: MultiViewSpatialFusion output. ee_pos (B, 3) world. objects: list of dicts (one per referenced
        object slot) with keys role (B,) long, obs (B, N, 3) world, obs_mask (B, N), and optionally inf (B, M, 3),
        inf_mask (B, M), confidence (B, M) calibrated in [0, 1], relevance (B, M) in [0, 1]."""
        B = ee_pos.shape[0]
        toks, prov, conf, mask = [], [], [], []
        # scene tokens
        s_idx, s_valid = farthest_point_sample(memory["anchors"], memory["valid"], self.G_s)
        s_tok = torch.gather(memory["tokens"], 1, s_idx[..., None].expand(-1, -1, memory["tokens"].shape[-1]))
        s_anc = torch.gather(memory["anchors"], 1, s_idx[..., None].expand(-1, -1, 3))
        t = self.scene_proj(s_tok) + self.prov.weight[PROV_SCENE] + self.role.weight[ROLE_CONTEXT] + self._pe(s_anc, ee_pos)
        toks.append(t); prov.append(torch.full((B, self.G_s), PROV_SCENE, device=ee_pos.device))
        conf.append(torch.ones(B, self.G_s, device=ee_pos.device)); mask.append(s_valid)
        for obj in objects:
            role = self.role(obj["role"])[:, None, :]
            tok, centres, valid, _ = self._object_tokens(obj["obs"], obj["obs_mask"], memory, ee_pos)
            toks.append(tok + self.prov.weight[PROV_OBS] + role + self._pe(centres, ee_pos))
            prov.append(torch.full((B, self.G_o), PROV_OBS, device=ee_pos.device))
            conf.append(torch.ones(B, self.G_o, device=ee_pos.device)); mask.append(valid)
            if obj.get("inf") is not None:
                M = obj["inf"].shape[1]
                extra = dict(confidence=obj.get("confidence", torch.ones(B, M, device=ee_pos.device)),
                             relevance=obj.get("relevance", torch.zeros(B, M, device=ee_pos.device)))
                tok, centres, valid, means = self._object_tokens(obj["inf"], obj.get("inf_mask", torch.ones(B, M, dtype=torch.bool, device=ee_pos.device)),
                                                                 memory, ee_pos, extra)
                tok = (tok + self.prov.weight[PROV_INF] + role + self._pe(centres, ee_pos)
                       + self.conf(means["confidence"][..., None]) + self.rel(means["relevance"][..., None]))
                toks.append(tok)
                prov.append(torch.full((B, self.G_o), PROV_INF, device=ee_pos.device))
                conf.append(means["confidence"]); mask.append(valid)
        tokens = self.out_norm(torch.cat(toks, 1))
        key_mask = torch.cat(mask, 1)
        return dict(tokens=tokens * key_mask[..., None], provenance=torch.cat(prov, 1),
                    is_inferred=torch.cat(prov, 1) == PROV_INF, confidence=torch.cat(conf, 1), key_mask=key_mask)

    def to_context(self, tok: dict, uncertainty_aware: bool) -> GeometryContext:
        """E2U: log-confidence key bias + global gate; E1 / E2: plain attention (no bias, no gate)."""
        if not uncertainty_aware:
            return GeometryContext(tokens=tok["tokens"], key_mask=tok["key_mask"])
        bias = log_confidence_bias(tok["confidence"], tok["is_inferred"])
        gate = self.gate(tok["confidence"], tok["is_inferred"], tok["key_mask"])
        return GeometryContext(tokens=tok["tokens"], key_bias=bias, key_mask=tok["key_mask"], gate=gate)
