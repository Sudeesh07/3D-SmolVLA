"""End-to-end 3D pathway for the policy: RGB-D views -> 3D points -> multi-view fusion -> completion + calibrated
uncertainty -> geometry tokens (backbone-independent; torch + numpy).

Two halves, used identically in training and closed-loop rollout:

  `target_observation` (numpy, CPU; data-loader workers or the rollout agent)
      the referenced object's observed points: each camera's depth pixels inside the object's instance mask
      (oracle mask) are back-projected to world points, thinned per camera on a 3 mm voxel grid and resampled to
      `num_obs` points, then normalised exactly as the completion training data (completion.data.make_input).

  `GeometryPipeline` (torch, GPU)
      frozen:    MultiViewSpatialFusion + FusedCompletionNet from a scripts/train_completion_mv.py checkpoint
                 (--model fused), and the isotonic confidence map c = P(d <= tau | sigma) from
                 scripts/fit_confidence.py;
      trainable: GeometryTokenizer (64 scene tokens + observed / inferred object tokens).
      Arms: e1  scene + observed tokens;
            e2  + inferred tokens (confidence feature fixed to 1);
            e2u + calibrated confidence as a token feature, log-confidence attention bias and the global gate.
      Returns the GeometryContext for the zero-init injection blocks (vla.injection) plus diagnostics.

Objects with fewer than `min_obs_points` observed points (e.g. fully hidden) get no observed / inferred tokens
(masked); the injection blocks' null token keeps the update finite.
"""

from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn as nn

from smolvla3d.completion.data import UNIT, make_input
from smolvla3d.perception.geometry import backproject, voxel_downsample

FUSION_CAMERAS = ("base_camera", "left_camera", "right_camera", "hand_camera")  # view order of completion v1
ARMS = ("e1", "e2", "e2u")


def target_observation(depth_mm: np.ndarray, seg: np.ndarray, K: np.ndarray, E: np.ndarray, target_id: int,
                       num_obs: int = 1024, voxel: float = 0.003, rng: np.random.Generator | None = None) -> dict:
    """depth_mm (V, H, W) int, seg (V, H, W), K (V, 3, 3), E (V, 3, 4) OpenCV world->camera, all views in the order
    the completion model was trained with. Returns feats (num_obs, 7) f32, obs_world (num_obs, 3) f32,
    center (3,) f32, n_points (before resampling), valid (bool)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    pts, cams, centers = [], [], []
    for v in range(len(depth_mm)):
        Kv, Ev = np.asarray(K[v], np.float64), np.asarray(E[v], np.float64)
        centers.append(-Ev[:, :3].T @ Ev[:, 3])
        p, _ = backproject(depth_mm[v], Kv, Ev, mask=np.asarray(seg[v]) == target_id)
        if len(p) and voxel > 0:
            p = p[voxel_downsample(p, voxel)]  # per camera, as build_completion_sample(per_camera_voxel=True)
        pts.append(p)
        cams.append(np.full(len(p), v, np.int64))
    p, cam = np.concatenate(pts), np.concatenate(cams)
    n = len(p)
    if n == 0:
        z = np.zeros((num_obs, 3), np.float32)
        return dict(feats=np.zeros((num_obs, 7), np.float32), obs_world=z, center=np.zeros(3, np.float32),
                    n_points=0, valid=False)
    if n >= num_obs:
        idx = rng.choice(n, num_obs, replace=False)
    else:
        idx = np.concatenate([np.arange(n), rng.choice(n, num_obs - n, replace=True)])
    feats, center = make_input(p[idx], cam[idx], np.stack(centers))
    return dict(feats=feats, obs_world=p[idx].astype(np.float32), center=center.astype(np.float32), n_points=n,
                valid=True)


def stack_observations(obs: list[dict], device) -> dict:
    out = {k: torch.from_numpy(np.stack([o[k] for o in obs])).to(device) for k in ("feats", "obs_world", "center")}
    out["n_points"] = torch.tensor([o["n_points"] for o in obs], device=device)
    return out


def torch_interp(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """np.interp for increasing xp (clamped at the ends)."""
    i = torch.searchsorted(xp, x.contiguous()).clamp(1, len(xp) - 1)
    x0, x1, y0, y1 = xp[i - 1], xp[i], fp[i - 1], fp[i]
    w = ((x - x0) / (x1 - x0).clamp(min=1e-12)).clamp(0, 1)
    return y0 + w * (y1 - y0)


class TorchConfidence(nn.Module):
    """uncertainty.isotonic.ConfidenceCalibrator (sigma in metres -> c in [0, 1]) as a torch module."""

    def __init__(self, calibrator: dict):
        super().__init__()
        m = calibrator["mapping"]
        x, y = np.asarray(m["x"], np.float64), np.asarray(m["y"], np.float64)
        self.increasing = bool(m["increasing"])
        if not self.increasing:  # stored as IsotonicMap: interp(-x, -x[::-1], y[::-1])
            x, y = -x[::-1], y[::-1]
        self.register_buffer("xp", torch.tensor(x.copy(), dtype=torch.float32))
        self.register_buffer("fp", torch.tensor(y.copy(), dtype=torch.float32))
        self.tau = float(calibrator["tau"])

    def forward(self, sigma_m: torch.Tensor) -> torch.Tensor:
        x = sigma_m.float() if self.increasing else -sigma_m.float()
        return torch_interp(x, self.xp, self.fp).clamp(0.0, 1.0)


class GeometryPipeline(nn.Module):
    def __init__(self, completion_ckpt: str, calibrator_path: str | None, arm: str, d_geo: int = 128,
                 min_obs_points: int = 32, waypoint: bool = False):
        super().__init__()
        from smolvla3d.completion.fused import FusedCompletionNet
        from smolvla3d.fusion.model import MultiViewSpatialFusion
        from smolvla3d.fusion.tokens import GeometryTokenizer

        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
        ck = torch.load(completion_ckpt, map_location="cpu", weights_only=False)
        a = ck["args"]
        if a["model"] != "fused" or tuple(a["cameras"]) != FUSION_CAMERAS:
            raise ValueError(f"need a fused completion checkpoint on {FUSION_CAMERAS}, got {a['model']} {a['cameras']}")
        self.arm, self.min_obs_points, self.num_obs = arm, min_obs_points, int(a["num_obs"])
        self.uses_vit = a["features"] in ("vit", "both")
        self.fusion = MultiViewSpatialFusion(max_views=len(FUSION_CAMERAS), feat_dim=768 if self.uses_vit else None,
                                             use_rgbd_stem=a["features"] in ("stem", "both"))
        self.completion = FusedCompletionNet(num_inferred=int(a["num_inferred"]))
        state = ck["model"]
        self.fusion.load_state_dict({k[len("fusion."):]: v for k, v in state.items() if k.startswith("fusion.")})
        self.completion.load_state_dict({k[len("net."):]: v for k, v in state.items() if k.startswith("net.")})
        for m in (self.fusion, self.completion):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
        self.confidence = None
        if arm == "e2u":
            if calibrator_path is None:
                raise ValueError("arm e2u needs a confidence calibrator (scripts/fit_confidence.py)")
            self.confidence = TorchConfidence(json.load(open(calibrator_path)))
        self.tokenizer = GeometryTokenizer(d_geo=d_geo)
        if waypoint:
            self.tokenizer.waypoint_head = nn.Sequential(nn.Linear(2 * d_geo, d_geo), nn.GELU(), nn.Linear(d_geo, 5))
            nn.init.zeros_(self.tokenizer.waypoint_head[-1].weight)
            nn.init.zeros_(self.tokenizer.waypoint_head[-1].bias)
        self.d_geo = d_geo
        self.meta = dict(waypoint=waypoint, arm=arm, completion_ckpt=completion_ckpt, calibrator=calibrator_path, d_geo=d_geo,
                         min_obs_points=min_obs_points, tau=self.confidence.tau if self.confidence else None)

    def train(self, mode: bool = True):
        super().train(mode)
        self.fusion.eval()  # frozen perception stays in eval mode
        self.completion.eval()
        return self

    def trainable_parameters(self):
        return [p for p in self.tokenizer.parameters() if p.requires_grad]

    @torch.no_grad()
    def perceive(self, rgb, depth_m, K, T_w2c, vit, obs: dict) -> dict:
        """Frozen part. rgb (B, V, 3, H, W) [0, 1]; depth_m (B, V, H, W); K (B, V, 3, 3); T_w2c (B, V, 3, 4);
        vit (B, V, 768, 16, 16) or None; obs from stack_observations."""
        with torch.autocast("cuda", enabled=False):
            mem = self.fusion(rgb.float(), depth_m.float(), K.float(), T_w2c.float(),
                              features=vit.float() if self.uses_vit else None)
            ok = obs["n_points"] >= self.min_obs_points
            out = dict(memory=mem, obs_ok=ok)
            if self.arm == "e1":
                return out
            # objects without enough points run on their (zero) placeholder input, which keeps every value finite;
            # their inferred tokens are masked below
            full = torch.ones(ok.shape[0], self.num_obs, dtype=torch.bool, device=ok.device)
            c = self.completion(obs["feats"].float(), obs["feats"][..., :3].float(), full, obs["center"].float(), mem,
                                depth_m.float(), K.float(), T_w2c.float())
            out["inf_world"] = c["p_inf"] * UNIT + obs["center"][:, None, :].float()
            out["sigma_m"] = c["sigma"] * UNIT
            out["confidence"] = (self.confidence(out["sigma_m"]) if self.confidence is not None
                                 else torch.ones_like(out["sigma_m"]))
            out["inf_ok"] = ok[:, None].expand(-1, out["inf_world"].shape[1])
            return out

    def forward(self, rgb, depth_m, K, T_w2c, vit, obs: dict, ee_pos: torch.Tensor):
        """-> (GeometryContext, diagnostics dict). Gradients reach the tokenizer only."""
        from smolvla3d.fusion.tokens import ROLE_MANIP

        p = self.perceive(rgb, depth_m, K, T_w2c, vit, obs)
        ok = p["obs_ok"]
        B = ok.shape[0]
        obj = dict(role=torch.full((B,), ROLE_MANIP, dtype=torch.long, device=ok.device),
                   obs=obs["obs_world"].float(), obs_mask=ok[:, None].expand(-1, self.num_obs).clone())
        if self.arm != "e1":
            obj.update(inf=p["inf_world"], inf_mask=p["inf_ok"].clone(), confidence=p["confidence"])
        with torch.autocast("cuda", enabled=False):
            tok = self.tokenizer(p["memory"], ee_pos.float(), [obj])
            ctx = self.tokenizer.to_context(tok, uncertainty_aware=self.arm == "e2u")
        diag = dict(obs_ok=ok)
        if self.meta["waypoint"]:
            from smolvla3d.fusion.tokens import PROV_OBS, PROV_INF

            streams = []
            for provenance in (PROV_OBS, PROV_INF):
                weight = (tok["key_mask"] & (tok["provenance"] == provenance)).float()
                weight = weight * tok["confidence"]
                # Divide by valid count so uniformly low confidence attenuates this stream.
                count = (tok["key_mask"] & (tok["provenance"] == provenance)).sum(1, keepdim=True)
                streams.append((tok["tokens"] * weight[..., None]).sum(1) / count.clamp_min(1))
            delta = self.tokenizer.waypoint_head(torch.cat(streams, dim=-1))
            center_offset = (obs["obs_world"].mean(1) - ee_pos) / 0.1
            diag["waypoint"] = torch.cat([center_offset + delta[:, :3], delta[:, 3:]], -1) * ok[:, None]
        if self.arm != "e1":
            diag.update(sigma_m=p["sigma_m"], confidence=p["confidence"])
        return ctx, diag
