"""Fusion connected to the model (docs/METHOD.md §3.2-3.4, §6): visibility counts, fused completion, cross-view loss,
geometry tokenizer and the end-to-end path into the zero-init injection block. Synthetic data, torch only."""

import unittest

import numpy as np
import torch

from smolvla3d.completion.data import UNIT
from smolvla3d.completion.fused import FusedCompletionNet, fused_completion_losses
from smolvla3d.fusion.model import MultiViewSpatialFusion, cross_view_contrastive
from smolvla3d.fusion.tokens import PROV_INF, PROV_OBS, PROV_SCENE, GeometryTokenizer, farthest_point_sample
from smolvla3d.fusion.visibility import visibility_counts
from smolvla3d.vla.injection import GeometryCrossAttentionBlock
from tests.test_fusion import K, look_at_w2c, plane_depth


def scene(B=2, views=((0.4, 0.0, 0.5), (-0.3, 0.3, 0.6))):
    Es = [look_at_w2c(e, [0, 0, 0]) for e in views]
    depth = torch.tensor(np.stack([plane_depth(E) for E in Es])).float()
    return dict(rgb=torch.rand(B, len(Es), 3, 64, 64), depth=depth[None].expand(B, -1, -1, -1).clone(),
                K=torch.tensor(np.stack([K] * len(Es))).float()[None].expand(B, -1, -1, -1).clone(),
                T_w2c=torch.tensor(np.stack(Es)).float()[None].expand(B, -1, -1, -1).clone())


def object_batch(B=2, N=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    centre = torch.tensor([[0.0, 0.0, 0.03]]).expand(B, 3).clone()
    obs_w = centre[:, None] + (torch.rand(B, N, 3, generator=g) - 0.5) * 0.06
    obs = (obs_w - centre[:, None]) / UNIT
    feats = torch.cat([obs, torch.nn.functional.normalize(torch.randn(B, N, 3, generator=g), dim=-1),
                       obs[..., 2:3]], -1)
    gt = (torch.rand(B, 256, 3, generator=g) - 0.5) * 0.08 / UNIT
    hidden = torch.rand(B, 256, generator=g) > 0.5
    return feats, obs, torch.ones(B, N, dtype=torch.bool), centre, gt, hidden, obs_w


class TestVisibility(unittest.TestCase):
    def test_surface_hidden_free(self):
        s = scene(B=1)
        pts = torch.tensor([[[0.02, 0.01, 0.0], [0.02, 0.01, -0.05], [0.02, 0.01, 0.05]]])
        vis = visibility_counts(pts, s["depth"], s["K"], s["T_w2c"], tol=0.005)
        # on the plane: measured by both views; below: hidden in both; above: seen through by both
        torch.testing.assert_close(vis["fractions"][0], torch.tensor([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]))
        self.assertEqual(vis["jointly_hidden"][0].tolist(), [False, True, False])


class TestFusedCompletion(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.fusion = MultiViewSpatialFusion(d=48, layers=1, heads=2, patch=16)
        self.net = FusedCompletionNet(d_mem=48, num_inferred=64, global_dim=128, d_query=48, refine_layers=1, heads=2)
        self.s = scene()
        self.feats, self.obs, self.mask, self.centre, self.gt, self.hidden, _ = object_batch()

    def run_all(self):
        mem = self.fusion(**self.s)
        out = self.net(self.feats, self.obs, self.mask, self.centre, mem, self.s["depth"], self.s["K"], self.s["T_w2c"])
        return mem, out

    def test_shapes_and_zero_init_refinement(self):
        mem, out = self.run_all()
        self.assertEqual(tuple(out["p_inf"].shape), (2, 64, 3))
        torch.testing.assert_close(out["p_inf"], out["p_coarse"], atol=1e-5, rtol=0)  # offset head starts at 0
        self.assertTrue(torch.all(out["sigma"] > 0))
        self.assertEqual(tuple(out["visibility"].shape), (2, 64, 3))

    def test_sigma_is_detached_from_geometry(self):
        mem, out = self.run_all()
        out["sigma"].sum().backward()
        self.assertTrue(all(p.grad is None or p.grad.abs().max() == 0 for p in self.net.decoder.parameters()))
        self.assertTrue(all(p.grad is None or p.grad.abs().max() == 0 for p in self.fusion.parameters()))
        self.assertGreater(float(self.net.sigma_head[0].weight.grad.abs().max()), 0)

    def test_completion_loss_trains_fusion(self):
        mem, out = self.run_all()
        loss = fused_completion_losses(out, self.obs, self.mask, self.gt, self.hidden, memory=mem)
        self.assertTrue(torch.isfinite(loss["total"]))
        for k in ("cd", "hidden", "nll", "coarse", "mv"):
            self.assertIn(k, loss)
        loss["total"].backward()
        self.assertGreater(float(self.fusion.stem.weight.grad.abs().max()), 0)  # geometry gradients reach the fusion
        self.assertGreater(float(self.net.offset.weight.grad.abs().max()), 0)

    def test_cross_view_contrastive(self):
        mem = self.fusion(**self.s)
        l2 = cross_view_contrastive(mem, eps=0.1)  # 16 coarse patches per view: nearest cross-view anchors ~cm apart
        self.assertTrue(torch.isfinite(l2) and l2 > 0)
        one_view = {k: v[:, :1] for k, v in self.s.items()}
        self.assertEqual(float(cross_view_contrastive(self.fusion(**one_view))), 0.0)


class TestTokenizer(unittest.TestCase):
    def test_fps(self):
        pts = torch.tensor([[[0.0, 0, 0], [0.001, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [5.0, 5, 5]]])
        mask = torch.tensor([[True, True, True, True, False]])
        idx, valid = farthest_point_sample(pts, mask, 3)
        self.assertEqual(sorted(idx[0].tolist()), [0, 2, 3])  # spread out, never the masked point
        self.assertTrue(valid.all())
        idx, valid = farthest_point_sample(pts, mask, 6)
        self.assertEqual(valid[0].tolist(), [True] * 4 + [False] * 2)

    def test_tokens_and_context(self):
        torch.manual_seed(0)
        fusion = MultiViewSpatialFusion(d=48, layers=1, heads=2, patch=16)
        tok = GeometryTokenizer(d_geo=32, d_mem=48, scene_tokens=8, object_tokens=4, k=8)
        s = scene()
        mem = fusion(**s)
        _, _, mask, _, _, _, obs_w = object_batch()
        B = 2
        inf = obs_w + 0.01
        conf = torch.rand(B, inf.shape[1])
        objects = [dict(role=torch.tensor([1, 1]), obs=obs_w, obs_mask=mask, inf=inf, confidence=conf,
                        relevance=torch.rand(B, inf.shape[1])),
                   dict(role=torch.tensor([2, 2]), obs=obs_w + 0.05, obs_mask=mask)]  # reference object, no completion
        out = tok(mem, torch.zeros(B, 3), objects)
        self.assertEqual(tuple(out["tokens"].shape), (B, 8 + 4 + 4 + 4, 32))
        self.assertEqual(out["provenance"][0].tolist(), [PROV_SCENE] * 8 + [PROV_OBS] * 4 + [PROV_INF] * 4 + [PROV_OBS] * 4)
        self.assertTrue(out["key_mask"].all())
        inf_c = out["confidence"][out["is_inferred"]]
        self.assertTrue(torch.all((inf_c >= 0) & (inf_c <= 1)))
        self.assertTrue(torch.all(out["confidence"][~out["is_inferred"]] == 1))
        ctx4 = tok.to_context(out, uncertainty_aware=True)
        torch.testing.assert_close(ctx4.key_bias[out["is_inferred"]], torch.log(inf_c.clamp(min=1e-4)))
        self.assertTrue(torch.all(ctx4.key_bias[~out["is_inferred"]] == 0))
        self.assertTrue(torch.all((ctx4.gate > 0) & (ctx4.gate < 1)))
        ctx = tok.to_context(out, uncertainty_aware=False)
        self.assertIsNone(ctx.key_bias)
        self.assertIsNone(ctx.gate)


class TestEndToEnd(unittest.TestCase):
    def test_fusion_completion_tokens_injection(self):
        torch.manual_seed(0)
        fusion = MultiViewSpatialFusion(d=48, layers=1, heads=2, patch=16)
        net = FusedCompletionNet(d_mem=48, num_inferred=32, global_dim=64, d_query=48, refine_layers=1, heads=2)
        tok = GeometryTokenizer(d_geo=32, d_mem=48, scene_tokens=8, object_tokens=4, k=8)
        block = GeometryCrossAttentionBlock(d_model=24, d_geo=32, num_heads=2)
        s = scene()
        feats, obs, mask, centre, _, _, obs_w = object_batch(N=48)
        mem = fusion(**s)
        out = net(feats, obs, mask, centre, mem, s["depth"], s["K"], s["T_w2c"])
        p_inf_w = out["p_inf"] * UNIT + centre[:, None]
        conf = torch.exp(-out["sigma"] / 0.005)  # stand-in for the calibrated P(d <= tau)
        t = tok(mem, torch.zeros(2, 3), [dict(role=torch.tensor([1, 1]), obs=obs_w, obs_mask=mask, inf=p_inf_w, confidence=conf)])
        ctx = tok.to_context(t, uncertainty_aware=True)
        h = torch.randn(2, 5, 24)
        delta = block(h, ctx.tokens, key_bias=ctx.key_bias, key_mask=ctx.key_mask, gate=ctx.gate)
        self.assertTrue(torch.all(delta == 0))  # zero-init: the policy is unchanged at initialisation
        torch.nn.init.normal_(block.zero_out.weight, std=0.02)
        delta = block(h, ctx.tokens, key_bias=ctx.key_bias, key_mask=ctx.key_mask, gate=ctx.gate)
        delta.pow(2).mean().backward()
        self.assertGreater(float(fusion.stem.weight.grad.abs().max()), 0)  # policy gradients reach the fusion
        self.assertGreater(float(tok.local.net[0].weight.grad.abs().max()), 0)


if __name__ == "__main__":
    unittest.main()
