"""Multi-view spatial fusion (docs/METHOD.md §3.2): patch lifting, 3D RoPE, masking, view consistency."""

import unittest

import numpy as np
import torch

from smolvla3d.fusion.lift import lift_patches
from smolvla3d.fusion.model import MultiViewSpatialFusion, rope3d, sample_memory
from smolvla3d.perception.geometry import backproject


def look_at_w2c(eye, target):
    """OpenCV world->camera (3, 4) for a camera at eye looking at target (z forward, y down)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return np.hstack([R, (-R @ eye)[:, None]])


K = np.array([[60.0, 0, 32], [0, 60.0, 32], [0, 0, 1]])


def plane_depth(E, H=64, W=64, z_plane=0.0):
    """Depth (metres) of the horizontal plane z = z_plane seen by camera E."""
    R, t = E[:, :3], E[:, 3]
    eye = -R.T @ t
    v, u = np.mgrid[0:H, 0:W]
    dirs = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    dw = dirs @ R  # world direction (unnormalised, camera z = 1)
    s = (z_plane - eye[2]) / dw[..., 2]
    return np.where(s > 0, s, 0.0)  # z-depth equals s because the camera-frame direction has z = 1


class TestLift(unittest.TestCase):
    def test_constant_depth_patch_matches_backproject(self):
        E = look_at_w2c([0.0, -0.5, 0.5], [0, 0, 0])
        depth = np.full((64, 64), 0.6)
        out = lift_patches(torch.tensor(depth)[None, None].float(), torch.tensor(K)[None, None].float(),
                           torch.tensor(E)[None, None].float(), patch=16)
        self.assertEqual(tuple(out["anchors"].shape), (1, 16, 3))
        self.assertTrue(out["valid"].all())
        # anchor = a measured point of the patch: camera depth 0.6 and projecting inside patch (row 1, col 2)
        a = out["anchors"][0, 1 * 4 + 2].numpy().astype(float)
        pc = E[:, :3] @ a + E[:, 3]
        self.assertAlmostEqual(pc[2], 0.6, places=5)
        col, row = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
        self.assertTrue(32 <= col < 48 and 16 <= row < 32, (col, row))
        self.assertAlmostEqual(col % 1, 0.5, places=3)  # a pixel centre
        p_world, _ = backproject((depth * 1000).astype(np.int32), K, E)
        self.assertLess(np.linalg.norm(p_world - a, axis=1).min(), 1e-5)  # equals backproject of that pixel

    def test_invalid_patch_masked(self):
        depth = torch.full((1, 1, 32, 32), 0.5)
        depth[..., :16, :16] = 0
        depth[..., 16:, :16][..., :4, :] = 0  # 25 % invalid: still valid at min_valid 0.5
        E = torch.tensor(look_at_w2c([0, 0, 1.0], [0, 0.01, 0]))[None, None].float()
        out = lift_patches(depth, torch.tensor(K)[None, None].float(), E, patch=16)
        self.assertEqual(out["valid"][0].tolist(), [False, True, True, True])
        self.assertTrue(torch.all(out["anchors"][0, 0] == 0))

    def test_two_views_of_same_plane_agree(self):
        """Patches from two cameras lie on the same physical plane z = 0 (cross-view consistency)."""
        Es = [look_at_w2c([0.4, 0.0, 0.5], [0, 0, 0]), look_at_w2c([-0.3, 0.3, 0.6], [0, 0, 0])]
        depth = np.stack([plane_depth(E) for E in Es])
        out = lift_patches(torch.tensor(depth)[None].float(), torch.tensor(np.stack([K, K]))[None].float(),
                           torch.tensor(np.stack(Es))[None].float(), patch=8)
        a = out["anchors"][0][out["valid"][0]]
        self.assertGreater(len(a), 50)
        # anchors are measured surface points, so they lie on the plane (float32 precision)
        self.assertLess(float(a[:, 2].abs().max()), 1e-5)
        self.assertEqual(set(out["view_id"][0].tolist()), {0, 1})


class TestRope3D(unittest.TestCase):
    def test_relative_position_property(self):
        torch.manual_seed(0)
        q, k = torch.randn(1, 2, 5, 12), torch.randn(1, 2, 5, 12)
        pos = torch.randn(1, 5, 3)
        shift = torch.tensor([0.7, -1.3, 2.1])
        s1 = rope3d(q, pos) @ rope3d(k, pos).transpose(-1, -2)
        s2 = rope3d(q, pos + shift) @ rope3d(k, pos + shift).transpose(-1, -2)
        torch.testing.assert_close(s1, s2, atol=1e-4, rtol=1e-4)
        # but not invariant to changing one relative offset
        pos2 = pos.clone()
        pos2[0, 0] += 1.0
        s3 = rope3d(q, pos2) @ rope3d(k, pos2).transpose(-1, -2)
        self.assertGreater(float((s3 - s1).abs().max()), 1e-2)

    def test_norm_preserved(self):
        x = torch.randn(2, 3, 7, 18)
        torch.testing.assert_close(rope3d(x, torch.randn(2, 7, 3)).norm(dim=-1), x.norm(dim=-1), atol=1e-4, rtol=1e-4)


class TestFusionModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.Es = [look_at_w2c([0.4, 0.0, 0.5], [0, 0, 0]), look_at_w2c([-0.3, 0.3, 0.6], [0, 0, 0])]
        depth = torch.tensor(np.stack([plane_depth(E) for E in self.Es])).float()[None]
        self.inputs = dict(rgb=torch.rand(1, 2, 3, 64, 64), depth=depth,
                           K=torch.tensor(np.stack([K, K])).float()[None],
                           T_w2c=torch.tensor(np.stack(self.Es)).float()[None])
        self.model = MultiViewSpatialFusion(d=48, layers=2, heads=2, patch=16, max_views=4).eval()

    def test_shapes_finite_and_grad(self):
        out = self.model(**self.inputs)
        self.assertEqual(tuple(out["tokens"].shape), (1, 32, 48))
        self.assertTrue(torch.isfinite(out["tokens"]).all())
        out["tokens"].sum().backward()
        self.assertIsNotNone(self.model.stem.weight.grad)

    def test_invalid_tokens_do_not_influence_valid_ones(self):
        inp = {k: v.clone() for k, v in self.inputs.items()}
        inp["depth"][0, 1, :16, :16] = 0  # one patch of view 1 loses its depth -> invalid token
        out1 = self.model(**inp)
        inp["rgb"][0, 1, :, :16, :16] = torch.rand(3, 16, 16)  # change only that invalid patch's pixels
        out2 = self.model(**inp)
        v = out1["valid"][0]
        self.assertFalse(bool(v[16]))
        torch.testing.assert_close(out1["tokens"][0][v], out2["tokens"][0][v])
        self.assertTrue(torch.all(out1["tokens"][0][~v] == 0))

    def test_no_depth_anywhere_gives_zeros_not_nan(self):
        inp = {k: v.clone() for k, v in self.inputs.items()}
        inp["depth"].zero_()
        out = self.model(**inp)
        self.assertTrue(torch.all(out["tokens"] == 0))

    def test_view_order_equivariance_without_view_embedding(self):
        m = MultiViewSpatialFusion(d=48, layers=2, heads=2, patch=16, use_view_embedding=False).eval()
        out = m(**self.inputs)
        swapped = {k: v.flip(1) for k, v in self.inputs.items()}
        out_s = m(**swapped)
        torch.testing.assert_close(out_s["tokens"][0, :16], out["tokens"][0, 16:], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(out_s["tokens"][0, 16:], out["tokens"][0, :16], atol=1e-5, rtol=1e-4)

    def test_sample_memory(self):
        out = self.model(**self.inputs)
        pts = out["anchors"][:, out["valid"][0]][:, :3]
        feats = sample_memory(out, pts, k=1)
        torch.testing.assert_close(feats[0], out["tokens"][0][out["valid"][0]][:3])


if __name__ == "__main__":
    unittest.main()
