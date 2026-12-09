"""Fused / self / clutter occlusion and relevance weights (2026-11-13), and the near-target layout sampler.

Synthetic cameras and depth images (pure numpy), so these run on CPU in both envs."""

import unittest

import numpy as np

from smolvla3d.envs.layout import Footprint, rectangle_corners, rectangles_overlap, sample_layout_near_target
from smolvla3d.perception.geometry import project
from smolvla3d.perception.occlusion import (
    CLUTTER_BINS,
    UNMATCHED,
    VISIBLE,
    clutter_bin,
    clutter_feature,
    clutter_occlusion,
    occlusion_record,
    relevance_weights,
    surface_visibility,
)

TARGET, OCCLUDER = 7, 3
K = np.array([[100.0, 0, 32], [0, 100.0, 32], [0, 0, 1]])


def camera(x_offset: float) -> np.ndarray:
    """World -> camera extrinsic: camera at (x_offset, 0, 0) looking along +z."""
    return np.hstack([np.eye(3), -np.array([[x_offset], [0.0], [0.0]])])


def patch(n=400, seed=0):
    rng = np.random.RandomState(seed)
    return np.column_stack([rng.uniform(-0.08, 0.08, n), rng.uniform(-0.08, 0.08, n), np.full(n, 1.0)])


def render(points, E, occluded=False, H=64, W=64):
    """Depth (mm) / segmentation as a renderer would produce them for a flat target patch, optionally with
    an occluder 10 cm in front of every target pixel."""
    depth = np.zeros((H, W), np.int16)
    seg = np.zeros((H, W), np.int16)
    pix, z = project(points, K, E)
    r, c = np.floor(pix[:, 0]).astype(int), np.floor(pix[:, 1]).astype(int)
    keep = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    for ri, ci, zi in zip(r[keep], c[keep], z[keep]):
        depth[ri, ci] = int(round((zi - 0.1 if occluded else zi) * 1000))
        seg[ri, ci] = OCCLUDER if occluded else TARGET
    return depth, seg


def labels(points, E, occluded=False, strict=True):
    d, s = render(points, E, occluded)
    return surface_visibility(points, d, s, K, E, TARGET, [OCCLUDER], [], strict=strict)


class TestFusedClutterOcclusion(unittest.TestCase):
    def setUp(self):
        self.pts = patch()
        self.EA, self.EB = camera(0.0), camera(0.02)
        self.alone = {"A": labels(self.pts, self.EA), "B": labels(self.pts, self.EB)}
        # in the scene, camera A is blocked by an occluder; camera B still sees the target
        self.scene = {"A": labels(self.pts, self.EA, occluded=True), "B": labels(self.pts, self.EB)}

    def test_hidden_in_one_camera_seen_in_other_is_low(self):
        r = occlusion_record(self.scene, self.alone, ["A", "B"])
        self.assertLess(r["fused_occ"], 0.05)
        self.assertLess(r["clutter_occ"], 0.05)
        self.assertEqual(r["clutter_bin"], "low")

    def test_only_the_hiding_camera_left_is_high(self):
        r = occlusion_record(self.scene, self.alone, ["A"])
        self.assertGreater(r["clutter_occ"], 0.95)
        self.assertEqual(r["clutter_bin"], "extreme")
        self.assertLess(r["self_hidden"], 0.05)  # alone, camera A sees the patch

    def test_isolated_object_fused_equals_self(self):
        r = occlusion_record(self.alone, self.alone, ["A", "B"])
        self.assertAlmostEqual(r["fused_occ"], r["self_hidden"])
        self.assertEqual(r["clutter_occ"], 0.0)

    def test_camera_set_is_shared_by_scene_and_alone(self):
        # scene and alone use the same camera subset: through camera B alone (unblocked) clutter occlusion is 0,
        # whatever the other cameras see
        r = occlusion_record({"B": self.scene["B"]}, {"B": self.alone["B"]}, ["B"])
        self.assertEqual(r["clutter_occ"], 0.0)

    def test_strict_rule_needs_target_mask(self):
        d, s = render(self.pts, self.EA)
        s[s == TARGET] = 99  # depth matches but the pixel belongs to something else
        strict = surface_visibility(self.pts, d, s, K, self.EA, TARGET, [OCCLUDER], [], strict=True)
        loose = surface_visibility(self.pts, d, s, K, self.EA, TARGET, [OCCLUDER], [], strict=False)
        self.assertFalse(np.any(strict == VISIBLE))
        self.assertTrue(np.all(strict[loose == VISIBLE] == UNMATCHED))
        self.assertGreater(np.mean(loose == VISIBLE), 0.95)

    def test_floor_gives_nan_and_clip(self):
        self.assertTrue(np.isnan(clutter_occlusion(0.05, 0.09, floor=0.10)))
        self.assertEqual(clutter_occlusion(0.6, 0.5, floor=0.10), 0.0)  # clipped, not negative
        self.assertAlmostEqual(clutter_occlusion(0.25, 0.5), 0.5)
        self.assertEqual(clutter_bin(float("nan")), "undefined")

    def test_undefined_feature_is_zero_with_flag(self):
        self.assertEqual(clutter_feature(float("nan")), (0.0, 0.0))
        self.assertEqual(clutter_feature(0.4), (0.4, 1.0))
        self.assertEqual(clutter_feature(0.0), (0.0, 1.0))  # defined zero differs from undefined only by the flag
        # whole-object and relevant-region records both carry the feature and the flag
        alone = {"A": np.full(10, 2, np.int8)}  # nothing observed even alone -> undefined
        w = np.ones(10)
        r = occlusion_record(alone, alone, ["A"], weights=w)
        self.assertTrue(np.isnan(r["clutter_occ"]))
        for prefix in ("", "relevant_"):
            self.assertEqual((r[f"{prefix}clutter_occ_feature"], r[f"{prefix}clutter_occ_defined"]), (0.0, 0.0))
            self.assertEqual(r[f"{prefix}clutter_bin"], "undefined")

    def test_bin_edges(self):
        self.assertEqual([clutter_bin(v) for v in (0.0, 0.299, 0.3, 0.599, 0.6, 0.899, 0.9, 1.0)],
                         ["low", "low", "medium", "medium", "high", "high", "extreme", "extreme"])
        self.assertEqual([b[0] for b in CLUTTER_BINS], ["low", "medium", "high", "extreme"])

    def test_relevance_concentrates_near_single_contact(self):
        x = np.linspace(-0.10, 0.10, 2001)
        pts = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
        w = relevance_weights(pts, np.zeros((1, 3)), s=0.01)
        self.assertAlmostEqual(w.max(), 1.0)
        self.assertGreater(w[np.abs(x) <= 0.02].sum() / w.sum(), 0.99)
        self.assertLess(w[np.abs(x) > 0.02].max(), np.exp(-4) + 1e-9)
        self.assertTrue(np.all(relevance_weights(pts, np.zeros((0, 3))) == 0))
        # the spread is s, not the 1 mm contact-detection threshold: at 1 cm, r = exp(-1)
        self.assertAlmostEqual(relevance_weights(np.array([[0.01, 0.0, 0.0]]), np.zeros((1, 3)), s=0.01)[0], np.exp(-1))

    def test_relevant_version_uses_weights(self):
        # contact on the left half; hide only the left half in the scene from both cameras
        left = self.pts[:, 0] < 0
        scene = {k: v.copy() for k, v in self.alone.items()}
        for k in scene:
            scene[k][left] = 2  # OBJECT
        w = relevance_weights(self.pts, np.array([[-0.06, 0.0, 1.0]]), s=0.01)
        r = occlusion_record(scene, self.alone, ["A", "B"], weights=w)
        self.assertGreater(r["relevant_clutter_occ"], 0.9)
        self.assertLess(r["clutter_occ"], 0.7)
        self.assertIn(r["relevant_clutter_bin"], ("extreme", "high"))


def square(half=0.02):
    return Footprint(center=(0.0, 0.0), half_extents=(half, half))


class TestNearTargetLayout(unittest.TestCase):
    REGION = (-0.12, 0.12, -0.20, 0.20)

    def test_deterministic(self):
        fps = [square(0.02 + 0.005 * i) for i in range(6)]
        a = sample_layout_near_target(fps, self.REGION, np.random.RandomState(3), target=2, near_count=3, radius=0.06)
        b = sample_layout_near_target(fps, self.REGION, np.random.RandomState(3), target=2, near_count=3, radius=0.06)
        np.testing.assert_array_equal(a.positions_xy, b.positions_xy)
        np.testing.assert_array_equal(a.yaws, b.yaws)

    def test_near_objects_close_and_no_overlap(self):
        fps = [square(0.03) for _ in range(8)]
        for seed in range(20):
            lay = sample_layout_near_target(fps, self.REGION, np.random.RandomState(seed), target=4, near_count=3,
                                            radius=0.06, min_gap=0.005)
            near = [0, 1, 2]  # first three non-target slots
            for j in near:
                gap_bound = 0.06 + 0.03 + 0.03
                self.assertLessEqual(np.linalg.norm(lay.footprint_centers_xy[j] - lay.footprint_centers_xy[4]), gap_bound + 1e-9)
            corners = [rectangle_corners(c, (0.0325, 0.0325), y) for c, y in zip(lay.footprint_centers_xy, lay.yaws)]
            for i in range(8):
                for j in range(i + 1, 8):
                    self.assertFalse(rectangles_overlap(corners[i], corners[j]))

    def test_impossible_raises(self):
        with self.assertRaises(RuntimeError):
            sample_layout_near_target([square(0.1) for _ in range(12)], (-0.05, 0.05, -0.05, 0.05),
                                      np.random.RandomState(0), target=0, near_count=3, radius=0.06, max_restarts=2)


if __name__ == "__main__":
    unittest.main()
