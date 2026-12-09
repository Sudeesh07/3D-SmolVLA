import unittest

import numpy as np

from smolvla3d.envs.layout import Footprint, rectangle_corners, rectangles_overlap, rotation_2d, sample_layout
from smolvla3d.envs.object_sets import OBJECT_SET_V0, OBJECT_SETS, V1_DISTRACTOR_ONLY, ObjectSet, instruction_for


def unit_square_footprint(half=0.02, offset=(0.0, 0.0)):
    return Footprint(center=offset, half_extents=(half, half))


class TestRectangles(unittest.TestCase):
    def test_from_bounds(self):
        fp = Footprint.from_bounds(np.array([[-0.01, -0.03, -0.05], [0.03, 0.01, 0.05]]))
        np.testing.assert_allclose(fp.center, (0.01, -0.01))
        np.testing.assert_allclose(fp.half_extents, (0.02, 0.02))

    def test_overlap_cases(self):
        a = rectangle_corners(np.zeros(2), (0.05, 0.02), 0.0)
        self.assertTrue(rectangles_overlap(a, rectangle_corners(np.array([0.06, 0.0]), (0.05, 0.02), 0.0)))
        self.assertFalse(rectangles_overlap(a, rectangle_corners(np.array([0.11, 0.0]), (0.05, 0.02), 0.0)))
        # axis-aligned bounding boxes overlap but the rotated rectangles do not
        b = rectangle_corners(np.array([0.075, 0.075]), (0.05, 0.005), -np.pi / 4)
        self.assertFalse(rectangles_overlap(a, b))
        self.assertTrue(rectangles_overlap(a, rectangle_corners(np.array([0.04, 0.04]), (0.05, 0.005), np.pi / 4)))

    def test_rotation_is_orthonormal(self):
        R = rotation_2d(0.7)
        np.testing.assert_allclose(R @ R.T, np.eye(2), atol=1e-12)


class TestSampleLayout(unittest.TestCase):
    REGION = (-0.12, 0.12, -0.2, 0.2)

    def footprints(self):
        return [
            Footprint((0.0, 0.0), (0.036, 0.082)),  # cracker-box sized
            Footprint((0.01, -0.005), (0.025, 0.048)),  # off-centre bbox
            unit_square_footprint(0.035),
            unit_square_footprint(0.03),
            unit_square_footprint(0.02),
        ]

    def test_deterministic_for_seed(self):
        a = sample_layout(self.footprints(), self.REGION, np.random.RandomState(3))
        b = sample_layout(self.footprints(), self.REGION, np.random.RandomState(3))
        c = sample_layout(self.footprints(), self.REGION, np.random.RandomState(4))
        np.testing.assert_array_equal(a.positions_xy, b.positions_xy)
        np.testing.assert_array_equal(a.yaws, b.yaws)
        self.assertFalse(np.allclose(a.positions_xy, c.positions_xy))

    def test_no_overlap_and_gap_respected(self):
        fps, gap = self.footprints(), 0.005
        for seed in range(50):
            layout = sample_layout(fps, self.REGION, np.random.RandomState(seed), min_gap=gap)
            self.assertEqual(layout.positions_xy.shape, (len(fps), 2))
            # shrink-free check: rectangles inflated by slightly less than gap/2 must not overlap
            corners = [
                rectangle_corners(c, (fp.half_extents[0] + 0.49 * gap, fp.half_extents[1] + 0.49 * gap), yaw)
                for c, fp, yaw in zip(layout.footprint_centers_xy, fps, layout.yaws)
            ]
            for i in range(len(fps)):
                for j in range(i + 1, len(fps)):
                    self.assertFalse(rectangles_overlap(corners[i], corners[j]), f"seed {seed}: {i} vs {j}")
            xmin, xmax, ymin, ymax = self.REGION
            self.assertTrue(np.all(layout.footprint_centers_xy[:, 0] >= xmin))
            self.assertTrue(np.all(layout.footprint_centers_xy[:, 0] <= xmax))
            self.assertTrue(np.all(layout.footprint_centers_xy[:, 1] >= ymin))
            self.assertTrue(np.all(layout.footprint_centers_xy[:, 1] <= ymax))

    def test_origin_accounts_for_bbox_offset(self):
        fp = Footprint((0.02, 0.01), (0.01, 0.01))
        layout = sample_layout([fp], self.REGION, np.random.RandomState(0))
        recovered = layout.positions_xy[0] + rotation_2d(layout.yaws[0]) @ np.array(fp.center)
        np.testing.assert_allclose(recovered, layout.footprint_centers_xy[0], atol=1e-12)

    def test_impossible_layout_raises(self):
        big = [unit_square_footprint(0.1)] * 4
        with self.assertRaises(RuntimeError):
            sample_layout(big, (-0.01, 0.01, -0.01, 0.01), np.random.RandomState(0), max_restarts=3)

    def test_empty_region_raises(self):
        with self.assertRaises(ValueError):
            sample_layout(self.footprints(), (0.1, 0.0, -0.1, 0.1), np.random.RandomState(0))


class TestObjectSets(unittest.TestCase):
    def test_names_unique(self):
        names = list(OBJECT_SET_V0.values())
        self.assertEqual(len(names), len(set(names)))

    def test_v1_targets_exclude_distractors(self):
        v1 = OBJECT_SETS["v1"]
        self.assertEqual(set(v1.names), set(OBJECT_SET_V0))
        self.assertTrue(V1_DISTRACTOR_ONLY <= set(v1.names))
        self.assertFalse(v1.target_ids & V1_DISTRACTOR_ONLY)
        self.assertEqual(len(v1.target_ids), len(OBJECT_SET_V0) - len(V1_DISTRACTOR_ONLY))

    def test_object_set_validation(self):
        with self.assertRaises(ValueError):
            ObjectSet({"a": "x"}, frozenset({"b"}))
        with self.assertRaises(ValueError):
            ObjectSet({"a": "x", "b": "x"}, frozenset({"a"}))

    def test_instruction_template(self):
        self.assertEqual(instruction_for("mug"), "pick up the mug")


if __name__ == "__main__":
    unittest.main()
