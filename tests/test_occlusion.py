import unittest

import numpy as np

from smolvla3d.perception.occlusion import (
    OBJECT,
    OUT_OF_VIEW,
    ROBOT,
    SELF,
    SUPPORT,
    VISIBLE,
    combine_views,
    label_fractions,
    occlusion_bin,
    occlusion_fraction,
    surface_visibility,
)

K = np.array([[100.0, 0, 50.0], [0, 100.0, 50.0], [0, 0, 1]])
E = np.hstack([np.eye(3), np.zeros((3, 1))])  # camera at the origin looking along +z


def point_at(row, col, z):
    """World point whose projection lands in pixel (row, col) at depth z."""
    return [((col + 0.5) - 50) / 100 * z, ((row + 0.5) - 50) / 100 * z, z]


class TestOcclusionFraction(unittest.TestCase):
    def test_fraction_and_bins(self):
        self.assertEqual(occlusion_fraction(100, 100), 0.0)
        self.assertAlmostEqual(occlusion_fraction(25, 100), 0.75)
        self.assertTrue(np.isnan(occlusion_fraction(0, 0)))
        self.assertEqual(occlusion_fraction(120, 100), 0.0)  # clipped (rounding at silhouette edges)
        cases = {0.0: "low", 0.19: "low", 0.2: "medium", 0.49: "medium", 0.5: "high",
                 0.75: "severe", 0.89: "severe", 0.9: "extreme", 1.0: "extreme", float("nan"): "out_of_view"}
        for frac, name in cases.items():
            self.assertEqual(occlusion_bin(frac), name, frac)


class TestSurfaceVisibility(unittest.TestCase):
    def setUp(self):
        self.depth = np.full((100, 100), 1000, dtype=np.int16)  # a wall at 1 m
        self.seg = np.full((100, 100), 16, dtype=np.int16)  # table/support by default
        self.seg[:, :50] = 5  # target
        self.seg[:50, 50:] = 7  # another object
        self.seg[90:, 90:] = 2  # a robot link
        self.depth[95:, :5] = 0  # invalid depth
        self.target, self.objects, self.robot = 5, [5, 7, 8], [1, 2, 3]

    def labels(self, pts):
        return surface_visibility(np.array(pts, dtype=float), self.depth, self.seg, K, E,
                                  self.target, self.objects, self.robot, tol=0.005)

    def test_cases(self):
        pts = [
            point_at(10, 10, 1.0),  # on the target surface -> visible
            point_at(10, 10, 1.2),  # behind target pixels -> self
            point_at(10, 60, 1.2),  # behind another object -> object
            point_at(95, 95, 1.2),  # behind a robot link -> robot
            point_at(70, 70, 1.2),  # behind the table -> support
            point_at(97, 2, 1.5),  # invalid depth counts as infinitely far -> visible
            [0, 0, -1.0],  # behind the camera
            point_at(10, 150, 1.0),  # outside the image
            point_at(10, 10, 1.004),  # within tolerance -> visible
        ]
        np.testing.assert_array_equal(
            self.labels(pts), [VISIBLE, SELF, OBJECT, ROBOT, SUPPORT, VISIBLE, OUT_OF_VIEW, OUT_OF_VIEW, VISIBLE]
        )

    def test_combine_and_fractions(self):
        a = np.array([VISIBLE, SELF, OBJECT, OUT_OF_VIEW], dtype=np.int8)
        b = np.array([OBJECT, VISIBLE, ROBOT, OUT_OF_VIEW], dtype=np.int8)
        np.testing.assert_array_equal(combine_views([a, b]), [VISIBLE, VISIBLE, OBJECT, OUT_OF_VIEW])
        f = label_fractions(a)
        self.assertAlmostEqual(sum(f.values()), 1.0)
        self.assertAlmostEqual(f["visible"], 0.25)


if __name__ == "__main__":
    unittest.main()


class TestFreespace(unittest.TestCase):
    def setUp(self):
        self.depth = np.full((100, 100), 1000, dtype=np.int16)  # wall at 1 m
        self.depth[40:60, 40:60] = 500  # a box at 0.5 m in the centre
        self.depth[0:5, 0:5] = 0  # invalid

    def run_labels(self, pts, **kw):
        from smolvla3d.perception.occlusion import freespace_labels
        return freespace_labels(np.array(pts, dtype=float), self.depth, K, E, tol=0.005, **kw)

    def test_cases(self):
        from smolvla3d.perception.occlusion import FS_FREE, FS_HIDDEN, FS_SURFACE, FS_UNOBSERVED
        pts = [
            point_at(50, 50, 0.5),  # on the box face
            point_at(50, 50, 0.7),  # behind the box -> hidden
            point_at(20, 20, 0.7),  # in front of the wall -> free (camera saw through)
            point_at(20, 20, 1.3),  # behind the wall -> hidden
            point_at(50, 39, 0.7),  # free at its own pixel but next to the box edge -> not called free
            point_at(2, 2, 0.7),  # invalid depth -> unobserved
            [0, 0, -1.0],  # behind the camera
            point_at(10, 150, 1.0),  # outside the image
        ]
        np.testing.assert_array_equal(
            self.run_labels(pts), [FS_SURFACE, FS_HIDDEN, FS_FREE, FS_HIDDEN, FS_SURFACE, FS_UNOBSERVED, FS_UNOBSERVED, FS_UNOBSERVED])
        np.testing.assert_array_equal(self.run_labels(pts[4:6], window=0), [FS_FREE, FS_UNOBSERVED])
        # simulation convention: invalid depth means nothing within range -> free
        self.assertEqual(self.run_labels([point_at(1, 1, 0.7)], invalid_is_free=True)[0], FS_FREE)

    def test_combine(self):
        from smolvla3d.perception.occlusion import FS_FREE, FS_HIDDEN, FS_SURFACE, FS_UNOBSERVED, combine_freespace
        a = np.array([FS_HIDDEN, FS_HIDDEN, FS_SURFACE, FS_UNOBSERVED], dtype=np.int8)
        b = np.array([FS_FREE, FS_SURFACE, FS_UNOBSERVED, FS_UNOBSERVED], dtype=np.int8)
        np.testing.assert_array_equal(combine_freespace([a, b]), [FS_FREE, FS_SURFACE, FS_SURFACE, FS_UNOBSERVED])
