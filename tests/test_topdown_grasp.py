import unittest

import numpy as np
import trimesh

from smolvla3d.experts.topdown_grasp import (
    FINGER_Z,
    TABLE_CLEARANCE,
    sample_topdown_grasps,
)


def box_points(extents, center_xy=(0.0, 0.0), yaw=0.0, density=40000.0, seed=0):
    """Surface samples of a box resting on the table (z from 0 to extents[2])."""
    T = trimesh.transformations.rotation_matrix(yaw, [0, 0, 1])
    T[:3, 3] = [center_xy[0], center_xy[1], extents[2] / 2]
    mesh = trimesh.creation.box(extents=extents, transform=T)
    pts, _ = trimesh.sample.sample_surface(mesh, int(mesh.area * density), seed=seed)
    return np.asarray(pts)


class TestTopdownGrasp(unittest.TestCase):
    def test_narrow_box_grasped_across_short_side(self):
        grasps = sample_topdown_grasps(box_points((0.04, 0.10, 0.08)), np.zeros((0, 3)))
        self.assertGreater(len(grasps), 0)
        best = grasps[0]
        self.assertAlmostEqual(abs(best.closing[0]), 1.0, places=3)  # closes along x (the 4 cm side)
        self.assertAlmostEqual(best.width, 0.04, delta=0.005)
        self.assertLess(np.linalg.norm(best.tcp_position[:2]), 0.02)
        self.assertLess(best.tcp_position[2], 0.08)

    def test_rotation_is_proper(self):
        g = sample_topdown_grasps(box_points((0.04, 0.10, 0.08), yaw=0.4), np.zeros((0, 3)))[0]
        R = g.rotation()
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=9)
        np.testing.assert_allclose(R[:, 2], [0, 0, -1])

    def test_too_wide_box_has_no_grasp(self):
        # wider than the 7.9 cm opening in both directions, and too flat for corner pinches to count
        grasps = sample_topdown_grasps(box_points((0.092, 0.085, 0.033)), np.zeros((0, 3)))
        self.assertEqual(grasps, [])

    def test_obstacle_blocks_finger_column(self):
        target = box_points((0.04, 0.10, 0.08))
        free = sample_topdown_grasps(target, np.zeros((0, 3)))
        self.assertTrue(any(abs(g.closing[0]) > 0.99 for g in free))
        # a tall neighbour right where an x-closing finger would land
        obstacle = box_points((0.03, 0.12, 0.10), center_xy=(0.055, 0.0), seed=1)
        blocked = sample_topdown_grasps(target, obstacle)
        for g in blocked:
            self.assertFalse(
                abs(g.closing[0]) > 0.99 and abs(g.tcp_position[0]) < 0.01,
                "centred x-closing grasp should be blocked by the neighbour",
            )

    def test_wrist_camera_column_blocks_grasp(self):
        target = box_points((0.04, 0.10, 0.08))
        # tall, thin neighbour beside the target along y: clear of the fingers (which close along x)
        # and of the hand (|t| <= 3.4 cm), but inside the wrist camera's |t| band (3.5-5.8 cm)
        obstacle = box_points((0.06, 0.012, 0.20), center_xy=(0.0, 0.047), seed=2)
        for g in sample_topdown_grasps(target, obstacle):
            self.assertFalse(
                abs(g.closing[0]) > 0.99 and abs(g.tcp_position[1]) < 0.005,
                "x-closing grasp at the target centre would hit the wrist camera on the neighbour",
            )

    def test_short_object_uses_lowest_safe_height(self):
        grasps = sample_topdown_grasps(box_points((0.05, 0.05, 0.028)), np.zeros((0, 3)))
        self.assertGreater(len(grasps), 0)
        lowest_safe = TABLE_CLEARANCE - FINGER_Z[0]
        self.assertTrue(all(g.tcp_position[2] >= lowest_safe - 1e-9 for g in grasps))
        self.assertTrue(any(abs(g.tcp_position[2] - lowest_safe) < 1e-6 for g in grasps))


if __name__ == "__main__":
    unittest.main()
