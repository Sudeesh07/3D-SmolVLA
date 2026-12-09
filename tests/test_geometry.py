import unittest

import numpy as np

from smolvla3d.perception.geometry import (
    ROBOT_BASE_POSITION,
    backproject,
    crop_box,
    pose_to_matrix,
    project,
    transform_points,
    voxel_downsample,
    world_to_base,
)

K = np.array([[100.0, 0, 32.0], [0, 100.0, 24.0], [0, 0, 1]])


def random_extrinsic(rng):
    a = rng.uniform(-np.pi, np.pi, 3)
    Rx = np.array([[1, 0, 0], [0, np.cos(a[0]), -np.sin(a[0])], [0, np.sin(a[0]), np.cos(a[0])]])
    Rz = np.array([[np.cos(a[2]), -np.sin(a[2]), 0], [np.sin(a[2]), np.cos(a[2]), 0], [0, 0, 1]])
    return np.hstack([Rz @ Rx, rng.uniform(-1, 1, (3, 1))])


class TestPoses(unittest.TestCase):
    def test_identity_and_yaw(self):
        np.testing.assert_allclose(pose_to_matrix([1, 2, 3, 1, 0, 0, 0]), [[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]])
        s = np.sqrt(0.5)
        T = pose_to_matrix([0, 0, 0, s, 0, 0, s])  # 90 deg about z (wxyz)
        np.testing.assert_allclose(transform_points(T, [[1, 0, 0]]), [[0, 1, 0]], atol=1e-12)

    def test_world_to_base(self):
        np.testing.assert_allclose(world_to_base([ROBOT_BASE_POSITION]), [[0, 0, 0]])


class TestProjection(unittest.TestCase):
    def test_backproject_project_roundtrip(self):
        rng = np.random.RandomState(0)
        E = random_extrinsic(rng)
        depth = rng.randint(200, 3000, (48, 64)).astype(np.int16)
        pts, pix = backproject(depth, K, E)
        self.assertEqual(pts.shape, (48 * 64, 3))
        rc, z = project(pts, K, E)
        np.testing.assert_allclose(rc, pix + 0.5, atol=1e-9)  # pixel centres
        np.testing.assert_allclose(z, depth[pix[:, 0], pix[:, 1]] * 1e-3, atol=1e-9)

    def test_identity_camera_geometry(self):
        E = np.hstack([np.eye(3), np.zeros((3, 1))])
        depth = np.full((48, 64), 2000, dtype=np.int16)
        pts, pix = backproject(depth, K, E)
        np.testing.assert_allclose(pts[:, 2], 2.0)
        centre = pts[(pix[:, 0] == 23) & (pix[:, 1] == 31)][0]
        np.testing.assert_allclose(centre[:2], [-0.5 / 100 * 2, -0.5 / 100 * 2], atol=1e-12)

    def test_invalid_depth_and_mask(self):
        E = np.hstack([np.eye(3), np.zeros((3, 1))])
        depth = np.full((4, 4), 1000, dtype=np.int16)
        depth[0] = 0
        mask = np.zeros((4, 4), bool)
        mask[:2] = True
        pts, pix = backproject(depth, K, E, mask=mask)
        self.assertEqual(len(pts), 4)  # row 0 invalid, row 1 masked in
        self.assertTrue(np.all(pix[:, 0] == 1))


class TestPointOps(unittest.TestCase):
    def test_voxel_downsample(self):
        rng = np.random.RandomState(1)
        pts = rng.uniform(0, 0.1, (5000, 3))
        idx = voxel_downsample(pts, 0.02)
        keys = np.floor(pts[idx] / 0.02).astype(int)
        self.assertEqual(len(np.unique(keys, axis=0)), len(idx))  # one per voxel
        self.assertEqual(len(idx), len(np.unique(np.floor(pts / 0.02).astype(int), axis=0)))  # every voxel
        np.testing.assert_array_equal(idx, voxel_downsample(pts, 0.02))  # deterministic
        self.assertEqual(len(voxel_downsample(np.zeros((0, 3)), 0.01)), 0)

    def test_crop_box(self):
        m = crop_box(np.array([[0, 0, 0], [1, 1, 1], [0.5, 2, 0]]), [0, 0, 0], [1, 1, 1])
        np.testing.assert_array_equal(m, [True, True, False])


if __name__ == "__main__":
    unittest.main()
