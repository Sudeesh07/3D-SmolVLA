import os
import tempfile
import unittest

import h5py
import numpy as np

from smolvla3d.data.demo_io import CAMERAS, episode_cameras, episode_name, list_episodes, read_episode, write_episode


def fake_episode(T=4, H=8, W=8, K=3, S=11, seed=0):
    rng = np.random.RandomState(seed)

    def images():
        return dict(
            rgb=rng.randint(0, 255, (T + 1, H, W, 3)).astype(np.uint8),
            depth=rng.randint(0, 3000, (T + 1, H, W)).astype(np.int16),
            segmentation=rng.randint(0, 20, (T + 1, H, W)).astype(np.int16),
        )

    obs = {c: images() for c in CAMERAS}
    obs.update(
        qpos=rng.randn(T + 1, 9).astype(np.float32),
        qvel=rng.randn(T + 1, 9).astype(np.float32),
        tcp_pose=rng.randn(T + 1, 7).astype(np.float32),
    )
    return dict(
        obs=obs,
        actions=rng.uniform(-1, 1, (T, 7)).astype(np.float32),
        env_states=rng.randn(T + 1, S).astype(np.float32),
        info=dict(success=np.array([False] * (T - 1) + [True]), lift=rng.rand(T).astype(np.float32)),
        privileged=dict(target_pose=rng.randn(T + 1, 7).astype(np.float32),
                        object_poses=rng.randn(T + 1, K, 7).astype(np.float32)),
        camera=dict(
            base_camera=dict(intrinsic_cv=np.eye(3, dtype=np.float32)),
            hand_camera=dict(extrinsic_cv=rng.randn(T + 1, 3, 4).astype(np.float32)),
        ),
    )


class TestDemoIO(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "demos.h5")

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip(self):
        ep = fake_episode()
        attrs = dict(seed=7, instruction="pick up the mug", scene_model_ids=["025_mug", "011_banana"],
                     success=True, grasp_closing=[1.0, 0.0, 0.0])
        with h5py.File(self.path, "w") as h5:
            write_episode(h5, 7, ep, attrs)
        with h5py.File(self.path, "r") as h5:
            self.assertEqual(list_episodes(h5), [episode_name(7)])
            g = h5[episode_name(7)]
            self.assertEqual(g["obs/hand_camera/rgb"].chunks, (1, 8, 8, 3))
            self.assertEqual(g["obs/base_camera/depth"].compression, "lzf")
            self.assertIsNone(g["camera/hand_camera/extrinsic_cv"].compression)
            out = read_episode(g)
        for c in CAMERAS:
            for k, v in ep["obs"][c].items():
                np.testing.assert_array_equal(out["obs"][c][k], v)
                self.assertEqual(out["obs"][c][k].dtype, v.dtype)
        np.testing.assert_array_equal(out["obs"]["qpos"], ep["obs"]["qpos"])
        np.testing.assert_array_equal(out["actions"], ep["actions"])
        np.testing.assert_array_equal(out["camera"]["hand_camera"]["extrinsic_cv"],
                                      ep["camera"]["hand_camera"]["extrinsic_cv"])
        self.assertEqual(out["attrs"]["scene_model_ids"], ["025_mug", "011_banana"])
        self.assertEqual(out["attrs"]["seed"], 7)
        self.assertIs(out["attrs"]["success"], True)

    def test_skip_images(self):
        with h5py.File(self.path, "w") as h5:
            write_episode(h5, 1, fake_episode(), {})
        with h5py.File(self.path, "r") as h5:
            out = read_episode(h5[episode_name(1)], load_images=False)
        self.assertEqual(out["obs"]["base_camera"], {})
        self.assertIn("qpos", out["obs"])

    def test_frame_count_validated_and_no_partial_episode(self):
        ep = fake_episode()
        ep["obs"]["hand_camera"]["rgb"] = ep["obs"]["hand_camera"]["rgb"][:-1]  # T frames instead of T+1
        with h5py.File(self.path, "w") as h5:
            with self.assertRaises(ValueError):
                write_episode(h5, 1, ep, {})
            self.assertEqual(list_episodes(h5), [])

    def test_info_length_validated(self):
        ep = fake_episode()
        ep["info"]["lift"] = ep["info"]["lift"][:-1]
        with h5py.File(self.path, "w") as h5, self.assertRaises(ValueError):
            write_episode(h5, 1, ep, {})

    def test_no_overwrite(self):
        with h5py.File(self.path, "w") as h5:
            write_episode(h5, 3, fake_episode(), {})
            with self.assertRaises(ValueError):
                write_episode(h5, 3, fake_episode(), {})


class TestEpisodeCameras(unittest.TestCase):
    def test_order_and_legacy(self):
        v2 = {"obs": {"hand_camera": {}, "base_camera": {}, "qpos": None}}
        self.assertEqual(episode_cameras(v2), ("base_camera", "hand_camera"))
        v3 = {"obs": {c: {} for c in ("hand_camera", "right_camera", "base_camera", "left_camera")}}
        self.assertEqual(episode_cameras(v3), ("base_camera", "left_camera", "right_camera", "hand_camera"))


if __name__ == "__main__":
    unittest.main()
