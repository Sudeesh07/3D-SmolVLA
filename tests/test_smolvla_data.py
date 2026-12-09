"""SmolVLA demo batching: chunking, padding, state layout, stats. Needs h5py + torch only."""

import os
import tempfile
import unittest

import numpy as np

try:
    import h5py
    import torch

    from smolvla3d.vla.smolvla_policy import (ACTION_KEY, CAMERA_SETS, CAMERAS, STATE_KEY, DemoFrames, augment_state,
                                          camera_map)

    AVAILABLE = True
except ImportError:
    AVAILABLE = False


def write_demo(path, lengths, cameras=None, names=None, seeds=None):
    with h5py.File(path, "w") as f:
        for e, T in enumerate(lengths):
            g = f.create_group(names[e] if names else f"ep_{e:06d}")
            g.attrs["instruction"] = f"pick up the thing{e}"
            if seeds is not None:
                g.attrs["seed"] = seeds[e]
            g["actions"] = np.stack([np.full(7, 100 * e + t, np.float32) for t in range(T)])
            for cam in (cameras or CAMERAS).values():
                g[f"obs/{cam}/rgb"] = np.full((T + 1, 256, 256, 3), e * 10, np.uint8)
            g["obs/qpos"] = np.tile(np.arange(9, dtype=np.float32), (T + 1, 1)) + e
            g["obs/tcp_pose"] = np.tile(np.arange(7, dtype=np.float32), (T + 1, 1)) - e


@unittest.skipUnless(AVAILABLE, "needs h5py + torch")
class TestDemoFrames(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "d.h5")
        write_demo(self.path, [5, 3])
        self.data = DemoFrames([self.path])

    def tearDown(self):
        self.tmp.cleanup()

    def test_frames_and_state(self):
        self.assertEqual(len(self.data), 8)  # last observation (T+1) has no action and is dropped
        self.assertEqual(self.data.num_episodes, 2)
        self.assertEqual(self.data.state.shape, (8, 16))
        np.testing.assert_array_equal(self.data.state[5, :9], np.arange(9) + 1)
        np.testing.assert_array_equal(self.data.state[5, 9:], np.arange(7) - 1)

    def test_chunk_padding(self):
        b = self.data.sample(np.array([3, 6]), chunk=4)  # ep0 t=3 (2 steps left), ep1 t=1 (2 left)
        self.assertEqual(tuple(b[ACTION_KEY].shape), (2, 4, 7))
        np.testing.assert_array_equal(b[ACTION_KEY][0, :, 0].numpy(), [3, 4, 0, 0])
        np.testing.assert_array_equal(b["action_is_pad"][0].numpy(), [False, False, True, True])
        np.testing.assert_array_equal(b[ACTION_KEY][1, :2, 0].numpy(), [101, 102])
        self.assertEqual(b["task"], ["pick up the thing0", "pick up the thing1"])
        img = b["observation.images.camera1"]
        self.assertEqual(tuple(img.shape), (2, 3, 256, 256))
        self.assertAlmostEqual(float(img[1].max()), 10 / 255, places=6)
        self.assertEqual(tuple(b[STATE_KEY].shape), (2, 16))

    def test_stats(self):
        s = self.data.stats()
        acts = np.concatenate(self.data.actions_per_ep)
        np.testing.assert_allclose(s[ACTION_KEY]["mean"].numpy(), acts.mean(0), rtol=1e-6)
        self.assertTrue(torch.all(s[STATE_KEY]["std"] >= 1e-3))


@unittest.skipUnless(AVAILABLE, "needs h5py + torch")
class TestLayoutGroups(unittest.TestCase):
    def test_targets_of_one_layout_share_a_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "d.h5")
            names = ["ep_000007_t01", "ep_000007_t04", "ep_000009_t00", "ep_000012_t02"]
            write_demo(path, [2, 2, 2, 2], names=names, seeds=[7, 7, 9, 12])
            np.testing.assert_array_equal(DemoFrames([path]).group_of_ep, [0, 0, 1, 2])

    def test_one_episode_per_seed_is_one_group_each(self):
        # keeps the train/val split of existing single-target runs unchanged
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "d.h5")
            write_demo(path, [2, 2, 2], seeds=[20003, 20001, 20002])
            np.testing.assert_array_equal(DemoFrames([path]).group_of_ep, [0, 1, 2])


def add_labels(path, name, labeled, chunk=4):
    """DAgger labels for one episode: chunk r of frame t has value 1000 + 10 t + r in every dim."""
    with h5py.File(path, "a") as f:
        g = f[name]
        T = len(g["actions"])
        chunks = np.zeros((T, chunk, 7), np.float32)
        for t in range(T):
            chunks[t] = (1000 + 10 * t + np.arange(chunk))[:, None]
        g["labels/action_chunks"] = chunks
        g["labels/chunk_len"] = np.full(T, chunk, np.int16)
        g["labels/labeled"] = np.isin(np.arange(T), labeled)


@unittest.skipUnless(AVAILABLE, "needs h5py + torch")
class TestDaggerLabels(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "d.h5")
        write_demo(self.path, [5, 6], names=["ep_000001", "ep_000002"], seeds=[1, 2])
        # ep 1 gets distinct images per frame so frame selection is visible
        with h5py.File(self.path, "a") as f:
            rgb = f["ep_000002/obs/base_camera/rgb"]
            rgb[...] = np.arange(7, dtype=np.uint8)[:, None, None, None] * np.ones((1, 256, 256, 3), np.uint8)
        add_labels(self.path, "ep_000002", labeled=[0, 2, 3])
        self.data = DemoFrames([self.path])

    def tearDown(self):
        self.tmp.cleanup()

    def test_only_labelled_frames_are_used(self):
        self.assertEqual(len(self.data), 5 + 3)
        np.testing.assert_array_equal(self.data.t_of, [0, 1, 2, 3, 4, 0, 2, 3])
        np.testing.assert_array_equal(self.data.ep_of, [0, 0, 0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(self.data.images["observation.images.camera1"][5:, 0, 0, 0], [0, 2, 3])

    def test_labelled_target_is_the_frames_own_chunk(self):
        b = self.data.sample(np.array([6, 2]), chunk=6)  # ep1 t=2 (labelled), ep0 t=2 (ordinary demo)
        np.testing.assert_array_equal(b[ACTION_KEY][0, :, 0].numpy(), [1020, 1021, 1022, 1023, 0, 0])
        np.testing.assert_array_equal(b["action_is_pad"][0].numpy(), [False] * 4 + [True] * 2)
        np.testing.assert_array_equal(b[ACTION_KEY][1, :, 0].numpy(), [2, 3, 4, 0, 0, 0])  # unchanged path

    def test_stats_use_labels_not_executed_actions(self):
        np.testing.assert_array_equal(self.data.actions_per_ep[1][:, 0], [1000, 1020, 1030])

    def test_episode_without_labelled_frames_is_skipped(self):
        add_labels(self.path, "ep_000001", labeled=[])
        self.assertEqual(DemoFrames([self.path]).num_episodes, 1)


@unittest.skipUnless(AVAILABLE, "needs h5py + torch")
class TestAugmentState(unittest.TestCase):
    def test_identity_without_augmentation(self):
        s = torch.randn(8, 16)
        self.assertIs(augment_state(s), s)

    def test_dropout_zeroes_whole_samples(self):
        g = torch.Generator().manual_seed(0)
        out = augment_state(torch.ones(4000, 16), dropout=0.5, generator=g)
        rows = out.abs().sum(1)
        self.assertTrue(torch.all((rows == 0) | (rows == 16)))
        self.assertAlmostEqual(float((rows == 0).float().mean()), 0.5, delta=0.03)

    def test_noise_std(self):
        g = torch.Generator().manual_seed(0)
        out = augment_state(torch.zeros(20000, 16), noise_std=0.3, generator=g)
        self.assertAlmostEqual(float(out.std()), 0.3, delta=0.01)


@unittest.skipUnless(AVAILABLE, "needs h5py + torch")
class TestCameraSets(unittest.TestCase):
    def test_c4_frames_and_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "d.h5")
            write_demo(path, [4, 2, 3], cameras=CAMERA_SETS["C4"])
            data = DemoFrames([path], cameras=CAMERA_SETS["C4"], max_episodes=2)
            self.assertEqual(len(data), 6)
            self.assertEqual(data.num_episodes, 2)
            b = data.sample(np.array([0, 5]), chunk=3)
            for key in CAMERA_SETS["C4"]:
                self.assertEqual(tuple(b[key].shape), (2, 3, 256, 256))
            self.assertAlmostEqual(float(b["observation.images.left_camera"][1].max()), 10 / 255, places=6)
            np.testing.assert_array_equal(data.ep_of, [0, 0, 0, 0, 1, 1])
            np.testing.assert_array_equal(data.t_of, [0, 1, 2, 3, 0, 1])

    def test_missing_camera_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "d.h5")
            write_demo(path, [3])  # C2 cameras only
            with self.assertRaises(KeyError):
                DemoFrames([path], cameras=CAMERA_SETS["C4"])

    def test_camera_map_reads_both_layouts(self):
        from types import SimpleNamespace
        cfg = SimpleNamespace(input_features={k: None for k in list(CAMERA_SETS["C2"]) + ["observation.state"]})
        self.assertEqual(camera_map(cfg), CAMERA_SETS["C2"])
        cfg = SimpleNamespace(input_features={k: None for k in CAMERA_SETS["C4"]})
        self.assertEqual(camera_map(cfg), {k: k.split(".")[-1] for k in CAMERA_SETS["C4"]})


if __name__ == "__main__":
    unittest.main()
