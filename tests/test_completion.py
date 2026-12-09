"""Completion model / loss / data checks on synthetic data (CPU; GPU device test if available)."""

import os
import tempfile
import unittest

import numpy as np

try:
    import torch

    from smolvla3d.completion.data import IN_DIM, UNIT, CompletionDataset, CompletionWriter, load_split, make_input
    from smolvla3d.completion.evaluate import evaluate, predict_bundle
    from smolvla3d.completion.losses import completion_losses, nearest_distance
    from smolvla3d.completion.model import CompletionNet
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def sphere(n, r, center, rng):
    v = rng.normal(size=(n, 3))
    return center + r * v / np.linalg.norm(v, axis=1, keepdims=True)


def synthetic_split(out_dir, num=6, seed=0):
    """Spheres seen from +x: observed = the half facing the camera."""
    rng = np.random.default_rng(seed)
    w = CompletionWriter()
    E = np.hstack([np.eye(3), np.array([[0.0], [0.0], [1.0]])])
    K = np.array([[100.0, 0, 32], [0, 100.0, 32], [0, 0, 1]])
    for i in range(num):
        c = w.add_scene(i, np.full((2, 64, 64), 3000, np.int16), np.stack([K, K]), np.stack([E, E]))
        center = np.array([0.0, 0.0, 0.05]) + rng.uniform(-0.02, 0.02, 3)
        full = sphere(4096, 0.04, center, rng)
        cam = np.array([[0.5, 0.0, 0.3], [0.0, 0.5, 0.3]])
        facing = (full - center) @ (cam[0] - center) > 0
        n_obs = int(facing.sum())
        sample = dict(
            p_obs=full[facing].astype(np.float32), rgb_obs=np.zeros((n_obs, 3), np.uint8),
            obs_camera=np.zeros(n_obs, np.int8), p_complete=full.astype(np.float32),
            complete_label=np.where(facing, 0, 1).astype(np.int8),
            complete_label_per_view=np.stack([np.where(facing, 0, 1)] * 2).astype(np.int8),
            camera_centers=cam.astype(np.float32),
            meta=dict(seed=i, t=0, target_slot=0, target_model_id="sphere", is_episode_target=True),
        )
        w.add_sample(sample, c, [0.0, 0.0], [100, 100], [100, 100])
    w.save(out_dir, dict(kind="synthetic"))
    return load_split(out_dir)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class TestCompletion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.data = synthetic_split(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_writer_refuses_overwrite_and_roundtrips(self):
        with self.assertRaises(FileExistsError):
            synthetic_split(self.tmp.name)
        self.assertEqual(len(self.data["obs_offsets"]), 7)
        self.assertEqual(self.data["complete_points"].shape, (6, 4096, 3))
        self.assertEqual(str(self.data["model_id"][0]), "sphere")

    def test_make_input(self):
        p = np.array([[0.1, 0.0, 0.05], [0.0, 0.1, 0.05]])
        f, c = make_input(p, np.array([0, 1]), np.array([[0.1, 0, 1.05], [0.0, 0.1, 1.05]]))
        self.assertEqual(f.shape, (2, IN_DIM))
        np.testing.assert_allclose(c, [0.05, 0.05, 0.05])
        np.testing.assert_allclose(f[:, 3:6], [[0, 0, -1], [0, 0, -1]], atol=1e-6)  # rays point down
        np.testing.assert_allclose(f[:, 6], 0.05 / UNIT, rtol=1e-6)

    def test_dataset_shapes_and_determinism(self):
        ds = CompletionDataset(self.data, num_obs=4096, num_gt=512, train=False)  # more than observed -> padding
        a, b = ds[0], ds[0]
        self.assertEqual(tuple(a["feats"].shape), (4096, IN_DIM))
        self.assertEqual(tuple(a["gt"].shape), (512, 3))
        torch.testing.assert_close(a["feats"], b["feats"])
        tr = CompletionDataset(self.data, num_obs=256, num_gt=512, train=True)
        x0 = tr[0]["feats"].clone()
        tr.set_epoch(1)
        self.assertFalse(torch.equal(x0, tr[0]["feats"]))

    def test_model_shapes_mask_and_losses(self):
        torch.manual_seed(0)
        net = CompletionNet(num_inferred=128, global_dim=256)
        ds = CompletionDataset(self.data, num_obs=256, num_gt=512, train=False)
        b = {k: torch.stack([ds[i][k] for i in range(4)]) for k in ds[0]}
        out = net(b["feats"], b["obs"], b["obs_mask"])
        self.assertEqual(tuple(out["p_inf"].shape), (4, 128, 3))
        self.assertTrue(torch.all(out["sigma"] > 0))
        # masked points must not influence the encoding
        feats2 = b["feats"].clone()
        mask = b["obs_mask"].clone()
        feats2[:, -10:] = 100.0
        mask[:, -10:] = False
        torch.testing.assert_close(net.encode(b["feats"][:, :-10]), net.encode(feats2, mask))
        losses = completion_losses(b["obs"], b["obs_mask"], out["p_inf"], b["gt"], b["hidden"], out["sigma"])
        for k in ("cd", "hidden", "nll", "total"):
            self.assertTrue(torch.isfinite(losses[k]), k)
        losses["total"].backward()
        self.assertIsNotNone(net.decoder[0].weight.grad)

    def test_sigma_detached_from_geometry(self):
        torch.manual_seed(0)
        net = CompletionNet(num_inferred=64, global_dim=128, detach_sigma=True)
        ds = CompletionDataset(self.data, num_obs=128, num_gt=256, train=False)
        b = {k: torch.stack([ds[i][k] for i in range(2)]) for k in ds[0]}
        out = net(b["feats"], b["obs"], b["obs_mask"])
        out["sigma"].sum().backward()
        self.assertIsNone(net.decoder[0].weight.grad)
        self.assertIsNone(net.enc1[0].weight.grad)
        self.assertIsNotNone(net.sigma_head[0].weight.grad)

    def test_nearest_distance(self):
        a = torch.tensor([[[0.0, 0, 0], [1, 0, 0]]])
        b = torch.tensor([[[0.0, 0, 0.5], [5, 0, 0]]])
        torch.testing.assert_close(nearest_distance(a, b), torch.tensor([[0.5, np.sqrt(1.25)]], dtype=torch.float32))
        torch.testing.assert_close(nearest_distance(a, b, torch.tensor([[False, True]])), torch.tensor([[5.0, 4.0]]))

    def test_loss_ignores_copying_visible(self):
        """Inferred points copied from the visible half leave the hidden loss high."""
        ds = CompletionDataset(self.data, num_obs=1024, num_gt=2048, train=False)
        it = ds[0]
        b = {k: v[None] for k, v in it.items()}
        copy = b["obs"][:, :512]
        hidden_pts = b["gt"][b["hidden"]][None, :512]
        l_copy = completion_losses(b["obs"], b["obs_mask"], copy, b["gt"], b["hidden"])
        l_good = completion_losses(b["obs"], b["obs_mask"], hidden_pts, b["gt"], b["hidden"])
        self.assertGreater(l_copy["hidden"].item(), 5 * l_good["hidden"].item())

    def test_predict_bundle_preserves_observed(self):
        net = CompletionNet(num_inferred=64, global_dim=128)
        out = predict_bundle(net, self.data, 2, num_obs=256)
        a, bnd = self.data["obs_offsets"][2], self.data["obs_offsets"][3]
        np.testing.assert_array_equal(out["p_obs"], self.data["obs_points"][a:bnd])  # bitwise unchanged
        self.assertEqual(out["p_inf"].shape, (64, 3))
        self.assertEqual(out["u_inf"].shape, (64,))
        self.assertEqual(out["inf_freespace"].shape, (64,))

    def test_evaluate_runs(self):
        net = CompletionNet(num_inferred=64, global_dim=128)
        rep = evaluate(net, self.data, num_obs=256, batch_size=4, device="cpu")
        self.assertEqual(rep["num_samples"], 6)
        self.assertIn("cd_l1_mm", rep["geometry"])
        self.assertIn("learned", rep["uncertainty"])
        self.assertEqual(rep["per_bin"]["low"]["num_samples"], 6)

    @unittest.skipUnless(HAVE_TORCH and torch.cuda.is_available() and torch.cuda.get_device_capability() >= (7, 5),
                         "needs a CC>=7.5 GPU")
    def test_cuda_forward(self):
        net = CompletionNet(num_inferred=64, global_dim=128).cuda()
        x = torch.randn(2, 100, IN_DIM, device="cuda")
        out = net(x, x[..., :3])
        self.assertEqual(out["p_inf"].device.type, "cuda")
        self.assertEqual(tuple(out["sigma"].shape), (2, 64))


if __name__ == "__main__":
    unittest.main()
