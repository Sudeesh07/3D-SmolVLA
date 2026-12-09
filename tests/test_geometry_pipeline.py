"""3D pathway glue (perception.geometry_pipeline): confidence map in torch, target observation. Needs torch only."""

import unittest

import numpy as np

try:
    import torch

    from smolvla3d.perception.geometry_pipeline import TorchConfidence, target_observation, torch_interp
    from smolvla3d.uncertainty.isotonic import ConfidenceCalibrator

    AVAILABLE = True
except ImportError:
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, "needs torch")
class TestConfidence(unittest.TestCase):
    def test_interp_matches_numpy(self):
        xp, fp = np.array([0.0, 1.0, 2.5, 4.0]), np.array([1.0, 0.8, 0.3, 0.1])
        x = np.array([-1.0, 0.0, 0.5, 2.0, 3.9, 9.0])
        got = torch_interp(torch.tensor(x), torch.tensor(xp), torch.tensor(fp)).numpy()
        np.testing.assert_allclose(got, np.interp(x, xp, fp), atol=1e-6)

    def test_torch_confidence_matches_calibrator(self):
        rng = np.random.default_rng(0)
        sigma = rng.uniform(0.0005, 0.02, 5000)
        d = rng.exponential(sigma)
        cal = ConfidenceCalibrator.fit(sigma, d, tau=0.005)
        q = rng.uniform(0.0, 0.03, 400)
        got = TorchConfidence(cal.to_dict())(torch.tensor(q, dtype=torch.float32)).numpy()
        np.testing.assert_allclose(got, cal(q), atol=1e-5)
        self.assertGreater(got[q < 0.001].mean(), got[q > 0.02].mean())  # larger sigma -> lower confidence


@unittest.skipUnless(AVAILABLE, "needs torch")
class TestTargetObservation(unittest.TestCase):
    def setUp(self):
        H = W = 32
        self.K = np.tile(np.array([[30.0, 0, 16], [0, 30.0, 16], [0, 0, 1]]), (2, 1, 1))
        self.E = np.tile(np.hstack([np.eye(3), np.zeros((3, 1))]), (2, 1, 1))  # camera at the origin, looking +z
        self.depth = np.full((2, H, W), 500, np.int16)  # 0.5 m
        self.seg = np.zeros((2, H, W), np.int16)
        self.seg[:, 10:20, 10:20] = 7

    def test_points_and_shapes(self):
        o = target_observation(self.depth, self.seg, self.K, self.E, 7, num_obs=64)
        self.assertTrue(o["valid"])
        self.assertEqual(o["feats"].shape, (64, 7))
        self.assertGreater(o["n_points"], 0)
        np.testing.assert_allclose(o["obs_world"][:, 2], 0.5, atol=1e-6)
        np.testing.assert_allclose(o["feats"][:, :3].mean(0), 0.0, atol=1e-5)  # centred on the observed centroid

    def test_missing_target(self):
        o = target_observation(self.depth, self.seg, self.K, self.E, 99, num_obs=64)
        self.assertFalse(o["valid"])
        self.assertEqual(o["n_points"], 0)
        self.assertTrue(np.all(np.isfinite(o["feats"])))


if __name__ == "__main__":
    unittest.main()
