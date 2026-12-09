"""Noise injection for DART-style demos (smolvla3d.experts.action_noise). numpy only."""

import unittest

import numpy as np

from smolvla3d.experts.action_noise import check_config, noise_rng, perturb

CFG = dict(phases=["pregrasp", "descend"], prob=1.0, sigma=[0.15, 0.15, 0.05, 0.0, 0.0, 0.5], min_height_m=0.02,
           seed_offset=77)


class TestPerturb(unittest.TestCase):
    def test_perturbs_translation_and_yaw_only(self):
        a = np.array([0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 1.0], np.float32)
        out, hit = perturb(a, "pregrasp", 0.1, CFG, noise_rng(CFG, 5, 0))
        self.assertTrue(hit)
        self.assertNotEqual(out[0], a[0])
        self.assertEqual(out[3], a[3])  # sigma 0: roll / pitch untouched
        self.assertEqual(out[4], a[4])
        self.assertEqual(out[6], 1.0)  # gripper never perturbed

    def test_no_noise_outside_phases_or_near_grasp(self):
        a = np.full(7, 0.2, np.float32)
        for phase, height in (("close", 0.1), ("lift", 0.1), ("descend", 0.01)):
            out, hit = perturb(a, phase, height, CFG, noise_rng(CFG, 5, 0))
            self.assertFalse(hit)
            np.testing.assert_array_equal(out, a)

    def test_clipped_to_action_range(self):
        cfg = dict(CFG, sigma=[50.0] * 6)
        out, _ = perturb(np.zeros(7, np.float32), "descend", 0.1, cfg, noise_rng(cfg, 1, 2))
        self.assertTrue(np.all(np.abs(out) <= 1.0))

    def test_stream_does_not_depend_on_which_steps_were_perturbed(self):
        # the same number of draws per step: a step outside the noisy phases does not shift later noise
        a = np.zeros(7, np.float32)
        r1, r2 = noise_rng(CFG, 3, 1), noise_rng(CFG, 3, 1)
        perturb(a, "descend", 0.1, CFG, r1)
        perturb(a, "close", 0.1, CFG, r2)
        np.testing.assert_array_equal(perturb(a, "descend", 0.1, CFG, r1)[0], perturb(a, "descend", 0.1, CFG, r2)[0])

    def test_probability(self):
        cfg = dict(CFG, prob=0.3)
        rng = noise_rng(cfg, 9, 0)
        hits = [perturb(np.zeros(7, np.float32), "pregrasp", 0.1, cfg, rng)[1] for _ in range(4000)]
        self.assertAlmostEqual(np.mean(hits), 0.3, delta=0.03)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            check_config(dict(CFG, sigma=[0.1] * 7))
        with self.assertRaises(ValueError):
            check_config({k: v for k, v in CFG.items() if k != "prob"})


if __name__ == "__main__":
    unittest.main()
