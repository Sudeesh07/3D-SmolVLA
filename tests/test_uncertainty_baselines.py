"""Isotonic calibration, signal comparison and MC-dropout on synthetic data with known error."""

import unittest

import numpy as np

from smolvla3d.uncertainty.calibration import calibration_error
from smolvla3d.uncertainty.compare import compare_signals, scene_split
from smolvla3d.uncertainty.isotonic import (
    ConfidenceCalibrator,
    IsotonicMap,
    QuantileRecalibrator,
    binary_reliability,
    exponential_pit,
    fit_isotonic,
)

try:
    import torch

    from smolvla3d.completion.model import CompletionNet, mc_dropout_predict
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def synthetic(n_scenes=200, per_scene=500, seed=0, miscal=3.0):
    """Errors d ~ Exponential(true_sigma); the 'predicted' sigma is miscalibrated by a
    monotone distortion (sigma_pred = true_sigma**1.0 / miscal), so it ranks errors
    perfectly in expectation but its raw scale is wrong."""
    rng = np.random.default_rng(seed)
    true_sigma = rng.uniform(0.0005, 0.01, n_scenes * per_scene)
    d = rng.exponential(true_sigma)
    scenes = np.repeat(np.arange(n_scenes), per_scene)
    return d, true_sigma, true_sigma / miscal, scenes, rng


class TestIsotonic(unittest.TestCase):
    def test_pav_known_example(self):
        m = fit_isotonic([1, 2, 3, 4, 5], [1, 3, 2, 4, 3.5])
        np.testing.assert_allclose(m.y, [1, 2.5, 2.5, 3.75, 3.75])
        self.assertTrue(np.all(np.diff(m.y) >= 0))
        np.testing.assert_allclose(m([0, 1.5, 10]), [1, 1.75, 3.75])  # constant beyond the ends

    def test_ties_and_weights(self):
        m = fit_isotonic([1, 1, 2], [0, 1, 2], weights=[3, 1, 1])
        np.testing.assert_allclose(m.y, [0.25, 2.0])

    def test_decreasing_and_roundtrip(self):
        x = np.linspace(0, 1, 50)
        m = fit_isotonic(x, 1 - x + 0.01 * np.sin(40 * x), increasing=False)
        self.assertTrue(np.all(np.diff(m(np.linspace(0, 1, 200))) <= 1e-12))
        m2 = IsotonicMap.from_dict(m.to_dict())
        np.testing.assert_allclose(m(x), m2(x))

    def test_monotone_input_unchanged(self):
        x = np.arange(10.0)
        np.testing.assert_allclose(fit_isotonic(x, x ** 2)(x), x ** 2)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            fit_isotonic([], [])
        with self.assertRaises(ValueError):
            fit_isotonic([0, np.nan], [0, 1])


class TestCalibrators(unittest.TestCase):
    def test_quantile_recalibration_fixes_overconfidence(self):
        d, _, sigma_pred, scenes, _ = synthetic()
        cal = scene_split(scenes, seed=0)
        self.assertGreater(calibration_error(d[~cal], sigma_pred[~cal]), 0.15)  # raw: badly overconfident
        q = QuantileRecalibrator.fit(d[cal], sigma_pred[cal])
        self.assertLess(q.calibration_error(d[~cal], sigma_pred[~cal]), 0.01)
        # calibrated 90 % quantile covers ~90 % of held-out errors
        self.assertAlmostEqual(np.mean(d[~cal] <= q.quantile(sigma_pred[~cal], 0.9)), 0.9, delta=0.01)

    def test_calibrated_input_stays_calibrated(self):
        d, true_sigma, _, scenes, _ = synthetic(seed=1)
        cal = scene_split(scenes)
        q = QuantileRecalibrator.fit(d[cal], true_sigma[cal])
        u = q.calibrated_pit(d[~cal], true_sigma[~cal])
        np.testing.assert_allclose(np.quantile(u, [0.25, 0.5, 0.75]), [0.25, 0.5, 0.75], atol=0.01)
        np.testing.assert_allclose(exponential_pit([0.0, np.inf], [1.0, 1.0]), [0.0, 1.0])

    def test_confidence_calibrator_matches_true_probability(self):
        d, true_sigma, sigma_pred, scenes, _ = synthetic(seed=2)
        tau = 0.003
        cal = scene_split(scenes)
        cc = ConfidenceCalibrator.fit(sigma_pred[cal], d[cal], tau=tau)
        p = cc(sigma_pred[~cal])
        true_p = 1 - np.exp(-tau / true_sigma[~cal])  # known P(d <= tau)
        self.assertLess(np.mean(np.abs(p - true_p)), 0.03)
        self.assertTrue(np.all((p >= 0) & (p <= 1)))
        rel = binary_reliability(p, d[~cal] <= tau)
        base = binary_reliability(np.full(len(p), np.mean(d[cal] <= tau)), d[~cal] <= tau)
        self.assertLess(rel["ece"], 0.02)
        self.assertLess(rel["brier"], base["brier"])  # informative signal beats the base rate

    def test_reliability_known(self):
        rel = binary_reliability([0.1, 0.1, 0.9, 0.9], [0, 1, 1, 1], n_bins=10)
        self.assertAlmostEqual(rel["ece"], 0.5 * 0.4 + 0.5 * 0.1)
        self.assertAlmostEqual(rel["brier"], (0.01 + 0.81 + 0.01 + 0.01) / 4)
        with self.assertRaises(ValueError):
            binary_reliability([1.2], [1])


class TestCompare(unittest.TestCase):
    def test_scene_split_disjoint(self):
        scenes = np.repeat(np.arange(10), 5)
        cal = scene_split(scenes, seed=3)
        self.assertEqual(len(set(scenes[cal]) & set(scenes[~cal])), 0)
        self.assertEqual(cal.sum(), 25)
        with self.assertRaises(ValueError):
            scene_split(np.zeros(4))

    def test_ranks_signals_correctly(self):
        d, true_sigma, sigma_pred, scenes, rng = synthetic(n_scenes=100, per_scene=400, seed=4)
        signals = dict(good=sigma_pred, noise=rng.uniform(0.001, 0.01, len(d)), zero=np.zeros(len(d)))
        groups = np.where(true_sigma > 0.005, "high", "low")
        r = compare_signals(d, signals, scenes, tau=0.003, groups=groups, max_fit_points=20000)
        good, noise = r["signals"]["good"]["all"], r["signals"]["noise"]["all"]
        self.assertGreater(good["spearman"], 0.3)
        self.assertAlmostEqual(noise["spearman"], 0.0, delta=0.02)
        self.assertLess(good["ause"], noise["ause"])
        self.assertLess(good["recal_coverage_ece"], good["raw_coverage_ece"])
        self.assertLess(good["conf_brier"], r["base_rate"]["brier"])
        # an uninformative signal cannot beat the base rate by more than noise
        self.assertGreater(noise["conf_brier"], r["base_rate"]["brier"] - 1e-3)
        self.assertIn("high", r["signals"]["good"])
        self.assertTrue(any(row["signal"] == "zero" for row in r["rows"]))  # zero scores are floored, not rejected
        self.assertEqual(r["split"]["calib_scenes"] + r["split"]["eval_scenes"], 100)


@unittest.skipUnless(HAVE_TORCH, "torch not available")
class TestMCDropout(unittest.TestCase):
    def test_dropout_zero_is_original_architecture(self):
        a, b = CompletionNet(num_inferred=64), CompletionNet(num_inferred=64, dropout=0.0)
        self.assertEqual(list(a.state_dict()), list(b.state_dict()))
        with self.assertRaises(ValueError):
            mc_dropout_predict(a, torch.zeros(1, 32, 7), torch.zeros(1, 32, 3))

    def test_mc_dropout_outputs(self):
        torch.manual_seed(0)
        m = CompletionNet(num_inferred=64, dropout=0.2)
        self.assertEqual(sum(isinstance(x, torch.nn.Dropout) for x in m.modules()), 2)
        feats = torch.randn(2, 32, 7)
        obs = feats[..., :3]
        det = m.eval()(feats, obs)
        rng_before = torch.random.get_rng_state()
        out = mc_dropout_predict(m, feats, obs, num_samples=6, seed=1)
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))  # global RNG untouched
        self.assertFalse(m.training)
        torch.testing.assert_close(out["p_inf"], det["p_inf"])  # geometry = deterministic pass
        self.assertEqual(out["mc_sigma"].shape, (2, 64))
        self.assertTrue(torch.all(out["mc_sigma"] > 0))
        again = mc_dropout_predict(m, feats, obs, num_samples=6, seed=1)
        torch.testing.assert_close(out["mc_sigma"], again["mc_sigma"])  # seeded
        other = mc_dropout_predict(m, feats, obs, num_samples=6, seed=2)
        self.assertFalse(torch.allclose(out["mc_sigma"], other["mc_sigma"]))


if __name__ == "__main__":
    unittest.main()
