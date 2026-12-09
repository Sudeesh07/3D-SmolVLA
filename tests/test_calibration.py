import unittest

import numpy as np

from smolvla3d.uncertainty.calibration import (
    calibration_error,
    coverage,
    exponential_nll,
    quantile,
    sparsification,
    spearman,
    uncertainty_report,
)


class TestCalibration(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.sigma = rng.uniform(0.001, 0.02, 200000)
        self.d = rng.exponential(self.sigma)  # errors drawn from the predicted distribution

    def test_quantile(self):
        np.testing.assert_allclose(quantile(1.0, 1 - np.exp(-1)), 1.0)
        np.testing.assert_allclose(quantile(np.array([2.0]), 0.5), [2 * np.log(2)])

    def test_calibrated_predictor(self):
        self.assertLess(calibration_error(self.d, self.sigma), 0.005)
        np.testing.assert_allclose(coverage(self.d, self.sigma, [0.5, 0.9]), [0.5, 0.9], atol=0.01)

    def test_overconfidence_detected(self):
        cov = coverage(self.d, self.sigma / 3, [0.5, 0.9])
        self.assertTrue(np.all(cov < [0.5, 0.9]))
        self.assertGreater(calibration_error(self.d, self.sigma / 3), 0.1)

    def test_nll_prefers_true_scale(self):
        true = exponential_nll(self.d, self.sigma)
        for k in (0.5, 2.0):
            self.assertLess(true, exponential_nll(self.d, self.sigma * k))
        const = exponential_nll(self.d, np.full_like(self.d, self.d.mean()))
        self.assertLess(true, const)  # informative sigma beats the best constant

    def test_spearman(self):
        x = np.arange(10.0)
        self.assertAlmostEqual(spearman(x, x ** 3), 1.0)
        self.assertAlmostEqual(spearman(x, -x), -1.0)
        self.assertAlmostEqual(spearman([1, 2, 2, 3], [1, 2, 2, 3]), 1.0)  # ties
        self.assertTrue(np.isnan(spearman(x, np.ones(10))))

    def test_sparsification(self):
        d = np.linspace(0.001, 0.01, 1000)
        perfect = sparsification(d, d)
        self.assertAlmostEqual(perfect["ause"], 0.0, places=12)
        self.assertAlmostEqual(perfect["model"][0], 1.0)
        rng = np.random.default_rng(1)
        rand = sparsification(d, rng.uniform(size=1000))
        inverted = sparsification(d, -d + 1)
        self.assertGreater(rand["ause"], 0.05)
        self.assertGreater(inverted["ause"], rand["ause"])
        self.assertTrue(np.all(np.diff(perfect["oracle"]) <= 1e-12))  # oracle curve decreases

    def test_report_and_validation(self):
        rep = uncertainty_report(self.d[:1000], self.sigma[:1000])
        self.assertEqual(rep["n"], 1000)
        self.assertGreater(rep["spearman"], 0.3)
        with self.assertRaises(ValueError):
            uncertainty_report([0.1], [0.0])
        with self.assertRaises(ValueError):
            uncertainty_report([0.1, 0.2], [0.1])


if __name__ == "__main__":
    unittest.main()
