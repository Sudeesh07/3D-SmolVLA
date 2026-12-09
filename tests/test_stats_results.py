"""Evaluation statistics, parquet result tables, latency harness and the --smoke helper."""

import argparse
import os
import tempfile
import time
import unittest

import numpy as np

from smolvla3d.eval.latency import measure_latency
from smolvla3d.eval.stats import bootstrap_ci, paired_bootstrap, wilson_interval
from smolvla3d.utils.run_info import add_smoke_flag, apply_smoke, git_info

try:
    import pandas as pd  # noqa: F401
    import pyarrow  # noqa: F401

    from smolvla3d.eval.results import paired_comparison, rate_table, read_table, write_table
    HAVE_PARQUET = True
except ImportError:
    HAVE_PARQUET = False


class TestWilson(unittest.TestCase):
    def test_known_values(self):
        # closed form, z = 1.959964: 5/10 -> centre 0.5, half-width 0.2634
        lo, hi = wilson_interval(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=4)
        self.assertAlmostEqual(hi, 0.7634, places=4)
        lo, hi = wilson_interval(0, 10)  # zero successes: lower bound 0, upper z^2/(n+z^2)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 1.959964 ** 2 / (10 + 1.959964 ** 2), places=5)
        lo, hi = wilson_interval(10, 10)
        self.assertEqual(hi, 1.0)

    def test_edge_cases(self):
        self.assertTrue(all(np.isnan(wilson_interval(0, 0))))
        with self.assertRaises(ValueError):
            wilson_interval(3, 2)
        a = wilson_interval(50, 100)
        b = wilson_interval(500, 1000)
        self.assertLess(b[1] - b[0], a[1] - a[0])  # more episodes, narrower interval
        lo90, hi90 = wilson_interval(5, 10, confidence=0.90)
        self.assertGreater(lo90, 0.2366)

    def test_coverage_simulation(self):
        rng = np.random.default_rng(0)
        p, n = 0.3, 40
        hits = 0
        for _ in range(2000):
            lo, hi = wilson_interval(int(rng.binomial(n, p)), n)
            hits += lo <= p <= hi
        self.assertGreater(hits / 2000, 0.92)  # nominal 95 %


class TestBootstrap(unittest.TestCase):
    def test_bootstrap_ci_contains_mean_and_is_seeded(self):
        x = np.random.default_rng(1).normal(2.0, 1.0, 400)
        a = bootstrap_ci(x, n_boot=2000, seed=3)
        b = bootstrap_ci(x, n_boot=2000, seed=3)
        self.assertEqual(a, b)
        self.assertLess(a["ci_lo"], x.mean())
        self.assertGreater(a["ci_hi"], x.mean())
        self.assertAlmostEqual(a["ci_hi"] - a["ci_lo"], 2 * 1.96 / np.sqrt(400), delta=0.05)

    def test_paired_detects_real_difference(self):
        rng = np.random.default_rng(0)
        a = rng.binomial(1, 0.4, 300)
        b = np.maximum(a, rng.binomial(1, 0.3, 300))  # b succeeds whenever a does, plus more
        r = paired_bootstrap(a, b, n_boot=4000, seed=0)
        self.assertGreater(r["mean_diff"], 0.1)
        self.assertGreater(r["ci_lo"], 0)
        self.assertLess(r["p_value"], 0.01)

    def test_paired_null(self):
        a = np.random.default_rng(0).binomial(1, 0.5, 200)
        r = paired_bootstrap(a, a.copy(), n_boot=1000, seed=0)
        self.assertEqual(r["mean_diff"], 0.0)
        self.assertEqual(r["p_value"], 1.0)

    def test_pairing_reduces_variance(self):
        rng = np.random.default_rng(2)
        hard = rng.binomial(1, 0.5, 400)  # shared episode difficulty
        a = hard * rng.binomial(1, 0.9, 400)
        b = hard * rng.binomial(1, 0.95, 400)
        paired = paired_bootstrap(a, b, n_boot=4000, seed=0)
        rng2 = np.random.default_rng(0)
        unpaired = [b[rng2.integers(0, 400, 400)].mean() - a[rng2.integers(0, 400, 400)].mean() for _ in range(4000)]
        self.assertLess(paired["ci_hi"] - paired["ci_lo"], np.quantile(unpaired, 0.975) - np.quantile(unpaired, 0.025))

    def test_stratified_keeps_counts(self):
        a = np.array([0, 0, 0, 0, 1, 1, 1, 1], float)
        b = np.array([1, 1, 1, 1, 1, 1, 1, 1], float)
        strata = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        r = paired_bootstrap(a, b, n_boot=500, seed=0, strata=strata)
        # within each stratum the difference is constant, so every replicate equals the observed mean
        self.assertAlmostEqual(r["ci_lo"], 0.5)
        self.assertAlmostEqual(r["ci_hi"], 0.5)
        with self.assertRaises(ValueError):
            paired_bootstrap(a, b[:3])


@unittest.skipUnless(HAVE_PARQUET, "pandas + pyarrow not installed in this env")
class TestResults(unittest.TestCase):
    def rows(self):
        rng = np.random.default_rng(0)
        rows = []
        for seed in range(50000, 50040):
            hard = rng.random() < 0.3
            for cfg, p in (("E0", 0.5), ("E1", 0.7)):
                rows.append(dict(config=cfg, seed=seed, bin="high" if hard else "low",
                                 success=bool(rng.random() < (p / 2 if hard else p)), lift=np.float32(0.1),
                                 scene=["a", "b"]))
        return rows

    def test_roundtrip_metadata_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sub", "episodes.parquet")
            write_table(self.rows(), path, dict(config={"lr": 1e-4}, git_commit="abc", smoke=True))
            df, meta = read_table(path)
            self.assertEqual(len(df), 80)
            self.assertEqual(meta["git_commit"], "abc")
            self.assertTrue(meta["smoke"])
            self.assertEqual(df["scene"].iloc[0], '["a", "b"]')  # lists stored as JSON strings
            with self.assertRaises(FileExistsError):
                write_table(self.rows(), path, {})

    def test_rate_table_and_paired_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "e.parquet")
            write_table(self.rows(), path, {})
            df, _ = read_table(path)
        rates = rate_table(df, "success", ["config", "bin"])
        self.assertEqual(len(rates), 4)
        for r in rates:
            self.assertLessEqual(r["ci_lo"], r["rate"])
            self.assertGreaterEqual(r["ci_hi"], r["rate"])
        self.assertEqual(sum(r["n"] for r in rates), 80)
        cmp = paired_comparison(df, "success", "config", "E0", "E1", pair_on=["seed"], strata_col="bin", n_boot=500)
        self.assertEqual(cmp["n"], 40)
        self.assertEqual(cmp["unpaired_dropped"], 0)
        exp = df[df.config == "E1"].success.mean() - df[df.config == "E0"].success.mean()
        self.assertAlmostEqual(cmp["mean_diff"], exp)
        with self.assertRaises(ValueError):
            rate_table(df, "lift", ["config"])  # not binary


class TestLatencyAndSmoke(unittest.TestCase):
    def test_cpu_latency(self):
        r = measure_latency(lambda: time.sleep(0.002), warmup=2, iters=10, device="cpu")
        self.assertEqual(r["n"], 10)
        self.assertGreaterEqual(r["min_ms"], 1.9)
        self.assertLess(r["median_ms"], 50)
        self.assertEqual(r["timer"], "perf_counter")
        with self.assertRaises(ValueError):
            measure_latency(lambda: None, iters=0, device="cpu")

    def test_cuda_latency(self):
        try:
            import torch
        except ImportError:
            self.skipTest("no torch")
        if not torch.cuda.is_available():
            self.skipTest("no CUDA device")
        x = torch.randn(512, 512, device="cuda")
        r = measure_latency(lambda: x @ x, warmup=3, iters=20, device="cuda")
        self.assertEqual(r["timer"], "cuda_events")
        self.assertGreater(r["mean_ms"], 0)

    def test_smoke_helper(self):
        p = argparse.ArgumentParser()
        p.add_argument("--num", type=int, default=100)
        add_smoke_flag(p)
        args = p.parse_args(["--num", "500"])
        self.assertEqual(apply_smoke(args, num=3), {})
        self.assertEqual(args.num, 500)
        args = p.parse_args(["--num", "500", "--smoke"])
        self.assertEqual(apply_smoke(args, num=3), {"num": [500, 3]})
        self.assertEqual(args.num, 3)
        with self.assertRaises(AttributeError):
            apply_smoke(args, nope=1)

    def test_git_info(self):
        info = git_info()
        self.assertIn("git_commit", info)
        if info["git_commit"] == "unknown":
            self.skipTest("not a git checkout with a commit (e.g. a source archive)")
        self.assertEqual(len(info["git_commit"]), 40)


if __name__ == "__main__":
    unittest.main()
