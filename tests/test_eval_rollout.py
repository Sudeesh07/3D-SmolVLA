"""Closed-loop evaluation harness. Pure parts run anywhere; episode tests need ManiSkill,
a CC >= 7.5 CUDA GPU and the YCB assets."""

import unittest

import numpy as np

from smolvla3d.eval.rollout import RandomPolicy, summarize, to_numpy

try:
    import gymnasium as gym
    import torch
    from mani_skill import ASSET_DIR

    import smolvla3d.envs.ouapick  # noqa: F401
    from smolvla3d.eval.rollout import ExpertPolicy, run_episode

    ENV_AVAILABLE = (torch.cuda.is_available() and torch.cuda.get_device_capability() >= (7, 5)
                     and (ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json").exists())
except ImportError:
    ENV_AVAILABLE = False


class TestRolloutPure(unittest.TestCase):
    def test_to_numpy_copies_and_drops_batch(self):
        src = np.arange(6, dtype=np.float32).reshape(1, 6)
        out = to_numpy({"a": src, "b": {"c": src}})
        self.assertEqual(out["a"].shape, (6,))
        src[0, 0] = 99.0
        self.assertEqual(out["a"][0], 0.0)
        self.assertEqual(out["b"]["c"][0], 0.0)

    def test_random_policy_seeded(self):
        p = RandomPolicy()
        p.reset(None, 5)
        a = [p.act(None) for _ in range(3)]
        p.reset(None, 5)
        b = [p.act(None) for _ in range(3)]
        np.testing.assert_array_equal(np.stack(a), np.stack(b))
        self.assertEqual(a[0].shape, (7,))
        self.assertTrue(np.all(np.abs(np.stack(a)) <= 1.0))
        p.reset(None, 6)
        self.assertFalse(np.array_equal(p.act(None), a[0]))

    def test_summarize(self):
        base = dict(success=False, clean_success=False, grasp_success=False, collided=False,
                    disturbed=False, steps=150, policy_latency_ms_mean=1.0)
        recs = [dict(base, success=True, clean_success=True, grasp_success=True, failure=None),
                dict(base, grasp_success=True, failure="dropped"),
                dict(base, collided=True, failure="never_grasped"),
                dict(base, failure="never_grasped")]
        s = summarize(recs)
        self.assertEqual(s["episodes"], 4)
        self.assertEqual(s["success"]["k"], 1)
        self.assertAlmostEqual(s["grasp_success"]["rate"], 0.5)
        self.assertEqual(s["failures"], {"dropped": 1, "never_grasped": 2})
        lo, hi = s["success"]["wilson95"]
        self.assertTrue(0.0 < lo < 0.25 < hi < 1.0)


@unittest.skipUnless(ENV_AVAILABLE, "needs mani_skill, a CC>=7.5 CUDA GPU and YCB assets")
class TestRolloutEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = gym.make("OUAPickClutter-v0", obs_mode="none", control_mode="pd_ee_delta_pose")

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_expert_succeeds_and_matches_rerun(self):
        # seed 1000: a clean expert success
        a = run_episode(self.env, ExpertPolicy(), 1000)
        b = run_episode(self.env, ExpertPolicy(), 1000)
        self.assertTrue(a["success"] and a["grasp_success"] and a["clean_success"])
        self.assertIsNone(a["failure"])
        for k in ("success", "steps", "final_lift", "max_nontarget_displacement"):
            self.assertEqual(a[k], b[k], k)

    def test_random_fails_and_runs_to_truncation(self):
        r = run_episode(self.env, RandomPolicy(), 1000)
        self.assertFalse(r["success"])
        self.assertTrue(r["truncated"])
        self.assertEqual(r["steps"], 150)
        self.assertIsNotNone(r["failure"])


if __name__ == "__main__":
    unittest.main()
