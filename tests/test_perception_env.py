"""End-to-end perception checks on live OUAPick renders (need ManiSkill, CC>=7.5 GPU, YCB assets)."""

import unittest

import numpy as np

try:
    import gymnasium as gym
    import torch
    from mani_skill import ASSET_DIR
    from scipy.spatial import cKDTree

    import smolvla3d.envs.ouapick  # noqa: F401
    from smolvla3d.data.demo_io import CAMERAS
    from smolvla3d.envs.amodal import render_views, segmentation_ids
    from smolvla3d.perception.completion_data import build_completion_sample
    from smolvla3d.perception.geometry import backproject
    from smolvla3d.perception.meshes import sample_posed_surface
    from smolvla3d.perception.occlusion import FS_FREE, FS_HIDDEN, FS_SURFACE, VISIBLE, freespace_labels

    AVAILABLE = (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() >= (7, 5)
        and (ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json").exists()
    )
except ImportError:
    AVAILABLE = False


def episode_from_obs(u, obs) -> dict:
    """Minimal one-frame episode dict in demo_io layout v2 (T = 0)."""
    ep = {"obs": {}, "camera": {}}
    for cam in CAMERAS:
        d = obs["sensor_data"][cam]
        ep["obs"][cam] = {
            "rgb": d["rgb"][0].cpu().numpy()[None],
            "depth": d["depth"][0, ..., 0].cpu().numpy()[None],
            "segmentation": d["segmentation"][0, ..., 0].cpu().numpy()[None],
        }
        p = obs["sensor_param"][cam]
        ep["camera"][cam] = {k: p[k][0].cpu().numpy()[None] for k in ("intrinsic_cv", "extrinsic_cv")}
    ep["privileged"] = {"object_poses": np.stack([s.pose.raw_pose[0].cpu().numpy() for s in u.obj_slots])[None]}
    ep["attrs"] = dict(seed=0, target_seg_id=int(u.target_segmentation_ids()[0]), target_idx=int(u.target_idx[0]),
                       target_model_id=u.target_model_ids()[0], instruction=u.instructions[0])
    return ep


@unittest.skipUnless(AVAILABLE, "needs mani_skill, a CC>=7.5 CUDA GPU and YCB assets")
class TestPerceptionOnRenders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = gym.make("OUAPickClutter-v0", obs_mode="rgb+depth+segmentation", control_mode="pd_ee_delta_pose")
        cls.u = cls.env.unwrapped

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_backprojected_target_lies_on_true_mesh(self):
        for seed in (20000, 20001, 20002):
            obs, _ = self.env.reset(seed=seed)
            tid = int(self.u.target_segmentation_ids()[0])
            surf = cKDTree(sample_posed_surface(self.u.target_model_ids()[0], self.u.target_pose()[0].cpu().numpy(), 60000))
            for cam in CAMERAS:
                d = obs["sensor_data"][cam]
                p = obs["sensor_param"][cam]
                seg = d["segmentation"][0, ..., 0].cpu().numpy()
                pts, _ = backproject(d["depth"][0, ..., 0].cpu().numpy(), p["intrinsic_cv"][0].cpu().numpy(),
                                     p["extrinsic_cv"][0].cpu().numpy(), mask=seg == tid)
                self.assertGreater(len(pts), 20, f"seed {seed} {cam}: target barely visible")
                self.assertLess(np.median(surf.query(pts)[0]), 0.0015, f"seed {seed} {cam}")

    def test_amodal_and_hidden_renders(self):
        self.env.reset(seed=20003)
        ids = segmentation_ids(self.u)
        tid, tslot = int(self.u.target_segmentation_ids()[0]), int(self.u.target_idx[0])
        before = render_views(self.u)
        amodal = render_views(self.u, hide_objects=True, hide_robot=True, keep_slot=tslot)
        no_robot = render_views(self.u, hide_robot=True)
        after = render_views(self.u)
        for cam in CAMERAS:
            seg_a = amodal[cam]["segmentation"]
            self.assertFalse(np.isin(seg_a, [i for i in ids["objects"] if i != tid] + ids["robot"]).any())
            self.assertGreaterEqual((seg_a == tid).sum(), (before[cam]["segmentation"] == tid).sum())
            self.assertFalse(np.isin(no_robot[cam]["segmentation"], ids["robot"]).any())
            # visibility is restored afterwards
            np.testing.assert_array_equal(after[cam]["segmentation"], before[cam]["segmentation"])
            np.testing.assert_array_equal(after[cam]["depth"], before[cam]["depth"])

    def test_completion_sample_consistency(self):
        obs, _ = self.env.reset(seed=20004)
        ids = segmentation_ids(self.u)
        sample = build_completion_sample(episode_from_obs(self.u, obs), 0, ids, num_complete=4096, voxel=0.0)
        self.assertEqual(sample["p_complete"].shape, (4096, 3))
        self.assertEqual(sample["complete_label_per_view"].shape, (2, 4096))
        self.assertTrue(0.05 < sample["visible_fraction"] < 0.95)
        # two independent paths must agree: complete points labelled visible lie next to observed points
        tree = cKDTree(sample["p_obs"])
        vis = sample["p_complete"][sample["complete_label"] == VISIBLE]
        self.assertLess(np.median(tree.query(vis)[0]), 0.004)
        # and observed points are on the complete surface
        self.assertLess(np.median(cKDTree(sample["p_complete"]).query(sample["p_obs"])[0]), 0.004)
        self.assertTrue(set(np.unique(sample["obs_camera"])) <= {0, 1})
        self.assertFalse(np.isin(sample["context_seg"], [ids["objects"][int(self.u.target_idx[0])]]).any())

    def test_freespace_never_contradicts_true_surface(self):
        """Sensor-only occlusion estimate vs ground truth: true geometry is never 'free'."""
        for seed in (20005, 20006):
            obs, _ = self.env.reset(seed=seed)
            ids = segmentation_ids(self.u)
            ep = episode_from_obs(self.u, obs)
            sample = build_completion_sample(ep, 0, ids, num_complete=8192, voxel=0.0)
            for v, cam in enumerate(CAMERAS):
                K = ep["camera"][cam]["intrinsic_cv"][0].astype(np.float64)
                E = ep["camera"][cam]["extrinsic_cv"][0].astype(np.float64)
                fs = freespace_labels(sample["p_complete"], ep["obs"][cam]["depth"][0], K, E, invalid_is_free=True)
                gt = sample["complete_label_per_view"][v]
                self.assertEqual(int(np.sum(fs == FS_FREE)), 0, f"seed {seed} {cam}")
                self.assertGreater(np.mean(fs[gt == VISIBLE] == FS_SURFACE), 0.99)
                hidden = (gt != VISIBLE) & (gt != 5)  # 5 = out of view
                self.assertGreater(np.mean(fs[hidden] == FS_HIDDEN), 0.99)


if __name__ == "__main__":
    unittest.main()
