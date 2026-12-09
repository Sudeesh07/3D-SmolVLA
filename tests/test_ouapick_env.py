"""OUAPick env tests. Need ManiSkill, a CUDA GPU with CC >= 7.5 and the YCB assets.

Success/collision bookkeeping is tested with a stubbed grasp detector and teleported
objects; real grasps are exercised by the scripted expert tests.
"""

import os
import subprocess
import sys
import unittest

import numpy as np

try:
    import gymnasium as gym
    import torch
    from mani_skill import ASSET_DIR
    from mani_skill.utils.structs import Pose

    import smolvla3d.envs.ouapick  # noqa: F401  (registers envs)
    from smolvla3d.envs.object_sets import OBJECT_SETS

    AVAILABLE = (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() >= (7, 5)
        and (ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json").exists()
    )
except ImportError:
    AVAILABLE = False

SKIP_REASON = "needs mani_skill, a CC>=7.5 CUDA GPU and YCB assets"
_GPU_SUBPROCESS_FLAG = "SMOLVLA3D_GPU_TEST_SUBPROCESS"


def make(env_id="OUAPickClutter-v0", **kwargs):
    kwargs.setdefault("obs_mode", "state")
    kwargs.setdefault("control_mode", "pd_ee_delta_pose")
    return gym.make(env_id, **kwargs)


def snapshot(u):
    return (
        [list(m) for m in u.scene_model_ids],
        u.target_idx.cpu().tolist(),
        list(u.instructions),
        u.init_obj_pos.cpu().numpy().copy(),
    )


@unittest.skipUnless(AVAILABLE, SKIP_REASON)
class TestOUAPickReset(unittest.TestCase):
    def test_seed_determinism(self):
        env = make()
        u = env.unwrapped
        try:
            env.reset(seed=7)
            a = snapshot(u)
            env.reset(seed=8)
            c = snapshot(u)
            env.reset(seed=7)
            b = snapshot(u)
        finally:
            env.close()
        self.assertEqual(a[:3], b[:3])
        np.testing.assert_allclose(a[3], b[3], atol=1e-6)
        self.assertFalse(a[:3] == c[:3] and np.allclose(a[3], c[3]))

    def test_reset_state(self):
        env = make()
        u = env.unwrapped
        try:
            _, info = env.reset(seed=0)
            self.assertEqual(len(u.scene_model_ids[0]), 5)
            self.assertEqual(len(set(u.scene_model_ids[0])), 5)
            tgt = int(u.target_idx[0])
            self.assertTrue(0 <= tgt < 5)
            self.assertEqual(u.instructions[0], f"pick up the {OBJECT_SETS['v1'].names[u.scene_model_ids[0][tgt]]}")
            for key in ("success", "collided", "disturbed", "is_lifted"):
                self.assertFalse(bool(info[key][0]), key)
            self.assertEqual(int(info["hold_counter"][0]), 0)
            # objects spawned just above their resting height
            np.testing.assert_allclose(
                u.init_obj_pos[0, :, 2].cpu().numpy(), u.object_zs[0].cpu().numpy() + 1e-3, atol=1e-5
            )
        finally:
            env.close()

    def test_target_visible_in_segmentation(self):
        env = make(obs_mode="rgb+depth+segmentation")
        u = env.unwrapped
        try:
            visible = 0
            for seed in range(5):
                obs, _ = env.reset(seed=seed)
                seg = obs["sensor_data"]["base_camera"]["segmentation"][0, ..., 0]
                visible += int((seg == u.target_segmentation_ids()[0]).any())
            # occlusion can hide a target completely, but not in most seeds
            self.assertGreaterEqual(visible, 3)
        finally:
            env.close()

    def test_cameras(self):
        env = make(obs_mode="rgb", camera_res=96)
        try:
            obs, _ = env.reset(seed=0)
            static = ("base_camera", "left_camera", "right_camera")
            self.assertEqual(env.unwrapped.static_cameras, static)
            self.assertEqual(set(obs["sensor_data"]), set(static) | {"hand_camera"})
            for cam in static + ("hand_camera",):
                self.assertEqual(tuple(obs["sensor_data"][cam]["rgb"].shape), (1, 96, 96, 3))
            # base_camera is ManiSkill's stock YCB-task view: eye (0.3, 0, 0.6) in the world frame
            c2w = obs["sensor_param"]["base_camera"]["cam2world_gl"][0].cpu().numpy()
            np.testing.assert_allclose(c2w[:3, 3], [0.3, 0.0, 0.6], atol=1e-5)
            fixed0 = {c: obs["sensor_param"][c]["extrinsic_cv"].clone() for c in static}
            hand0 = obs["sensor_param"]["hand_camera"]["extrinsic_cv"].clone()
            action = np.zeros(env.action_space.shape, dtype=np.float32)
            action[2] = -1.0  # move the hand down
            for _ in range(5):
                obs, *_ = env.step(action)
            for c in static:
                self.assertTrue(torch.allclose(obs["sensor_param"][c]["extrinsic_cv"], fixed0[c]), c)
            self.assertFalse(torch.allclose(obs["sensor_param"]["hand_camera"]["extrinsic_cv"], hand0, atol=1e-3))
        finally:
            env.close()

    def test_extra_cameras_optional(self):
        env = make(obs_mode="rgb", camera_res=64, extra_cameras={})
        try:
            obs, _ = env.reset(seed=0)
            self.assertEqual(set(obs["sensor_data"]), {"base_camera", "hand_camera"})
        finally:
            env.close()

    def test_targets_always_eligible_and_distractors_appear(self):
        env = make()
        u = env.unwrapped
        targets = OBJECT_SETS["v1"].target_ids
        seen_distractor = False
        try:
            for seed in range(15):
                env.reset(seed=seed)
                self.assertIn(u.target_model_ids()[0], targets)
                seen_distractor |= any(m not in targets for m in u.scene_model_ids[0])
        finally:
            env.close()
        self.assertTrue(seen_distractor)

    def test_target_slot_keeps_the_scene(self):
        # several targets per layout: forcing another eligible slot changes only the target and instruction
        for kwargs in (dict(num_objects=8), dict(num_objects=8, layout_mode="near_target")):
            env = make(**kwargs)
            u = env.unwrapped
            try:
                for seed in range(3):
                    env.reset(seed=seed)
                    ref = snapshot(u)
                    qpos = u.agent.robot.get_qpos().cpu().numpy().copy()
                    default = int(u.default_target_idx[0])
                    self.assertEqual(default, ref[1][0])
                    eligible = u.eligible_target_slots()
                    self.assertGreater(len(eligible), 1)
                    instructions = set()
                    for slot in eligible:
                        env.reset(seed=seed, options={"target_slot": slot})
                        got = snapshot(u)
                        self.assertEqual(got[0], ref[0])
                        np.testing.assert_array_equal(got[3], ref[3])
                        np.testing.assert_array_equal(u.agent.robot.get_qpos().cpu().numpy(), qpos)
                        self.assertEqual(got[1], [slot])
                        self.assertEqual(int(u.default_target_idx[0]), default)
                        if slot == default:
                            self.assertEqual(got[2], ref[2])
                        instructions.add(got[2][0])
                    self.assertEqual(len(instructions), len(eligible))
                    ineligible = [j for j in range(len(ref[0][0])) if j not in eligible]
                    if ineligible:
                        with self.assertRaises(ValueError):
                            env.reset(seed=seed, options={"target_slot": ineligible[0]})
            finally:
                env.close()

    def test_single_variant(self):
        env = make("OUAPickSingle-v0")
        u = env.unwrapped
        try:
            for seed in range(5):
                env.reset(seed=seed)
                self.assertEqual(len(u.scene_model_ids[0]), 1)
                self.assertEqual(int(u.target_idx[0]), 0)
                self.assertIn(u.scene_model_ids[0][0], OBJECT_SETS["v1"].target_ids)
        finally:
            env.close()


@unittest.skipUnless(AVAILABLE, SKIP_REASON)
class TestOUAPickParallel(unittest.TestCase):
    def test_gpu_two_envs_independent_targets(self):
        if os.environ.get(_GPU_SUBPROCESS_FLAG) != "1":
            # GPU PhysX can only be enabled before any CPU PhysX use in a process, and other test
            # modules create CPU-sim envs first, so this test always runs in a fresh interpreter.
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            res = subprocess.run(
                [sys.executable, "-m", "unittest", "tests.test_ouapick_env.TestOUAPickParallel"],
                cwd=root, env={**os.environ, _GPU_SUBPROCESS_FLAG: "1"}, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr[-4000:])
            return
        env = make(num_envs=2, sim_backend="physx_cuda")
        u = env.unwrapped
        try:
            env.reset(seed=[3, 4])
            first = snapshot(u)
            env.reset(seed=[3, 4])
            second = snapshot(u)
            self.assertEqual(first[1:3], second[1:3])
            np.testing.assert_allclose(first[3], second[3], atol=1e-5)
            seg_ids = u.target_segmentation_ids().cpu().tolist()
            for i in range(2):
                tgt = int(u.target_idx[i])
                self.assertEqual(seg_ids[i], int(u.obj_slots[tgt].per_scene_id[i]))
                name = OBJECT_SETS["v1"].names[u.scene_model_ids[i][tgt]]
                self.assertEqual(u.instructions[i], f"pick up the {name}")
            _, _, _, _, info = env.step(torch.zeros(env.action_space.shape))
            self.assertEqual(tuple(info["success"].shape), (2,))
        finally:
            env.close()


@unittest.skipUnless(AVAILABLE, SKIP_REASON)
class TestOUAPickTaskLogic(unittest.TestCase):
    def setUp(self):
        self.env = make()
        self.u = self.env.unwrapped
        self.env.reset(seed=1)
        self.zero = np.zeros(self.env.action_space.shape, dtype=np.float32)
        self.tgt = int(self.u.target_idx[0])

    def tearDown(self):
        self.env.close()

    def stub_grasp(self, grasped: bool):
        target_slot = self.u.obj_slots[self.tgt]
        self.u.agent.is_grasping = lambda obj, *a, **k: torch.full(
            (1,), grasped and obj is target_slot, dtype=torch.bool, device=self.u.device
        )

    def place(self, slot_idx, xyz):
        slot = self.u.obj_slots[slot_idx]
        slot.set_pose(Pose.create_from_pq(p=torch.tensor([xyz], dtype=torch.float32), q=slot.pose.q))
        slot.set_linear_velocity(torch.zeros(1, 3))
        slot.set_angular_velocity(torch.zeros(1, 3))

    def lifted_xyz(self, height):
        p = self.u.init_obj_pos[0, self.tgt].cpu().numpy().copy()
        p[0] += 0.3  # move away from the clutter so nothing else is touched
        p[2] += height
        return p.tolist()

    def test_success_after_hold_steps(self):
        self.stub_grasp(True)
        hold = self.u.hold_steps
        for t in range(1, hold + 1):
            self.place(self.tgt, self.lifted_xyz(0.15))
            _, _, terminated, _, info = self.env.step(self.zero)
            self.assertEqual(int(info["hold_counter"][0]), t)
            self.assertEqual(bool(info["success"][0]), t >= hold)
        self.assertTrue(bool(terminated[0]))

    def test_counter_resets_when_condition_breaks(self):
        self.stub_grasp(True)
        for _ in range(3):
            self.place(self.tgt, self.lifted_xyz(0.15))
            self.env.step(self.zero)
        self.place(self.tgt, self.lifted_xyz(0.05))  # below lift_height
        _, _, _, _, info = self.env.step(self.zero)
        self.assertEqual(int(info["hold_counter"][0]), 0)

    def test_no_success_without_grasp(self):
        self.stub_grasp(False)
        for _ in range(self.u.hold_steps + 2):
            self.place(self.tgt, self.lifted_xyz(0.15))
            _, _, _, _, info = self.env.step(self.zero)
        self.assertFalse(bool(info["success"][0]))
        self.assertEqual(int(info["hold_counter"][0]), 0)

    def test_repeated_evaluate_does_not_double_count(self):
        self.stub_grasp(True)
        self.place(self.tgt, self.lifted_xyz(0.15))
        self.env.step(self.zero)
        for _ in range(5):
            info = self.u.evaluate()
        self.assertEqual(int(info["hold_counter"][0]), 1)

    def test_robot_contact_with_non_target_is_collision(self):
        other = (self.tgt + 1) % self.u.num_objects
        tcp = self.u.agent.tcp.pose.p[0].cpu().numpy()
        _, _, _, _, info = self.env.step(self.zero)
        self.assertFalse(bool(info["collided"][0]))
        for _ in range(3):
            self.place(other, tcp.tolist())  # overlap the gripper -> contact forces
            _, _, _, _, info = self.env.step(self.zero)
        self.assertTrue(bool(info["collided"][0]))
        self.assertTrue(bool(info["disturbed"][0]))  # it was also moved far from its start

    def test_robot_contact_with_target_is_not_collision(self):
        tcp = self.u.agent.tcp.pose.p[0].cpu().numpy()
        for _ in range(3):
            self.place(self.tgt, tcp.tolist())
            _, _, _, _, info = self.env.step(self.zero)
        self.assertFalse(bool(info["collided"][0]))


if __name__ == "__main__":
    unittest.main()
