"""Phase inference of the corrective DAgger expert (smolvla3d.experts.corrective.infer_phase). numpy + scipy only;
the simulated labelling path needs a GPU and is exercised by scripts/dagger_rollouts.py."""

import unittest

import numpy as np

try:
    from scipy.spatial.transform import Rotation

    from smolvla3d.experts.corrective import CLOSE, DESCEND, HOLD, LIFT, PREGRASP, LabelerConfig, infer_phase
    AVAILABLE = True
except ImportError:  # torch / scipy missing
    AVAILABLE = False

CFG = dict(xy_tol=0.006, z_tol=0.004, z_slack=0.02, rot_tol=0.1, open_width=0.07, lift_tol=0.01, replan_dist=0.01,
           replan_angle=0.17)
GRASP = np.array([0.05, -0.02, 0.03])
R = np.eye(3)
OPEN, CLOSED = 0.08, 0.02


@unittest.skipUnless(AVAILABLE, "needs scipy + torch")
class TestInferPhase(unittest.TestCase):
    def phase(self, offset, width=OPEN, grasping=False, rot=R):
        return infer_phase(GRASP + np.asarray(offset), rot, width, grasping, GRASP, R, 0.10, 0.18,
                           LabelerConfig.from_dict(CFG))

    def test_expert_path(self):
        self.assertEqual(self.phase([0.1, 0.1, 0.25]), PREGRASP)  # start: far away
        self.assertEqual(self.phase([0.0, 0.0, 0.10]), DESCEND)  # at the pregrasp pose
        self.assertEqual(self.phase([0.002, 0.0, 0.05]), DESCEND)  # on the descent line
        self.assertEqual(self.phase([0.0, 0.0, 0.002]), CLOSE)  # at the grasp
        self.assertEqual(self.phase([0.0, 0.0, 0.05], CLOSED, grasping=True), LIFT)
        self.assertEqual(self.phase([0.0, 0.0, 0.18], CLOSED, grasping=True), HOLD)

    def test_policy_errors_are_corrected(self):
        self.assertEqual(self.phase([0.02, 0.0, 0.04]), PREGRASP)  # low and 2 cm off: back to the pregrasp pose
        self.assertEqual(self.phase([0.02, 0.0, 0.002], CLOSED), PREGRASP)  # closed in the wrong place: reopen
        self.assertEqual(self.phase([0.0, 0.0, 0.002], CLOSED), CLOSE)  # closing in place: keep closing
        yawed = Rotation.from_euler("z", 0.3).as_matrix()
        self.assertEqual(self.phase([0.0, 0.0, 0.05], rot=yawed), PREGRASP)  # misaligned wrist: re-align first
        self.assertEqual(self.phase([0.0, 0.0, 0.002], rot=yawed), PREGRASP)

    def test_config_must_be_complete(self):
        with self.assertRaises(ValueError):
            LabelerConfig.from_dict({k: v for k, v in CFG.items() if k != "xy_tol"})
        with self.assertRaises(ValueError):
            LabelerConfig.from_dict(dict(CFG, extra=1.0))


if __name__ == "__main__":
    unittest.main()
