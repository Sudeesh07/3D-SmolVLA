"""Privileged scripted picker for OUAPick, acting in pd_ee_delta_pose.

Uses ground-truth collision meshes (from the simulator) to choose a top-down grasp
(see topdown_grasp.py), then runs a phase machine with a proportional end-effector
controller:

    pregrasp (above the grasp) -> descend -> close -> lift -> hold (until success)

Actions are emitted directly in the policy's action space (pd_ee_delta_pose,
normalized): action[:3] * 0.1 m is the commanded TCP translation in the robot-base
frame (axis-aligned with the world here); action[3:6] * (-0.1) rad is a world-frame
rotation (ManiSkill's controller scales rotations by rot_lower = -0.1); action[6] is
the gripper (+1 open, -1 closed).

Only num_envs == 1 is supported for now.
"""

from dataclasses import dataclass, field

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from smolvla3d.experts.topdown_grasp import GraspCandidate, sample_topdown_grasps

GRIPPER_OPEN, GRIPPER_CLOSED = 1.0, -1.0
POS_SCALE, ROT_SCALE = 0.1, -0.1  # pd_ee_delta_pose action scaling (Panda config, ManiSkill 3.0.1)


@dataclass
class Phase:
    name: str
    position: np.ndarray
    gripper: float
    pos_tol: float
    max_steps: int
    fixed_steps: int | None = None  # if set, run exactly this many steps (no convergence test)


@dataclass
class PickerLog:
    grasp: GraspCandidate | None = None
    num_candidates: int = 0
    phase_steps: dict = field(default_factory=dict)
    phase_timeouts: list = field(default_factory=list)


class ScriptedPicker:
    def __init__(
        self,
        env,
        point_density: float = 40000.0,  # surface samples per m^2
        pregrasp_height: float = 0.10,
        lift_height: float = 0.18,
        max_step_translation: float = 0.03,
        rot_tol: float = 0.03,
        seed: int = 0,
        clip: str = "axis",
        yaw_margin: float | None = None,
    ):
        """clip: 'axis' limits each translation component to max_step_translation (the original demos: during the
        approach the x / y labels saturate to +-0.3 and carry only the sign of the direction); 'norm' scales the
        translation vector down to that length, so the label keeps the exact direction.
        yaw_margin: None takes the best-scoring grasp (the original demos); a value takes, among candidates whose
        score is within yaw_margin of the best, the one needing the least wrist rotation from the current gripper
        yaw (for round objects many yaws score almost the same, and the best one is set by sampling noise)."""
        if clip not in ("axis", "norm"):
            raise ValueError(f"clip must be 'axis' or 'norm', got {clip!r}")
        self.env = env
        self.u = env.unwrapped
        if self.u.num_envs != 1:
            raise NotImplementedError("ScriptedPicker supports num_envs == 1")
        if self.u.control_mode != "pd_ee_delta_pose":
            raise ValueError(f"expects control_mode pd_ee_delta_pose, got {self.u.control_mode}")
        self.point_density = point_density
        self.pregrasp_height = pregrasp_height
        self.lift_height = lift_height
        self.max_step_translation = max_step_translation
        self.rot_tol = rot_tol
        self.seed = seed
        self.clip = clip
        self.yaw_margin = yaw_margin
        self.phases: list[Phase] = []
        self.phase_idx = 0
        self.steps_in_phase = 0
        self.grasp_rotation: np.ndarray | None = None
        self.log = PickerLog()

    # ---- planning -----------------------------------------------------------

    def _sample_object_points(self, j: int) -> np.ndarray:
        mesh = self.u._scene_objs[0][j].get_first_collision_mesh(to_world_frame=True)
        count = int(np.clip(mesh.area * self.point_density, 500, 20000))
        points, _ = trimesh.sample.sample_surface(mesh, count, seed=self.seed + j)
        return np.asarray(points)

    def plan(self) -> GraspCandidate | None:
        """Choose a grasp for the current episode; call right after env.reset()."""
        tgt = int(self.u.target_idx[0])
        points = [self._sample_object_points(j) for j in range(self.u.num_objects)]
        obstacles = [p for j, p in enumerate(points) if j != tgt]
        obstacle_points = np.vstack(obstacles) if obstacles else np.zeros((0, 3))
        candidates = sample_topdown_grasps(points[tgt], obstacle_points)
        self.log = PickerLog(num_candidates=len(candidates))
        if not candidates:
            return None
        if self.yaw_margin is None:
            return self.set_grasp(candidates[0])
        # u and -u are the same grasp, so the rotation needed is the angle between closing axes modulo pi
        current = self._tcp_rotation()[:, 1]
        near = [g for g in candidates if g.score >= candidates[0].score - self.yaw_margin]
        return self.set_grasp(min(near, key=lambda g: -abs(float(g.closing @ current))))  # stable: ties keep score order

    def set_grasp(self, grasp: GraspCandidate) -> GraspCandidate:
        """Execute an externally supplied world-frame grasp with the standard phase controller."""
        # u and -u are the same grasp: pick the sign that needs the least wrist rotation
        current_closing = self._tcp_rotation()[:, 1]
        if grasp.closing @ current_closing < 0:
            grasp = GraspCandidate(grasp.tcp_position, -grasp.closing, grasp.approach, grasp.width, grasp.score)
        self.log.grasp = grasp
        self.grasp_rotation = grasp.rotation()
        p = grasp.tcp_position
        up = np.array([0.0, 0.0, 1.0])
        self.phases = [
            Phase("pregrasp", p + self.pregrasp_height * up, GRIPPER_OPEN, 0.005, 60),
            Phase("descend", p, GRIPPER_OPEN, 0.003, 40),
            Phase("close", p, GRIPPER_CLOSED, 0.0, 8, fixed_steps=8),
            Phase("lift", p + self.lift_height * up, GRIPPER_CLOSED, 0.005, 60),
            Phase("hold", p + self.lift_height * up, GRIPPER_CLOSED, 0.0, 30),
        ]
        self.phase_idx, self.steps_in_phase = 0, 0
        return grasp

    # ---- control ------------------------------------------------------------

    def _tcp_position(self) -> np.ndarray:
        return self.u.agent.tcp.pose.p[0].cpu().numpy().astype(np.float64)

    def _tcp_rotation(self) -> np.ndarray:
        return self.u.agent.tcp.pose.to_transformation_matrix()[0, :3, :3].cpu().numpy().astype(np.float64)

    @property
    def phase(self) -> str:
        return self.phases[self.phase_idx].name if self.phase_idx < len(self.phases) else "done"

    def act(self) -> np.ndarray:
        """Next normalized pd_ee_delta_pose action (7,)."""
        if not self.phases:
            raise RuntimeError("no grasp planned: call plan() first and check that it did not return None")
        if self.phase_idx >= len(self.phases):
            ph = self.phases[-1]
        else:
            ph = self.phases[self.phase_idx]
        dp = ph.position - self._tcp_position()
        if self.clip == "axis":
            dp = np.clip(dp, -self.max_step_translation, self.max_step_translation)
        else:
            dp = dp * min(1.0, self.max_step_translation / max(np.linalg.norm(dp), 1e-12))
        rotvec = Rotation.from_matrix(self.grasp_rotation @ self._tcp_rotation().T).as_rotvec()
        rot_action = rotvec / ROT_SCALE
        norm = np.linalg.norm(rot_action)
        if norm > 1:
            rot_action /= norm
        action = np.concatenate([dp / POS_SCALE, rot_action, [ph.gripper]]).astype(np.float32)
        self._advance(ph)
        return action

    def _advance(self, ph: Phase):
        if self.phase_idx >= len(self.phases):
            return
        self.steps_in_phase += 1
        if ph.fixed_steps is not None:
            done = self.steps_in_phase >= ph.fixed_steps
        else:
            pos_err = np.linalg.norm(ph.position - self._tcp_position())
            rot_err = np.linalg.norm(
                Rotation.from_matrix(self.grasp_rotation @ self._tcp_rotation().T).as_rotvec()
            )
            converged = ph.pos_tol > 0 and pos_err < ph.pos_tol and rot_err < self.rot_tol
            timed_out = self.steps_in_phase >= ph.max_steps
            if timed_out and not converged and ph.name != "hold":
                self.log.phase_timeouts.append(ph.name)
            done = converged or timed_out
        if done:
            self.log.phase_steps[ph.name] = self.steps_in_phase
            self.phase_idx += 1
            self.steps_in_phase = 0
