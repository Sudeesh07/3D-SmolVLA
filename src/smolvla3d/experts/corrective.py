"""Corrective expert for DAgger: labels any state with what the scripted picker would do from there.

The scripted picker (scripted_picker.py) is a phase machine (pregrasp -> descend -> close -> lift -> hold) driven by a
proportional controller towards each phase's waypoint. Here the phase is *inferred from the state* (gripper pose
relative to the planned grasp, finger opening, whether the target is held) instead of being carried along the
expert's own trajectory, and the picker then runs from that phase. The label for a state is the picker's next
`chunk` actions, simulated in a separate non-rendering env restored to exactly that state (`label`), so it matches
the action chunks SmolVLA is trained on.

Grasp: planned once on the first state of an episode; re-planned only when the target was moved (pushed or knocked)
by more than `replan_dist` / `replan_angle` while not held. All thresholds come from the `labeler` block of the
DAgger config (configs/dagger/dagger_v1.yaml).
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from smolvla3d.experts.scripted_picker import ScriptedPicker

PHASES = ("pregrasp", "descend", "close", "lift", "hold")  # ScriptedPicker.set_grasp order
PREGRASP, DESCEND, CLOSE, LIFT, HOLD = range(5)


@dataclass(frozen=True)
class LabelerConfig:
    xy_tol: float  # m: lateral distance to the grasp point within which the expert descends / closes
    z_tol: float  # m: height above the grasp point that counts as "at the grasp"
    z_slack: float  # m: margin above the pregrasp height that still counts as "on the descent line"
    rot_tol: float  # rad: wrist misalignment above which the expert first re-aligns at the pregrasp pose
    open_width: float  # m: finger opening (both fingers) below which the gripper counts as closed
    lift_tol: float  # m: within this of the lift height a held target is in the hold phase
    replan_dist: float  # m: target displacement since planning that triggers a re-plan (target not held)
    replan_angle: float  # rad: target rotation since planning that triggers a re-plan

    @classmethod
    def from_dict(cls, d: dict) -> "LabelerConfig":
        names = {f.name for f in fields(cls)}
        missing, extra = names - set(d), set(d) - names
        if missing or extra:
            raise ValueError(f"labeler config: missing {sorted(missing)}, unknown {sorted(extra)}")
        return cls(**{k: float(d[k]) for k in names})


def rotation_error(target_rot: np.ndarray, rot: np.ndarray) -> float:
    return float(np.linalg.norm(Rotation.from_matrix(target_rot @ rot.T).as_rotvec()))


def infer_phase(tcp_pos: np.ndarray, tcp_rot: np.ndarray, finger_width: float, grasping: bool,
                grasp_pos: np.ndarray, grasp_rot: np.ndarray, pregrasp_height: float, lift_height: float,
                cfg: LabelerConfig) -> int:
    """Index into PHASES of the phase the scripted picker should be in at this state."""
    d = np.asarray(tcp_pos, np.float64) - np.asarray(grasp_pos, np.float64)
    xy, dz = float(np.linalg.norm(d[:2])), float(d[2])
    aligned = rotation_error(grasp_rot, tcp_rot) <= cfg.rot_tol
    if grasping:
        return HOLD if dz >= lift_height - cfg.lift_tol else LIFT
    at_grasp = xy <= cfg.xy_tol and dz <= cfg.z_tol and aligned
    if at_grasp:
        return CLOSE  # open: close now; already closing in place: keep closing
    if finger_width < cfg.open_width:
        return PREGRASP  # closed (or closing) away from the grasp: the pregrasp phase opens the gripper on the way
    if xy <= cfg.xy_tol and aligned and dz <= pregrasp_height + cfg.z_slack:
        return DESCEND
    return PREGRASP


def _quat_angle(q1_wxyz: np.ndarray, q2_wxyz: np.ndarray) -> float:
    dot = abs(float(np.dot(q1_wxyz, q2_wxyz) / (np.linalg.norm(q1_wxyz) * np.linalg.norm(q2_wxyz))))
    return 2.0 * float(np.arccos(min(1.0, dot)))


class CorrectiveExpert:
    """Labels states of a rollout env with expert action chunks simulated in `label_env`.

    `label_env`: an env built with the same cell kwargs as the rollout env (obs_mode='none' is enough), reset with
    the same seed / target slot so it holds the same objects; its state is overwritten before every label."""

    def __init__(self, label_env, seed: int, cfg: LabelerConfig, chunk: int):
        self.env, self.u, self.cfg, self.chunk = label_env, label_env.unwrapped, cfg, int(chunk)
        self.picker = ScriptedPicker(label_env, seed=seed)
        self.grasp, self.planned_pose = None, None
        self.replans = 0

    def _target_pose(self) -> np.ndarray:
        return self.u.target_pose()[0].cpu().numpy().astype(np.float64)

    def _set_state(self, state: np.ndarray):
        self.u.set_state(torch.as_tensor(np.asarray(state, dtype=np.float32))[None])

    def plan(self, state: np.ndarray):
        """Plan the grasp on the episode's first state. Returns the grasp, or None if no feasible grasp."""
        self._set_state(state)
        self.grasp = self.picker.plan()
        self.planned_pose = self._target_pose()
        return self.grasp

    def label(self, state: np.ndarray, grasping: bool) -> dict:
        """Expert chunk from `state`: actions (chunk, 7), the inferred phase, and whether the grasp was re-planned."""
        if self.grasp is None:
            raise RuntimeError("plan() first (and check it found a grasp)")
        self._set_state(state)
        replanned = False
        if not grasping:
            pose = self._target_pose()
            moved = (np.linalg.norm(pose[:3] - self.planned_pose[:3]) > self.cfg.replan_dist
                     or _quat_angle(pose[3:], self.planned_pose[3:]) > self.cfg.replan_angle)
            if moved:
                grasp = self.picker.plan()
                if grasp is not None:
                    self.grasp, self.planned_pose, replanned = grasp, pose, True
                    self.replans += 1
        if not replanned:
            self.picker.set_grasp(self.grasp)  # resets the phase machine (and picks the closing-axis sign)
        g = self.picker.log.grasp
        qpos = self.u.agent.robot.get_qpos()[0].cpu().numpy()
        phase = infer_phase(self.picker._tcp_position(), self.picker._tcp_rotation(), float(qpos[7] + qpos[8]),
                            bool(grasping), g.tcp_position, self.picker.grasp_rotation, self.picker.pregrasp_height,
                            self.picker.lift_height, self.cfg)
        self.picker.phase_idx, self.picker.steps_in_phase = phase, 0
        actions = np.zeros((self.chunk, 7), np.float32)
        for i in range(self.chunk):
            actions[i] = self.picker.act()
            self.u.step(torch.as_tensor(actions[i])[None])  # unwrapped: no time limit inside a label
        return dict(actions=actions, phase=phase, replanned=replanned)
