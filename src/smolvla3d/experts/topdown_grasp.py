"""Top-down parallel-jaw grasp selection from point samples (pure numpy).

The expert is privileged: it receives surface points sampled from the ground-truth
meshes of the target and of every other object. A candidate grasp is a TCP
position c, a horizontal closing direction u, and a vertical approach (straight
down). In the candidate's frame (s along u, t along v = z x u, world z up), the
open Panda gripper occupies:

  * two finger columns   FINGER_INNER <= |s| <= FINGER_OUTER, |t| <= FINGER_HALF_WIDTH,
                         z >= tcp_z + FINGER_Z[0]  (the whole column is swept while descending)
  * a hand column        |s| <= HAND_HALF_U, |t| <= HAND_HALF_V, z >= tcp_z + HAND_Z_MIN
  * wrist-camera columns |s| <= WRIST_CAMERA_HALF_U, |t| in WRIST_CAMERA_V, z >= tcp_z + WRIST_CAMERA_Z_MIN

and closes over the region between the fingers (|s| < FINGER_INNER, finger height).
A candidate is feasible when the finger and hand columns contain no points of any
object (and the fingertips stay above the table), the closing region contains
enough target points and no other object's points, and the target surface near
each finger's first contact covers at least `min_contact_coverage` of the finger
pad across t. The last test rejects corner pinches, which squeeze the object out
instead of holding it (observed on the pudding box). Feasible candidates are
ranked to prefer centred, balanced, deep grasps with good contact coverage.

Geometry constants were measured from the Panda collision meshes in ManiSkill 3.0.1
(open gripper, TCP = panda_hand_tcp; panda_v2 and panda_v3/panda_wristcam agree within
CLEARANCE for fingers and hand), then padded by CLEARANCE.
"""

from dataclasses import dataclass

import numpy as np

FINGER_INNER = 0.0395  # open finger inner face, from TCP along the closing axis (m)
FINGER_OUTER = 0.0676  # finger outer face
FINGER_HALF_WIDTH = 0.0115  # finger half width across the closing axis
FINGER_Z = (-0.0116, 0.0433)  # finger extent along world z relative to TCP (approach = -z)
HAND_Z_MIN = 0.034  # hand body starts this far above the TCP
HAND_HALF_U = 0.103
HAND_HALF_V = 0.034
# panda_wristcam: camera box on the hand, offset along the ortho axis (v). The picker may
# flip the closing direction, which moves it to -v, so both sides are kept free.
WRIST_CAMERA_V = (0.035, 0.058)  # |t| range
WRIST_CAMERA_HALF_U = 0.0495
WRIST_CAMERA_Z_MIN = 0.0699  # above the TCP
CLEARANCE = 0.004  # safety margin added around finger and hand volumes
TABLE_CLEARANCE = 0.003  # lowest allowed fingertip height above the table (z = 0)


@dataclass(frozen=True)
class GraspCandidate:
    tcp_position: np.ndarray  # (3,) world
    closing: np.ndarray  # (3,) unit, horizontal
    approach: np.ndarray  # (3,) unit, (0, 0, -1)
    width: float  # predicted object width between the fingers (m)
    score: float

    def rotation(self) -> np.ndarray:
        """TCP rotation matrix, columns [ortho, closing, approach] (ManiSkill build_grasp_pose convention)."""
        ortho = np.cross(self.closing, self.approach)
        return np.stack([ortho, self.closing, self.approach], axis=1)


def _local_coords(points: np.ndarray, center_xy: np.ndarray, u: np.ndarray, v: np.ndarray):
    d = points[:, :2] - center_xy
    return d @ u[:2], d @ v[:2]


def sample_topdown_grasps(
    target_points: np.ndarray,
    obstacle_points: np.ndarray,
    num_yaws: int = 12,
    center_step: float = 0.01,
    depths: tuple[float, ...] = (0.015, 0.03, 0.045),
    min_points_between: int = 5,
    min_contact_coverage: float = 0.012,
    contact_band: float = 0.004,
    max_candidates: int | None = None,
) -> list[GraspCandidate]:
    """Return feasible top-down grasps on the target, best first (possibly empty).

    target_points: (N, 3) surface samples of the target (world frame, metres).
    obstacle_points: (M, 3) surface samples of all other objects (may be empty).
    depths: candidate TCP depths below the target's top surface; a depth that would put
        the fingertips below TABLE_CLEARANCE is clamped to the lowest safe TCP height.
    min_contact_coverage: required extent across the finger (along t) of target points
        within contact_band of each finger's first contact.
    """
    target_points = np.asarray(target_points, dtype=np.float64)
    obstacle_points = np.asarray(obstacle_points, dtype=np.float64).reshape(-1, 3)
    all_points = np.vstack([target_points, obstacle_points])
    is_target = np.zeros(len(all_points), dtype=bool)
    is_target[: len(target_points)] = True

    z_top = target_points[:, 2].max()
    centroid_xy = target_points[:, :2].mean(axis=0)
    lo, hi = target_points[:, :2].min(axis=0), target_points[:, :2].max(axis=0)
    gx = np.arange(lo[0], hi[0] + 1e-9, center_step)
    gy = np.arange(lo[1], hi[1] + 1e-9, center_step)
    centers = np.stack(np.meshgrid(gx, gy, indexing="ij"), axis=-1).reshape(-1, 2)
    centers = np.vstack([centroid_xy, centers])

    # only points near the target can interact with the gripper
    reach = np.linalg.norm(all_points[:, :2] - centroid_xy, axis=1) <= np.linalg.norm(hi - lo) / 2 + 0.15
    all_points, is_target = all_points[reach], is_target[reach]

    min_tcp_z = TABLE_CLEARANCE - FINGER_Z[0]
    tcp_heights = sorted({round(max(z_top - d, min_tcp_z), 6) for d in depths}, reverse=True)

    candidates = []
    for k in range(num_yaws):
        yaw = np.pi * k / num_yaws  # closing directions u and -u are the same grasp
        u = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        v = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        for c in centers:
            s, t = _local_coords(all_points, c, u, v)
            abs_s, abs_t = np.abs(s), np.abs(t)
            finger_col = (
                (abs_s >= FINGER_INNER - CLEARANCE)
                & (abs_s <= FINGER_OUTER + CLEARANCE)
                & (abs_t <= FINGER_HALF_WIDTH + CLEARANCE)
            )
            hand_col = (abs_s <= HAND_HALF_U + CLEARANCE) & (abs_t <= HAND_HALF_V + CLEARANCE)
            camera_col = (
                (abs_s <= WRIST_CAMERA_HALF_U + CLEARANCE)
                & (abs_t >= WRIST_CAMERA_V[0] - CLEARANCE)
                & (abs_t <= WRIST_CAMERA_V[1] + CLEARANCE)
            )
            between = (abs_s < FINGER_INNER - CLEARANCE) & (abs_t <= FINGER_HALF_WIDTH)
            for tcp_z in tcp_heights:
                depth = z_top - tcp_z
                z = all_points[:, 2]
                if np.any(finger_col & (z >= tcp_z + FINGER_Z[0] - CLEARANCE)):
                    continue
                if np.any(hand_col & (z >= tcp_z + HAND_Z_MIN - CLEARANCE)):
                    continue
                if np.any(camera_col & (z >= tcp_z + WRIST_CAMERA_Z_MIN - CLEARANCE)):
                    continue
                in_grip = between & (z >= tcp_z + FINGER_Z[0]) & (z <= tcp_z + FINGER_Z[1])
                if np.any(in_grip & ~is_target):
                    continue
                grip_target = in_grip & is_target
                if grip_target.sum() < min_points_between:
                    continue
                s_in, t_in = s[grip_target], t[grip_target]
                near_lo = s_in <= s_in.min() + contact_band
                near_hi = s_in >= s_in.max() - contact_band
                coverage = min(np.ptp(t_in[near_lo]), np.ptp(t_in[near_hi]))
                if coverage < min_contact_coverage:
                    continue
                width = float(s_in.max() - s_in.min())
                offset = abs(float(s_in.max() + s_in.min()) / 2)  # how far the object sits off the gripper centre
                dist = float(np.linalg.norm(c - centroid_xy))
                score = -2.0 * offset - 1.0 * dist + 0.5 * depth + 1.0 * coverage
                candidates.append(
                    GraspCandidate(
                        tcp_position=np.array([c[0], c[1], tcp_z]),
                        closing=u.copy(),
                        approach=np.array([0.0, 0.0, -1.0]),
                        width=width,
                        score=score,
                    )
                )
    candidates.sort(key=lambda g: g.score, reverse=True)
    return candidates[:max_candidates] if max_candidates else candidates
