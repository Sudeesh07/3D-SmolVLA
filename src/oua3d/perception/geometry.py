"""Camera geometry for ManiSkill RGB-D (pure numpy).

Conventions, verified against ground-truth meshes on the pilot demos (2026-10-31;
target points land a median 0.45 mm from the true surface, vs 3-40 mm under the
alternatives):

  * depth images are **z-depth** (distance along the optical axis) in **millimetres**,
    stored as int16; 0 means invalid.
  * `intrinsic_cv` K is the OpenCV intrinsic matrix; pixel (row v, col u) has its centre
    at image coordinates (u + 0.5, v + 0.5).
  * `extrinsic_cv` E = [R | t] (3x4) maps **world -> camera** (OpenCV: x right, y down,
    z forward): p_cam = R p_world + t.

All geometry inside the package is float64/float32 metres in the world frame unless a
function says otherwise. The robot base frame differs from the world frame only by a
translation (ROBOT_BASE_POSITION).
"""

import numpy as np

DEPTH_UNIT_M = 1e-3  # depth images are in millimetres
ROBOT_BASE_POSITION = np.array([-0.615, 0.0, 0.0])  # OUAPick robot root, identity rotation


def pose_to_matrix(pose: np.ndarray) -> np.ndarray:
    """[x, y, z, qw, qx, qy, qz] (ManiSkill/SAPIEN order) -> 4x4 homogeneous matrix."""
    pose = np.asarray(pose, dtype=np.float64)
    w, x, y, z = pose[3:7] / np.linalg.norm(pose[3:7])
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = pose[:3]
    return T


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to (N, 3) points."""
    points = np.asarray(points, dtype=np.float64)
    return points @ T[:3, :3].T + T[:3, 3]


def world_to_base(points_world: np.ndarray) -> np.ndarray:
    """World frame -> OUAPick robot base frame (pure translation)."""
    return np.asarray(points_world, dtype=np.float64) - ROBOT_BASE_POSITION


def backproject(
    depth_mm: np.ndarray,
    K: np.ndarray,
    extrinsic_cv: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift valid depth pixels to world-frame points.

    Returns (points (N, 3) world metres, pixels (N, 2) as (row, col)). Pixels with depth
    <= 0 are always excluded; `mask` (H, W) bool further restricts the selection.
    """
    depth = np.asarray(depth_mm)
    valid = depth > 0
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    v, u = np.nonzero(valid)
    z = depth[v, u].astype(np.float64) * DEPTH_UNIT_M
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * z
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * z
    p_cam = np.stack([x, y, z], axis=1)
    R, t = extrinsic_cv[:, :3].astype(np.float64), extrinsic_cv[:, 3].astype(np.float64)
    p_world = (p_cam - t) @ R  # R^T (p_cam - t)
    return p_world, np.stack([v, u], axis=1)


def project(points_world: np.ndarray, K: np.ndarray, extrinsic_cv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World points -> (pixel (N, 2) as (row, col) floats, z-depth (N,) metres).

    Pixel (row, col) floats follow the same centre convention as `backproject`, so
    floor() gives the containing pixel.
    """
    R, t = extrinsic_cv[:, :3].astype(np.float64), extrinsic_cv[:, 3].astype(np.float64)
    p_cam = np.asarray(points_world, dtype=np.float64) @ R.T + t
    z = p_cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        col = K[0, 0] * p_cam[:, 0] / z + K[0, 2]
        row = K[1, 1] * p_cam[:, 1] / z + K[1, 2]
    return np.stack([row, col], axis=1), z


def crop_box(points: np.ndarray, lo, hi) -> np.ndarray:
    """Boolean mask of points inside the axis-aligned box [lo, hi]."""
    points = np.asarray(points)
    return np.all((points >= np.asarray(lo)) & (points <= np.asarray(hi)), axis=1)


def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    """Indices of one representative point per occupied voxel (deterministic).

    The representative is the point closest to its voxel's centroid, so outputs are
    actual measured points (provenance is preserved; nothing is averaged).
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) == 0:
        return np.zeros(0, dtype=np.int64)
    keys = np.floor(points / voxel).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    n_vox = inverse.max() + 1
    sums = np.zeros((n_vox, 3))
    np.add.at(sums, inverse, points)
    counts = np.bincount(inverse, minlength=n_vox)[:, None]
    centroids = sums / counts
    dist = np.linalg.norm(points - centroids[inverse], axis=1)
    order = np.lexsort((np.arange(len(points)), dist, inverse))  # by voxel, then distance, then index
    first = np.ones(len(order), dtype=bool)
    first[1:] = inverse[order][1:] != inverse[order][:-1]
    return np.sort(order[first])
