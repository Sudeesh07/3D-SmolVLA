"""Exact point-to-mesh error for completion samples.

The stored ground truth is `complete_points`: surface samples of the target's visual mesh drawn
with `trimesh.sample.sample_surface(mesh, n, seed=scene_seed * 16 + slot)` at the target pose
(`scripts/build_completion_dataset.py`). Nearest-sample distances have a floor of roughly half the
sample spacing (~1 mm at 8192 samples), which made the exponential likelihood look miscalibrated.

Re-drawing the same samples in the object frame gives exact correspondences, so the pose follows
from a Kabsch fit (residual ~1e-7 m), and the error of a predicted point is its exact distance to
the posed mesh surface (open3d RaycastingScene, float32: ~1e-7 m precision).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import trimesh

from smolvla3d.perception.meshes import load_ycb_mesh


def sample_seed(scene_seed: int, slot: int) -> int:
    return int(scene_seed) * 16 + int(slot)


@lru_cache(maxsize=64)
def _canonical(model_id: str, count: int, seed: int) -> np.ndarray:
    pts, _ = trimesh.sample.sample_surface(load_ycb_mesh(model_id), count, seed=seed)
    return np.asarray(pts, dtype=np.float64)


def kabsch(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """4x4 rigid T with dst ~= R src + t (least squares, proper rotation)."""
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = cd - R @ cs
    return T


def recover_pose(model_id: str, complete_points: np.ndarray, seed: int, max_residual: float = 1e-4) -> np.ndarray:
    """Object-to-world pose from the stored GT samples. Raises if the samples don't correspond."""
    gt = np.asarray(complete_points, dtype=np.float64)
    can = _canonical(model_id, len(gt), seed)
    T = kabsch(can, gt)
    res = np.linalg.norm(can @ T[:3, :3].T + T[:3, 3] - gt, axis=1).max()
    if res > max_residual:
        raise ValueError(f"{model_id} seed {seed}: GT samples don't match the mesh (max residual {res:.2e} m)")
    return T


@lru_cache(maxsize=64)
def _scene(model_id: str):
    import open3d as o3d  # exact BVH distance queries; trimesh's needs rtree, which isn't installed

    m = load_ycb_mesh(model_id)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(m.vertices, np.float32)),
                        o3d.core.Tensor(np.asarray(m.faces, np.uint32)))
    return scene


def point_mesh_distance(points_world: np.ndarray, model_id: str, T: np.ndarray) -> np.ndarray:
    """Exact unsigned distance (metres) from world points to the posed mesh surface."""
    R, t = T[:3, :3], T[:3, 3]
    local = (np.asarray(points_world, dtype=np.float64) - t) @ R  # R^T (p - t)
    import open3d as o3d

    q = o3d.core.Tensor(local.astype(np.float32))
    return _scene(model_id).compute_distance(q).numpy().astype(np.float64)
