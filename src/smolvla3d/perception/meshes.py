"""Ground-truth object meshes (YCB as built by ManiSkill: visual mesh textured.obj x scale).

The visual mesh is what the cameras render, so it is the reference for "complete
geometry" and for visibility tests. (Collision meshes are coarser convex decompositions.)
"""

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh

from smolvla3d.perception.geometry import pose_to_matrix


def ycb_root() -> Path:
    base = os.environ.get("MS_ASSET_DIR", os.path.join(os.path.expanduser("~"), ".maniskill", "data"))
    return Path(base) / "assets" / "mani_skill2_ycb"


@lru_cache(maxsize=None)
def _ycb_info() -> dict:
    with open(ycb_root() / "info_pick_v0.json") as f:
        return json.load(f)


@lru_cache(maxsize=64)
def load_ycb_mesh(model_id: str) -> trimesh.Trimesh:
    """Object-frame visual mesh at simulation scale (cached; don't modify the result in place)."""
    mesh = trimesh.load(ycb_root() / "models" / model_id / "textured.obj", force="mesh", process=False)
    mesh.apply_scale(_ycb_info()[model_id]["scales"][0])
    return mesh


def sample_posed_surface(model_id: str, pose: np.ndarray, count: int, seed: int = 0) -> np.ndarray:
    """(count, 3) points sampled uniformly by area on the mesh placed at `pose` (world frame)."""
    points, _ = trimesh.sample.sample_surface(load_ycb_mesh(model_id), count, seed=seed)
    T = pose_to_matrix(pose)
    return np.asarray(points) @ T[:3, :3].T + T[:3, 3]
