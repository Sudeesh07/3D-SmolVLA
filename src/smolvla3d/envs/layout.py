"""Seeded, collision-free tabletop clutter layouts (pure numpy).

Objects stand in their canonical upright pose and are rotated only about the
world z-axis, so each object's table footprint is a rectangle: the xy extent of
its collision-mesh bounding box in the object frame, rotated by the yaw. Layouts
are rejection-sampled one object at a time; two footprints are accepted only if
they are separated by at least `min_gap` (separating-axis test on the rectangles
inflated by min_gap / 2). Every random draw comes from the caller's RNG, so a
seed fully determines the layout.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Footprint:
    """Object-frame xy bounding box of an upright object."""

    center: tuple[float, float]  # bbox centre in the object frame (m)
    half_extents: tuple[float, float]  # (hx, hy) in the object frame (m)

    @classmethod
    def from_bounds(cls, bounds: np.ndarray) -> "Footprint":
        """bounds: (2, 3) array [[xmin, ymin, zmin], [xmax, ymax, zmax]] in the object frame."""
        bounds = np.asarray(bounds, dtype=np.float64)
        center = (bounds[0, :2] + bounds[1, :2]) / 2
        half = (bounds[1, :2] - bounds[0, :2]) / 2
        return cls((float(center[0]), float(center[1])), (float(half[0]), float(half[1])))


def rotation_2d(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def rectangle_corners(center_xy: np.ndarray, half_extents, yaw: float) -> np.ndarray:
    """(4, 2) world-frame corners of a rectangle with the given centre, half extents and yaw."""
    hx, hy = half_extents
    local = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
    return np.asarray(center_xy) + local @ rotation_2d(yaw).T


def rectangles_overlap(corners_a: np.ndarray, corners_b: np.ndarray) -> bool:
    """Separating-axis test for two convex quadrilaterals given as (4, 2) corner arrays.

    Touching edges count as overlapping, so callers get a strictly positive gap.
    """
    for corners in (corners_a, corners_b):
        for i in range(4):
            edge = corners[(i + 1) % 4] - corners[i]
            axis = np.array([-edge[1], edge[0]])
            proj_a = corners_a @ axis
            proj_b = corners_b @ axis
            if proj_a.max() < proj_b.min() or proj_b.max() < proj_a.min():
                return False
    return True


@dataclass(frozen=True)
class Layout:
    positions_xy: np.ndarray  # (K, 2) object-origin positions in the table frame
    yaws: np.ndarray  # (K,) rotation about z (rad)
    footprint_centers_xy: np.ndarray  # (K, 2) world centres of the footprint rectangles


def sample_layout(
    footprints: list[Footprint],
    region: tuple[float, float, float, float],
    rng: np.random.RandomState,
    min_gap: float = 0.005,
    max_tries_per_object: int = 200,
    max_restarts: int = 50,
) -> Layout:
    """Place objects without footprint overlap inside region = (xmin, xmax, ymin, ymax).

    The region bounds the footprint centres, so footprints may extend slightly past it.
    Raises RuntimeError if no valid layout is found; it never drops objects silently.
    """
    xmin, xmax, ymin, ymax = region
    if xmin >= xmax or ymin >= ymax:
        raise ValueError(f"empty region {region}")
    inflate = min_gap / 2
    for _ in range(max_restarts):
        placed_corners: list[np.ndarray] = []
        positions, yaws, centers = [], [], []
        for fp in footprints:
            half = (fp.half_extents[0] + inflate, fp.half_extents[1] + inflate)
            for _ in range(max_tries_per_object):
                yaw = rng.uniform(-np.pi, np.pi)
                center = np.array([rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)])
                corners = rectangle_corners(center, half, yaw)
                if not any(rectangles_overlap(corners, other) for other in placed_corners):
                    break
            else:
                break  # this object did not fit; restart the whole layout
            placed_corners.append(corners)
            # object origin = footprint centre minus the rotated object-frame bbox offset
            positions.append(center - rotation_2d(yaw) @ np.asarray(fp.center))
            yaws.append(yaw)
            centers.append(center)
        else:
            return Layout(np.array(positions).reshape(-1, 2), np.array(yaws), np.array(centers).reshape(-1, 2))
    raise RuntimeError(
        f"could not place {len(footprints)} objects in region {region} with min_gap={min_gap} "
        f"after {max_restarts} restarts"
    )


def sample_layout_near_target(
    footprints: list[Footprint],
    region: tuple[float, float, float, float],
    rng: np.random.RandomState,
    target: int,
    near_count: int,
    radius: float,
    min_gap: float = 0.005,
    max_tries_per_object: int = 400,
    max_restarts: int = 50,
) -> Layout:
    """Like sample_layout, but the target is placed first and `near_count` other objects are placed
    close to it (2026-11-13 near-target mode).

    "Close" = the centre distance is at most radius + the two footprints' smaller half-extents, i.e. the
    gap between the footprints along the line of centres is at most about `radius`. (Bounding the raw
    centre distance by radius would make large targets impossible to surround at radius 6 cm.)

    Order of placement: target, then the next `near_count` slots (in slot order, skipping the target),
    then the rest uniformly in the region. All centres stay inside the region. The returned arrays
    keep slot order. Deterministic given the RNG; raises RuntimeError instead of dropping objects.
    """
    xmin, xmax, ymin, ymax = region
    if xmin >= xmax or ymin >= ymax:
        raise ValueError(f"empty region {region}")
    K = len(footprints)
    if not 0 <= target < K:
        raise ValueError(f"target {target} out of range for {K} objects")
    others = [j for j in range(K) if j != target]
    near = set(others[: max(0, min(near_count, K - 1))])
    order = [target] + others
    inflate = min_gap / 2
    for _ in range(max_restarts):
        corners_by_slot, pos, yaws, centers = {}, {}, {}, {}
        ok = True
        for j in order:
            fp = footprints[j]
            half = (fp.half_extents[0] + inflate, fp.half_extents[1] + inflate)
            for _ in range(max_tries_per_object):
                yaw = rng.uniform(-np.pi, np.pi)
                if j in near:
                    r_max = radius + min(footprints[target].half_extents) + min(fp.half_extents)
                    ang, rad = rng.uniform(-np.pi, np.pi), r_max * np.sqrt(rng.uniform(0.0, 1.0))
                    center = centers[target] + rad * np.array([np.cos(ang), np.sin(ang)])
                    if not (xmin <= center[0] <= xmax and ymin <= center[1] <= ymax):
                        continue
                else:
                    center = np.array([rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)])
                corners = rectangle_corners(center, half, yaw)
                if not any(rectangles_overlap(corners, other) for other in corners_by_slot.values()):
                    break
            else:
                ok = False
                break
            corners_by_slot[j] = corners
            pos[j] = center - rotation_2d(yaw) @ np.asarray(fp.center)
            yaws[j], centers[j] = yaw, center
        if ok:
            return Layout(np.array([pos[j] for j in range(K)]).reshape(-1, 2), np.array([yaws[j] for j in range(K)]),
                          np.array([centers[j] for j in range(K)]).reshape(-1, 2))
    raise RuntimeError(
        f"could not place {K} objects ({len(near)} within {radius:.3f} m of the target) in region {region} "
        f"with min_gap={min_gap} after {max_restarts} restarts"
    )
