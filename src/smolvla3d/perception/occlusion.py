"""Occlusion measurement (pure numpy).

Two complementary measures, both computed from ground-truth geometry and rendered
visibility (never from random point dropout):

1. **Pixel occlusion** of the target in one camera image:
       occlusion = 1 - |visible target pixels| / |amodal target pixels|
   where the amodal mask is the target's silhouette rendered with occluders hidden
   (see smolvla3d.envs.amodal). It excludes self-occlusion by construction. Splitting the
   occluders (objects vs robot) is done by rendering with different sets hidden.
   This is the quantity used for the occlusion bins.

2. **Surface visibility** of points sampled on the target's true (posed) mesh: each
   point is projected into a camera and compared with the rendered depth and
   segmentation at that pixel, giving a label in SURFACE_LABELS. This feeds completion
   supervision (which parts of the true surface were observed) and includes
   self-occlusion (e.g. the back side of the object).
"""

import numpy as np

from smolvla3d.perception.geometry import DEPTH_UNIT_M, project

# Per-camera pixel-occlusion bins. Occlusion above the last bin is reported as "extreme".
OCCLUSION_BINS: tuple[tuple[str, float, float], ...] = (
    ("low", 0.0, 0.20),
    ("medium", 0.20, 0.50),
    ("high", 0.50, 0.75),
    ("severe", 0.75, 0.90),
)

# Legacy name for the per-camera pixel-occlusion bins, which are used only for the
# per-camera diagnostic tables; test splits use CLUTTER_BINS on clutter occlusion (below).
LEGACY_PIXEL_BINS = OCCLUSION_BINS

VISIBLE, SELF, OBJECT, ROBOT, SUPPORT, OUT_OF_VIEW, UNMATCHED = range(7)
SURFACE_LABELS = ("visible", "self", "object", "robot", "support", "out_of_view", "unmatched")


def occlusion_fraction(visible_px: int, amodal_px: int) -> float:
    """1 - visible/amodal; NaN when the target's silhouette is empty (out of view)."""
    if amodal_px <= 0:
        return float("nan")
    return float(np.clip(1.0 - visible_px / amodal_px, 0.0, 1.0))


def occlusion_bin(fraction: float) -> str:
    """Bin label for an occlusion fraction: low/medium/high/severe, 'extreme' (> 0.90) or 'out_of_view'."""
    if not np.isfinite(fraction):
        return "out_of_view"
    for name, lo, hi in OCCLUSION_BINS:
        if lo <= fraction < hi or (name == OCCLUSION_BINS[0][0] and fraction == lo):
            return name
    return "extreme"


def surface_visibility(
    points_world: np.ndarray,
    depth_mm: np.ndarray,
    segmentation: np.ndarray,
    K: np.ndarray,
    extrinsic_cv: np.ndarray,
    target_id: int,
    object_ids,
    robot_ids,
    tol: float = 0.005,
    strict: bool = False,
) -> np.ndarray:
    """Label each world point by whether one camera sees it, and if not, what hides it.

    A point is VISIBLE if the rendered depth at its pixel is not closer than the point by
    more than `tol` metres (invalid depth counts as infinitely far). Otherwise the
    occluder is the segment at that pixel: the target itself -> SELF, another listed
    object -> OBJECT, a robot link -> ROBOT, anything else (table, ground) -> SUPPORT.
    Points behind the camera or outside the image -> OUT_OF_VIEW.

    strict=True (the 2026-11-13 observed rule): VISIBLE additionally needs |depth - z| <= tol
    and the pixel in the target's instance mask; a point that passes the occlusion test but
    fails either condition (silhouette-edge pixels, seen-through) is UNMATCHED.
    """
    H, W = depth_mm.shape
    pix, z = project(points_world, K, extrinsic_cv)
    labels = np.full(len(points_world), OUT_OF_VIEW, dtype=np.int8)
    rows, cols = np.floor(pix[:, 0]), np.floor(pix[:, 1])
    inside = (z > 0) & (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
    r, c = rows[inside].astype(int), cols[inside].astype(int)
    d = depth_mm[r, c].astype(np.float64) * DEPTH_UNIT_M
    d[depth_mm[r, c] <= 0] = np.inf
    occluded = d < z[inside] - tol
    seg = segmentation[r, c]
    lab = np.full(len(r), VISIBLE, dtype=np.int8)
    occ_seg = seg[occluded]
    occ_lab = np.full(len(occ_seg), SUPPORT, dtype=np.int8)
    occ_lab[np.isin(occ_seg, list(robot_ids))] = ROBOT
    occ_lab[np.isin(occ_seg, list(object_ids))] = OBJECT
    occ_lab[occ_seg == target_id] = SELF
    lab[occluded] = occ_lab
    if strict:
        matched = (np.abs(d - z[inside]) <= tol) & (seg == target_id)
        lab[~occluded & ~matched] = UNMATCHED
    labels[inside] = lab
    return labels


def combine_views(labels_per_view: list[np.ndarray]) -> np.ndarray:
    """Visible if any view sees the point; otherwise the label from the first view."""
    labels = np.stack(labels_per_view)
    out = labels[0].copy()
    out[np.any(labels == VISIBLE, axis=0)] = VISIBLE
    return out


def label_fractions(labels: np.ndarray) -> dict[str, float]:
    n = max(len(labels), 1)
    return {name: float(np.sum(labels == i)) / n for i, name in enumerate(SURFACE_LABELS)}


# ---- Fused (multi-view) and clutter occlusion (2026-11-13) --------------------------
#
# For GT surface samples y_j of the target and a set of available cameras C:
#   observed_j      = some camera in C sees y_j (strict surface_visibility)
#   seen(w)         = sum_j w_j observed_j / sum_j w_j              (w = 1 or relevance r)
#   fused occlusion = 1 - seen_in_scene
#   self hidden     = 1 - seen_alone   (same cameras, every other object and the robot hidden)
#   clutter occ.    = 1 - seen_in_scene / seen_alone, NaN if seen_alone < floor, clipped to [0, 1]
# Clutter occlusion is the multi-view, surface-point counterpart of TARGO's single-view pixel
# occlusion level (consistent with it, not identical): it excludes self-occlusion by normalising
# with the object seen alone through the *same* cameras, so camera availability does not leak in.

CLUTTER_BINS: tuple[tuple[str, float, float], ...] = (
    ("low", 0.0, 0.3),
    ("medium", 0.3, 0.6),
    ("high", 0.6, 0.9),
    ("extreme", 0.9, float("inf")),
)


def clutter_bin(value: float, bins=CLUTTER_BINS) -> str:
    """Bin label; NaN -> 'undefined'. Bins are half-open [lo, hi); the last one includes 1.0."""
    if not np.isfinite(value):
        return "undefined"
    for name, lo, hi in bins:
        if lo <= value < hi:
            return name
    return bins[-1][0] if value >= bins[-1][1] else bins[0][0]


def observed_any(labels_per_view: list[np.ndarray]) -> np.ndarray:
    """(N,) bool: the sample is VISIBLE in at least one of the given views (False if no views)."""
    if not labels_per_view:
        return np.zeros(0, dtype=bool)
    return np.any(np.stack(labels_per_view) == VISIBLE, axis=0)


def seen_fraction(observed: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Weighted fraction of observed samples; NaN if the weights sum to 0."""
    observed = np.asarray(observed, dtype=np.float64)
    w = np.ones_like(observed) if weights is None else np.asarray(weights, dtype=np.float64)
    total = w.sum()
    return float((w * observed).sum() / total) if total > 0 else float("nan")


def clutter_occlusion(seen_scene: float, seen_alone: float, floor: float = 0.10) -> float:
    """1 - seen_scene / seen_alone, clipped to [0, 1]; NaN if seen_alone < floor (or not finite)."""
    if not (np.isfinite(seen_scene) and np.isfinite(seen_alone)) or seen_alone < floor:
        return float("nan")
    return float(np.clip(1.0 - seen_scene / seen_alone, 0.0, 1.0))


def clutter_feature(value: float) -> tuple[float, float]:
    """Policy feature for a clutter-occlusion value: (value, 1.0) if defined, else (0.0, 0.0).

    Undefined (NaN: the object shows < floor of its surface even alone) is encoded as clutter_occ = 0 plus a
    binary `clutter_occ_defined` flag, not as a learned value."""
    return (float(value), 1.0) if np.isfinite(value) else (0.0, 0.0)


def relevance_weights(points: np.ndarray, contacts: np.ndarray, s: float = 0.01) -> np.ndarray:
    """r(x) = max_c exp(-||x - c||^2 / s^2) for (N, 3) points and (C, 3) contacts; zeros if C == 0."""
    points = np.asarray(points, dtype=np.float64)
    contacts = np.asarray(contacts, dtype=np.float64).reshape(-1, 3)
    if len(contacts) == 0:
        return np.zeros(len(points))
    r = np.zeros(len(points))
    for i in range(0, len(contacts), 512):  # chunked to bound memory
        d2 = ((points[:, None, :] - contacts[None, i:i + 512, :]) ** 2).sum(-1)
        r = np.maximum(r, np.exp(-d2 / s**2).max(1))
    return r


def occlusion_record(scene_labels: dict, alone_labels: dict, cameras, weights: np.ndarray | None = None,
                     floor: float = 0.10) -> dict:
    """All occlusion quantities for one camera subset.

    scene_labels / alone_labels: {camera: (N,) strict surface labels} in the real scene and with the
    target alone. Returns seen_in_scene, seen_alone, fused_occ (= 1 - seen_in_scene), self_hidden
    (= 1 - seen_alone), clutter_occ, its bin, and the relevance-weighted versions if `weights` is given
    (relevant_seen_in_scene, relevant_seen_alone, relevant_fused_occ, relevant_self_hidden,
    relevant_clutter_occ, relevant_clutter_bin). `*clutter_occ` stays NaN when undefined (logged raw);
    `*clutter_occ_feature` / `*clutter_occ_defined` are the policy features (0 and flag 0 when undefined)."""
    cams = list(cameras)
    obs_scene = observed_any([scene_labels[c] for c in cams])
    obs_alone = observed_any([alone_labels[c] for c in cams])
    out = {}
    for prefix, w in (("", None), ("relevant_", weights)):
        if prefix and w is None:
            continue
        ss, sa = seen_fraction(obs_scene, w), seen_fraction(obs_alone, w)
        co = clutter_occlusion(ss, sa, floor)
        feat, defined = clutter_feature(co)
        out.update({f"{prefix}seen_in_scene": ss, f"{prefix}seen_alone": sa, f"{prefix}fused_occ": 1.0 - ss,
                    f"{prefix}self_hidden": 1.0 - sa, f"{prefix}clutter_occ": co, f"{prefix}clutter_bin": clutter_bin(co),
                    f"{prefix}clutter_occ_feature": feat, f"{prefix}clutter_occ_defined": defined})
    return out


# ---- Sensor-only occlusion estimate (usable at test time) ---------------------------
#
# surface_visibility() needs the true surface and segmentation, so it serves only as
# supervision. freespace_labels() needs only depth + camera parameters, so it can label
# *any* point (e.g. completion predictions) at test time:
#   FS_SURFACE   on the measured surface (|z - d| <= tol)
#   FS_HIDDEN    behind the measured surface: the camera could not see it, so geometry
#                there is plausible (it may be occluded by something else or by the object)
#   FS_FREE      in front of the measured surface: the camera saw through this space,
#                so a predicted point here contradicts the observation
#   FS_UNOBSERVED behind the camera, outside the image, or invalid depth

FS_SURFACE, FS_HIDDEN, FS_FREE, FS_UNOBSERVED = range(4)
FREESPACE_LABELS = ("surface", "hidden", "free", "unobserved")


def freespace_labels(
    points_world: np.ndarray,
    depth_mm: np.ndarray,
    K: np.ndarray,
    extrinsic_cv: np.ndarray,
    tol: float = 0.005,
    window: int = 1,
    invalid_is_free: bool = False,
) -> np.ndarray:
    """Label world points against one depth image (no segmentation, no ground truth).

    FREE is decided conservatively: the point must be in front of the measured depth at
    every pixel of the (2*window+1)^2 neighbourhood, so points just outside a silhouette
    edge are not called free because of sub-pixel misalignment. HIDDEN/SURFACE use the
    centre pixel. Invalid depth (0) counts as unknown, or as infinitely far when
    `invalid_is_free` (simulation: nothing within range along that ray).
    """
    H, W = depth_mm.shape
    pix, z = project(points_world, K, extrinsic_cv)
    labels = np.full(len(points_world), FS_UNOBSERVED, dtype=np.int8)
    rows, cols = np.floor(pix[:, 0]), np.floor(pix[:, 1])
    inside = (z > 0) & (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
    r, c, zi = rows[inside].astype(int), cols[inside].astype(int), z[inside]

    d = depth_mm.astype(np.float64) * DEPTH_UNIT_M
    invalid = depth_mm <= 0
    d_centre = d.copy()
    d_centre[invalid] = np.inf if invalid_is_free else np.nan
    # neighbourhood minimum for the conservative free test (unknown pixels block it)
    d_free = d.copy()
    d_free[invalid] = np.inf if invalid_is_free else -np.inf
    if window > 0:
        padded = np.pad(d_free, window, mode="edge")
        stack = [padded[i:i + H, j:j + W] for i in range(2 * window + 1) for j in range(2 * window + 1)]
        d_free = np.min(stack, axis=0)

    dc, df = d_centre[r, c], d_free[r, c]
    lab = np.full(len(r), FS_UNOBSERVED, dtype=np.int8)
    known = np.isfinite(dc) | (np.isinf(dc) & invalid_is_free)
    with np.errstate(invalid="ignore"):
        lab[known & (np.abs(zi - dc) <= tol)] = FS_SURFACE
        lab[known & (zi > dc + tol)] = FS_HIDDEN
        lab[known & (zi < df - tol)] = FS_FREE
    # in front of the centre depth but not of the whole neighbourhood: an edge case,
    # treat as surface-adjacent rather than a contradiction
    lab[known & (zi < dc - tol) & ~(zi < df - tol)] = FS_SURFACE
    labels[inside] = lab
    return labels


def combine_freespace(labels_per_view: list[np.ndarray]) -> np.ndarray:
    """Fuse views: FREE if any view saw through the point (one contradiction suffices);
    else SURFACE if any view measured it; else HIDDEN if any view had it behind a surface;
    else UNOBSERVED."""
    labels = np.stack(labels_per_view)
    out = np.full(labels.shape[1], FS_UNOBSERVED, dtype=np.int8)
    for value in (FS_HIDDEN, FS_SURFACE, FS_FREE):  # increasing precedence
        out[np.any(labels == value, axis=0)] = value
    return out


# ---- Sensor-only occlusion gate (decides whether completion runs) -------------------
#
# A target that is occluded by a closer surface has silhouette edges where the
# neighbouring pixel is *in front of* the target (an occluding contour); a fully visible
# target's silhouette is bounded by farther background (table, distant objects). The
# ratio of occluding-contour pixels to all silhouette-boundary pixels needs only depth
# and the target mask (the object-selection output), so it is usable at test time.
# Silhouette pixels on the image border are excluded (truncation is not occlusion).

def occlusion_boundary_ratio(depth_mm: np.ndarray, target_mask: np.ndarray, tol: float = 0.01) -> float:
    """Fraction of the target's boundary pixels whose 4-neighbour outside the mask is
    closer to the camera by more than `tol` metres (invalid depth = far). NaN if the
    mask is empty or has no interior boundary."""
    mask = np.asarray(target_mask, dtype=bool)
    if not mask.any():
        return float("nan")
    d = np.asarray(depth_mm, dtype=np.float64) * DEPTH_UNIT_M
    d[np.asarray(depth_mm) <= 0] = np.inf
    H, W = mask.shape
    boundary = np.zeros_like(mask)
    occluding = np.zeros_like(mask)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r0, r1 = max(dr, 0), H + min(dr, 0)
        c0, c1 = max(dc, 0), W + min(dc, 0)
        here = mask[r0 - dr:r1 - dr, c0 - dc:c1 - dc]  # pixel p
        nb_mask = mask[r0:r1, c0:c1]  # its neighbour p + (dr, dc)
        edge = here & ~nb_mask
        closer = d[r0:r1, c0:c1] < d[r0 - dr:r1 - dr, c0 - dc:c1 - dc] - tol
        boundary[r0 - dr:r1 - dr, c0 - dc:c1 - dc] |= edge
        occluding[r0 - dr:r1 - dr, c0 - dc:c1 - dc] |= edge & closer
    inner = np.zeros_like(mask)
    inner[1:-1, 1:-1] = True  # ignore pixels on the image border
    n = int((boundary & inner).sum())
    return float((occluding & inner).sum() / n) if n else float("nan")


def occlusion_gate(boundary_ratio: float, threshold: float = 0.15) -> bool:
    """Run completion when the occluding-contour ratio reaches the threshold (or is undefined:
    an empty/degenerate mask is treated as 'needs completion', the safe side)."""
    return bool(not np.isfinite(boundary_ratio) or boundary_ratio >= threshold)
