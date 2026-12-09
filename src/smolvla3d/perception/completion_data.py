"""Build completion/uncertainty supervision from a recorded episode (demo_io layout v2).

For a time step t, the sample contains (all world frame, metres):

  p_obs, rgb_obs, obs_camera   observed target points: depth pixels inside the target's
                               segmentation in each camera, back-projected and fused
                               (camera index kept per point = provenance), voxel-downsampled
  p_context, context_seg       observed non-target points near the target (collision context)
  p_complete                   points sampled on the target's true visual mesh at its true pose
  complete_label               SURFACE_LABELS per complete point, fused over cameras
                               (visible if any camera sees it)
  complete_label_per_view      (num_cameras, K) labels per camera
  camera_centers               (num_cameras, 3) camera optical centres (view directions)

Observed points come only from sensor data; ground truth only from privileged poses and
meshes. Nothing here moves or replaces an observed point.
"""

import numpy as np

from smolvla3d.data.demo_io import CAMERAS
from smolvla3d.perception.geometry import backproject, voxel_downsample
from smolvla3d.perception.meshes import sample_posed_surface
from smolvla3d.perception.occlusion import VISIBLE, combine_views, surface_visibility


def camera_params(ep: dict, cam: str, t: int) -> tuple[np.ndarray, np.ndarray]:
    """(K, extrinsic_cv) of a camera at step t; static cameras store a single copy."""
    K, E = ep["camera"][cam]["intrinsic_cv"], ep["camera"][cam]["extrinsic_cv"]
    if K.ndim == 3:
        K = K[t]
    if E.ndim == 3:
        E = E[t]
    return K.astype(np.float64), E.astype(np.float64)


def build_completion_sample(
    ep: dict,
    t: int,
    seg_ids: dict,
    cameras=CAMERAS,
    num_complete: int = 2048,
    voxel: float = 0.003,
    context_radius: float = 0.15,
    visibility_tol: float = 0.005,
    seed: int = 0,
    target: tuple[int, int, str] | None = None,
    per_camera_voxel: bool = False,
) -> dict:
    """One supervision sample for one target object at step t.

    `target` = (slot, segmentation id, model id) overrides the episode's target, so any
    object in the scene can serve as a completion target (generic completion does not
    depend on the instruction).
    """
    attrs = ep["attrs"]
    if target is None:
        target = (int(attrs["target_idx"]), int(attrs["target_seg_id"]), attrs["target_model_id"])
    target_slot, target_id, target_model = int(target[0]), int(target[1]), target[2]
    target_pose = ep["privileged"]["object_poses"][t, target_slot]

    obs_pts, obs_rgb, obs_cam, ctx_pts, ctx_seg, labels_per_view, centers = [], [], [], [], [], [], []
    p_complete = sample_posed_surface(target_model, target_pose, num_complete, seed=seed)

    for ci, cam in enumerate(cameras):
        K, E = camera_params(ep, cam, t)
        centers.append(-E[:, :3].T @ E[:, 3])  # camera centre in world: -R^T t
        depth = ep["obs"][cam]["depth"][t]
        seg = ep["obs"][cam]["segmentation"][t]
        rgb = ep["obs"][cam]["rgb"][t]
        pts, pix = backproject(depth, K, E, mask=seg == target_id)
        obs_pts.append(pts)
        obs_rgb.append(rgb[pix[:, 0], pix[:, 1]])
        obs_cam.append(np.full(len(pts), ci, dtype=np.int8))

        other = (seg != target_id) & np.isin(seg, seg_ids["objects"] + seg_ids["robot"] + seg_ids["support"])
        cpts, cpix = backproject(depth, K, E, mask=other)
        near = np.linalg.norm(cpts - target_pose[:3], axis=1) <= context_radius
        ctx_pts.append(cpts[near])
        ctx_seg.append(seg[cpix[near, 0], cpix[near, 1]])

        labels_per_view.append(
            surface_visibility(p_complete, depth, seg, K, E, target_id, seg_ids["objects"], seg_ids["robot"], visibility_tol)
        )

    p_obs = np.concatenate(obs_pts) if obs_pts else np.zeros((0, 3))
    if voxel > 0 and per_camera_voxel:
        # thin each camera's points on its own, so any camera subset of the stored points equals what that
        # subset alone would have produced (union-level thinning would credit shared points to one camera)
        offsets = np.cumsum([0] + [len(x) for x in obs_pts])
        keep = np.concatenate([offsets[i] + voxel_downsample(obs_pts[i], voxel) if len(obs_pts[i]) else np.zeros(0, int)
                               for i in range(len(obs_pts))]).astype(int)
    else:
        keep = voxel_downsample(p_obs, voxel) if voxel > 0 else np.arange(len(p_obs))
    p_ctx = np.concatenate(ctx_pts)
    keep_ctx = voxel_downsample(p_ctx, voxel) if voxel > 0 else np.arange(len(p_ctx))
    label = combine_views(labels_per_view)
    return dict(
        p_obs=p_obs[keep].astype(np.float32),
        rgb_obs=np.concatenate(obs_rgb)[keep],
        obs_camera=np.concatenate(obs_cam)[keep],
        p_context=p_ctx[keep_ctx].astype(np.float32),
        context_seg=np.concatenate(ctx_seg)[keep_ctx],
        p_complete=p_complete.astype(np.float32),
        complete_label=label,
        complete_label_per_view=np.stack(labels_per_view),
        camera_centers=np.stack(centers).astype(np.float32),
        visible_fraction=float(np.mean(label == VISIBLE)),
        meta=dict(seed=attrs["seed"], t=t, target_slot=target_slot, target_model_id=target_model,
                  is_episode_target=target_slot == int(attrs["target_idx"]),
                  instruction=attrs["instruction"], cameras=list(cameras)),
    )
