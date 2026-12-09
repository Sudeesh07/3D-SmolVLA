"""Re-render OUAPick camera views with chosen actors hidden (CPU simulation only).

Used to obtain the target's amodal silhouette (everything except the target hidden)
and to separate occlusion by clutter from occlusion by the robot. Hiding only switches
off render-body visibility, so physics is untouched; visibility is always restored.
"""

from contextlib import contextmanager

import numpy as np
import sapien
import torch


def _render_bodies_of_objects(u, keep_slot: int | None):
    bodies = []
    for j, obj in enumerate(u._scene_objs[0]):
        if j != keep_slot:
            bodies += [o.find_component_by_type(sapien.render.RenderBodyComponent) for o in obj._objs]
    return [b for b in bodies if b is not None]


def _render_bodies_of_robot(u):
    bodies = [link._objs[0].entity.find_component_by_type(sapien.render.RenderBodyComponent) for link in u.agent.robot.links]
    return [b for b in bodies if b is not None]


@contextmanager
def hidden(bodies):
    old = [b.visibility for b in bodies]
    try:
        for b in bodies:
            b.visibility = 0
        yield
    finally:
        for b, v in zip(bodies, old):
            b.visibility = v


def segmentation_ids(u) -> dict:
    """Segmentation-id groups for one OUAPick env (num_envs == 1).

    'objects' = every scene object (the "other objects" of occlusion labels); 'slots' = the same objects in
    slot order (kept as a separate key for callers that distinguish them).
    """
    robot = sorted(int(link.per_scene_id[0]) for link in u.agent.robot.links)
    slots = [int(slot.per_scene_id[0]) for slot in u.obj_slots]
    objects = list(slots)
    names = {int(k): getattr(v, "name", str(v)) for k, v in u.segmentation_id_map.items()}
    support = sorted(k for k, n in names.items() if n in ("table-workspace", "ground"))
    return dict(robot=robot, objects=objects, slots=slots, support=support, names=names)


def render_views(u, cameras=("base_camera", "hand_camera"), hide_objects: bool = False,
                 hide_robot: bool = False, keep_slot: int | None = None) -> dict:
    """Render the current state; returns {camera: {'depth': int16 (H, W), 'segmentation': int16 (H, W)}}.

    hide_objects hides every object except slot `keep_slot`;
    hide_robot hides all robot links.
    """
    if u.scene.gpu_sim_enabled or u.num_envs != 1:
        raise NotImplementedError("amodal rendering supports CPU simulation with num_envs == 1")
    bodies = []
    if hide_objects:
        bodies += _render_bodies_of_objects(u, keep_slot)
    if hide_robot:
        bodies += _render_bodies_of_robot(u)
    with hidden(bodies):
        obs = u.get_obs()
    out = {}
    for cam in cameras:
        data = obs["sensor_data"][cam]
        out[cam] = {
            "depth": data["depth"][0, ..., 0].cpu().numpy().copy(),
            "segmentation": data["segmentation"][0, ..., 0].cpu().numpy().copy(),
        }
    return out


def set_state(u, env_state: np.ndarray):
    u.set_state(torch.as_tensor(np.asarray(env_state, dtype=np.float32))[None])
