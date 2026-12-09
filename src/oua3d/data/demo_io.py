"""Raw demonstration storage (HDF5), one group per episode.

Layout v3 of group `ep_<seed:06d>` (or `ep_<seed:06d>_t<slot:02d>` when a file holds several targets of one
layout; attrs `seed` is the layout seed either way) (T actions, T+1 observations; obs[t] is seen before actions[t]):

    obs/<cam>/rgb            (T+1, H, W, 3) uint8    <cam> in RECORDED_CAMERAS (v2: base_camera, hand_camera)
    obs/<cam>/depth          (T+1, H, W)    int16    millimetres (ManiSkill), 0 = invalid
    obs/<cam>/segmentation   (T+1, H, W)    int16    actor segmentation ids
    obs/qpos, obs/qvel       (T+1, 9)       float32  Panda joints (7 arm + 2 finger)
    obs/tcp_pose             (T+1, 7)       float32  [x, y, z, qw, qx, qy, qz], world frame
    actions                  (T, 7)         float32  normalized pd_ee_delta_pose actions
    env_states               (T+1, S)       float32  ManiSkill flat state (exact replay / re-rendering)
    info/<key>               (T,)                    per-step task info after each action
    privileged/target_pose   (T+1, 7)       float32
    privileged/object_poses  (T+1, K, 7)    float32  all objects, slot order = attrs scene_model_ids
    camera/<static cam>/{intrinsic_cv (3,3), extrinsic_cv (3,4), cam2world_gl (4,4)}  base / left / right
    camera/hand_camera/{intrinsic_cv, extrinsic_cv, cam2world_gl} with a leading (T+1,) axis (moves with the wrist)

Episode metadata (seed, instruction, target, scene, outcome, expert grasp, env
kwargs, code version) is stored as group attributes; lists/dicts as JSON strings.
File attribute `layout_version` = 3. v3 (2026-11-11) adds the static `left_camera` / `right_camera` and
uses ManiSkill's stock across-table `base_camera`; v2 files (2026-10-31 .. 11-06) hold base + wrist only,
and their base_camera is the old over-the-shoulder view (file attribute `base_camera` records the pose).
v2 and v3 read the same way. (The first pilot used layout 1: obs/{rgb,depth,segmentation} from a single
base camera; it is not readable as layout 2 or 3.)
"""

import json

import h5py
import numpy as np

LAYOUT_VERSION = 3
IMAGE_KEYS = ("rgb", "depth", "segmentation")
# Views that perception / occlusion measurement use by default (present in v2 and v3 files).
CAMERAS = ("base_camera", "hand_camera")
# Everything the recorder stores in v3 (the env's static cameras + the wrist camera).
RECORDED_CAMERAS = ("base_camera", "left_camera", "right_camera", "hand_camera")


def episode_cameras(group) -> tuple[str, ...]:
    """Cameras present in a stored episode (h5py group or loaded dict), RECORDED_CAMERAS order first."""
    present = set(group["obs"].keys())
    known = [c for c in RECORDED_CAMERAS if c in present]
    return tuple(known + sorted(c for c in present if c.endswith("_camera") and c not in known))


def episode_name(seed: int, target_slot: int | None = None) -> str:
    """`ep_<seed:06d>`, or `ep_<seed:06d>_t<slot:02d>` when several targets of one layout are recorded."""
    return f"ep_{seed:06d}" if target_slot is None else f"ep_{seed:06d}_t{int(target_slot):02d}"


def _write_tree(group: h5py.Group, tree: dict, path: str = ""):
    for key, value in tree.items():
        if isinstance(value, dict):
            _write_tree(group.create_group(key), value, f"{path}/{key}")
            continue
        array = np.asarray(value)
        if key in IMAGE_KEYS and path.startswith("/obs"):
            # one frame per chunk: fast random access to individual frames
            group.create_dataset(key, data=array, chunks=(1,) + array.shape[1:], compression="lzf")
        else:
            group.create_dataset(key, data=array)


def _validate(g: h5py.Group, T: int):
    expected = T + 1

    def check(node: h5py.Group, path: str):
        for k, v in node.items():
            if isinstance(v, h5py.Group):
                check(v, f"{path}/{k}")
            elif len(v) != expected:
                raise ValueError(f"{path}/{k} has {len(v)} entries, expected T+1 = {expected}")

    check(g["obs"], "obs")
    for name in ("env_states",):
        if len(g[name]) != expected:
            raise ValueError(f"{name} must have T+1 = {expected} entries")
    for k, v in g["info"].items():
        if len(v) != T:
            raise ValueError(f"info/{k} has {len(v)} entries, expected T = {T}")


def write_episode(h5: h5py.File, seed: int, episode: dict, attrs: dict, target_slot: int | None = None) -> h5py.Group:
    """episode: nested dict of arrays following the layout above; attrs: metadata."""
    name = episode_name(seed, target_slot)
    if name in h5:
        raise ValueError(f"{name} already exists in {h5.filename}")
    g = h5.create_group(name)
    try:
        _write_tree(g, episode)
        _validate(g, len(episode["actions"]))
    except Exception:
        del h5[name]  # never leave a half-written episode behind
        raise
    for key, value in attrs.items():
        g.attrs[key] = json.dumps(value) if isinstance(value, (list, dict, tuple)) else value
    return g


def read_attrs(group: h5py.Group) -> dict:
    out = {}
    for key, value in group.attrs.items():
        if isinstance(value, str) and value[:1] in "[{":
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
        out[key] = value.item() if isinstance(value, np.generic) else value
    return out


def read_episode(group: h5py.Group, load_images: bool = True) -> dict:
    """Load one episode into memory as a nested dict of numpy arrays (+ 'attrs')."""

    def load(g):
        out = {}
        for k, v in g.items():
            if isinstance(v, h5py.Group):
                out[k] = load(v)
            elif load_images or k not in IMAGE_KEYS:
                out[k] = v[()]
        return out

    ep = load(group)
    ep["attrs"] = read_attrs(group)
    return ep


def list_episodes(h5: h5py.File) -> list[str]:
    return sorted(k for k in h5.keys() if k.startswith("ep_"))
