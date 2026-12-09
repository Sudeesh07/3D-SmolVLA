"""OUAPick: language-specified target-object picking from tabletop clutter (ManiSkill 3).

Registers two envs that share all task logic:
  * OUAPickSingle-v0   one YCB object  (controlled single-object picking)
  * OUAPickClutter-v0  several YCB objects (cluttered target-object picking)

Why not the stock tasks: PickClutterYCB-v1 has no success criterion, samples its
target with unseeded torch.randint once per scene build (and from the wrong
sub-scene when num_envs > 1), and its layout file's server is unreachable from
the cluster; PickSingleYCB-v1 measures "carry to a goal", not picking.

Task definition:
  * cameras: `base_camera`, ManiSkill's
    stock across-the-table view of the YCB tasks (BASE_CAMERA_*, facing the robot); two more fixed
    views `left_camera` / `right_camera` from either side of the table (EXTRA_CAMERAS); and
    `hand_camera` on the wrist (robot "panda_wristcam", the default). All camera_res².
  * objects: from an object set (default "v1"); some objects are distractor-only
    and never chosen as target. Every scene has at least one eligible target.
  * target: sampled per episode among eligible objects from the seeded episode RNG;
    instruction "pick up the {category}" (category names are unique within a scene).
    `env.reset(seed=s, options={"target_slot": j})` (num_envs == 1) keeps the scene of seed s
    unchanged and makes eligible slot j the target instead (several targets per layout);
    `default_target_idx` keeps the seed's own target.
  * success: target grasped AND lifted >= lift_height above its initial height,
    held for hold_steps consecutive control steps.
  * collision: any robot link in contact with a non-target object (force above
    contact_force_threshold). Non-target displacement > displacement_threshold
    is logged separately as a disturbance. Neither ends the episode.

All randomness (object choice at reconfiguration, layout, yaw, target, robot
init noise) comes from `_batched_episode_rng`, so the reset seed determines the
episode on both CPU and GPU simulation.

"""

from typing import Union

import numpy as np
import sapien
import torch

from mani_skill.agents.robots import Panda, PandaWristCam
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs import Actor, Pose
from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig

from smolvla3d.envs.layout import Footprint, sample_layout, sample_layout_near_target
from smolvla3d.envs.object_sets import OBJECT_SETS, instruction_for

# Panda rest pose used by the stock YCB picking tasks (arm raised above the table)
PANDA_INIT_QPOS = np.array([0.0, 0, 0, -np.pi * 2 / 3, 0, np.pi * 2 / 3, np.pi / 4, 0.04, 0.04])
DROP_CLEARANCE = 1e-3  # objects are spawned this far above the table to avoid initial penetration

# base_camera: ManiSkill's stock camera of PickSingleYCB / PickClutterYCB (mani_skill 3.0.1), across the
# table facing the robot (robot base at x = -0.615). The arm hides the target from this side while grasping,
# which the side and wrist cameras make up for. Our resolution is camera_res (stock: 128).
BASE_CAMERA_EYE = (0.3, 0.0, 0.6)
BASE_CAMERA_TARGET = (-0.1, 0.0, 0.1)
BASE_CAMERA_FOV = np.pi / 2

# Additional fixed views: one from each side of the table (+y is the robot's left),
# looking at the workspace centre.
EXTRA_CAMERAS: dict[str, dict] = {
    "left_camera": dict(eye=(-0.05, 0.55, 0.50), target=(0.0, 0.0, 0.05), fov=np.deg2rad(50)),
    "right_camera": dict(eye=(-0.05, -0.55, 0.50), target=(0.0, 0.0, 0.05), fov=np.deg2rad(50)),
}

# An over-the-shoulder base view used by early demo files (layout v2), kept for reference / ablations:
# pass extra_cameras={"shoulder_camera": SHOULDER_CAMERA} or base_camera_eye/target/fov from it.
SHOULDER_CAMERA = dict(eye=(-0.55, 0.40, 0.60), target=(0.0, 0.0, 0.05), fov=np.deg2rad(60))


def yaw_to_quat_wxyz(yaw: torch.Tensor) -> torch.Tensor:
    half = yaw / 2
    zeros = torch.zeros_like(half)
    return torch.stack([torch.cos(half), zeros, zeros, torch.sin(half)], dim=-1)


@register_env("OUAPickClutter-v0", max_episode_steps=150, asset_download_ids=["ycb"])
class OUAPickEnv(BaseEnv):
    SUPPORTED_ROBOTS = ["panda", "panda_wristcam"]
    SUPPORTED_REWARD_MODES = ["sparse", "none"]
    agent: Union[Panda, PandaWristCam]

    def __init__(
        self,
        *args,
        robot_uids="panda_wristcam",
        robot_init_qpos_noise: float = 0.02,
        num_objects: int = 5,
        object_set: str = "v1",
        region: tuple[float, float, float, float] = (-0.12, 0.12, -0.20, 0.20),
        min_gap: float = 0.005,
        layout_mode: str = "uniform",
        near_count: int = 3,
        near_radius: tuple[float, float] = (0.06, 0.12),
        lift_height: float = 0.10,
        hold_steps: int = 10,
        contact_force_threshold: float = 1e-2,
        displacement_threshold: float = 0.02,
        camera_res: int = 256,
        base_camera_eye: tuple[float, float, float] = BASE_CAMERA_EYE,
        base_camera_target: tuple[float, float, float] = BASE_CAMERA_TARGET,
        base_camera_fov: float = BASE_CAMERA_FOV,
        extra_cameras: dict[str, dict] | None = None,
        num_envs: int = 1,
        reconfiguration_freq=None,
        **kwargs,
    ):
        if object_set not in OBJECT_SETS:
            raise ValueError(f"unknown object_set {object_set!r}; options: {list(OBJECT_SETS)}")
        self.object_set = OBJECT_SETS[object_set]
        # sorted so that seeds map to the same objects across runs
        self.all_model_ids = sorted(self.object_set.names)
        self.target_pool = sorted(self.object_set.target_ids)
        if not self.target_pool:
            raise ValueError(f"object_set {object_set!r} has no target-eligible objects")
        if not 1 <= num_objects <= len(self.all_model_ids):
            raise ValueError(f"num_objects must be in [1, {len(self.all_model_ids)}], got {num_objects}")
        self.num_objects = num_objects
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.region = tuple(region)
        self.min_gap = min_gap
        # 2026-11-13 near-target mode: target placed first, `near_count` distractors within a gap drawn
        # uniformly from `near_radius` (m) per episode. "uniform" keeps the original RNG stream bit-identical.
        if layout_mode not in ("uniform", "near_target"):
            raise ValueError(f"layout_mode must be 'uniform' or 'near_target', got {layout_mode!r}")
        self.layout_mode, self.near_count, self.near_radius = layout_mode, int(near_count), tuple(near_radius)
        self.lift_height = lift_height
        self.hold_steps = hold_steps
        self.contact_force_threshold = contact_force_threshold
        self.displacement_threshold = displacement_threshold
        self.camera_res = camera_res
        self.base_camera_eye = tuple(base_camera_eye)
        self.base_camera_target = tuple(base_camera_target)
        self.base_camera_fov = base_camera_fov
        # None -> EXTRA_CAMERAS; {} -> base + wrist only. Each value: dict(eye, target, fov [rad]).
        self.extra_cameras = {k: dict(v) for k, v in (EXTRA_CAMERAS if extra_cameras is None else extra_cameras).items()}
        if robot_uids == "panda_wristcam":
            # wrist camera at the same resolution as the base camera unless the caller overrides it
            sensor_configs = dict(kwargs.pop("sensor_configs", None) or {})
            sensor_configs["hand_camera"] = {"width": camera_res, "height": camera_res, **sensor_configs.get("hand_camera", {})}
            kwargs["sensor_configs"] = sensor_configs
        if reconfiguration_freq is None:
            # one env: new object set every episode; parallel envs: keep objects, resample layouts
            reconfiguration_freq = 1 if num_envs == 1 else 0
        super().__init__(
            *args,
            robot_uids=robot_uids,
            num_envs=num_envs,
            reconfiguration_freq=reconfiguration_freq,
            **kwargs,
        )

    @property
    def _default_sim_config(self):
        return SimConfig(
            gpu_memory_config=GPUMemoryConfig(max_rigid_contact_count=2**21, max_rigid_patch_count=2**19)
        )

    @property
    def _default_sensor_configs(self):
        # fixed external cameras: base_camera (stock across-table view) + self.extra_cameras
        pose = sapien_utils.look_at(eye=list(self.base_camera_eye), target=list(self.base_camera_target))
        configs = [CameraConfig("base_camera", pose, self.camera_res, self.camera_res, self.base_camera_fov, 0.01, 100)]
        for name, c in self.extra_cameras.items():
            pose = sapien_utils.look_at(eye=list(c["eye"]), target=list(c["target"]))
            configs.append(CameraConfig(name, pose, self.camera_res, self.camera_res, float(c["fov"]), 0.01, 100))
        return configs

    @property
    def static_cameras(self) -> tuple[str, ...]:
        """Names of the fixed (non-wrist) cameras, base_camera first."""
        return ("base_camera",) + tuple(self.extra_cameras)

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.6, 0.7, 0.6], [0.0, 0.0, 0.35])
        return CameraConfig("render_camera", pose, 512, 512, 1, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(env=self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()

        K = self.num_objects
        self.scene_model_ids: list[list[str]] = []
        self._scene_objs: list[list[Actor]] = []
        for i in range(self.num_envs):
            # one guaranteed target-eligible object, the rest from the whole set, in random slot order
            rng = self._batched_episode_rng[i]
            first = self.target_pool[rng.randint(len(self.target_pool))]
            rest_pool = [m for m in self.all_model_ids if m != first]
            rest = [rest_pool[c] for c in rng.choice(len(rest_pool), size=K - 1, replace=False)] if K > 1 else []
            model_ids = [first] + rest
            model_ids = [model_ids[o] for o in rng.permutation(K)]
            objs = []
            for j, model_id in enumerate(model_ids):
                builder = actors.get_actor_builder(self.scene, id=f"ycb:{model_id}")
                # park objects far apart until _initialize_episode places them
                builder.initial_pose = sapien.Pose(p=[0, 0, 1.0 + 0.5 * j])
                builder.set_scene_idxs([i])
                obj = builder.build(name=f"env{i}_slot{j}_{model_id}")
                self.remove_from_state_dict_registry(obj)
                objs.append(obj)
            self.scene_model_ids.append(model_ids)
            self._scene_objs.append(objs)

        # slot j = the j-th object of every sub-scene, merged so poses/contacts are batched
        self.obj_slots: list[Actor] = []
        for j in range(K):
            slot = Actor.merge([self._scene_objs[i][j] for i in range(self.num_envs)], name=f"slot{j}")
            self.add_to_state_dict_registry(slot)
            self.obj_slots.append(slot)

        B, dev = self.num_envs, self.device
        self.target_idx = torch.zeros(B, dtype=torch.long, device=dev)
        # the target the seed draws; near-target layouts are built around it. Differs from target_idx only when
        # reset(options={"target_slot": j}) picks another object of the same scene.
        self.default_target_idx = torch.zeros(B, dtype=torch.long, device=dev)
        self.init_obj_pos = torch.zeros(B, K, 3, device=dev)
        self.target_init_z = torch.zeros(B, device=dev)
        self.hold_counter = torch.zeros(B, dtype=torch.long, device=dev)
        self.collided_ever = torch.zeros(B, dtype=torch.bool, device=dev)
        self.disturbed_ever = torch.zeros(B, dtype=torch.bool, device=dev)
        self._last_eval_step = torch.full((B,), -1, dtype=torch.long, device=dev)
        self.instructions: list[str] = [""] * B

    def _after_reconfigure(self, options: dict):
        # object-frame collision bounds -> table footprint and resting height
        self.footprints: list[list[Footprint]] = []
        zs = []
        for objs in self._scene_objs:
            fps, z_row = [], []
            for obj in objs:
                bounds = obj.get_first_collision_mesh(to_world_frame=False).bounds
                fps.append(Footprint.from_bounds(bounds))
                z_row.append(-float(bounds[0, 2]))  # origin height that puts the mesh bottom at z=0
            self.footprints.append(fps)
            zs.append(z_row)
        self.object_zs = torch.tensor(zs, dtype=torch.float32, device=self.device)  # (B, K)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        forced = (options or {}).get("target_slot")
        if forced is not None and len(env_idx) != 1:
            raise NotImplementedError("options['target_slot'] needs a single env")
        with torch.device(self.device):
            b, K = len(env_idx), self.num_objects
            self.table_scene.initialize(env_idx)
            defaults = torch.zeros(b, dtype=torch.long)

            pos = torch.zeros(b, K, 3)
            yaw = torch.zeros(b, K)
            targets = torch.zeros(b, dtype=torch.long)
            qpos = np.tile(PANDA_INIT_QPOS, (b, 1))
            for n, i in enumerate(env_idx.tolist()):
                rng = self._batched_episode_rng[i]
                eligible = [j for j, m in enumerate(self.scene_model_ids[i]) if m in self.object_set.target_ids]
                if self.layout_mode == "uniform":
                    layout = sample_layout(self.footprints[i], self.region, rng, min_gap=self.min_gap)
                    targets[n] = eligible[rng.randint(len(eligible))]
                else:  # near_target: the target must be known before the layout
                    targets[n] = eligible[rng.randint(len(eligible))]
                    radius = rng.uniform(*self.near_radius)
                    layout = sample_layout_near_target(self.footprints[i], self.region, rng, int(targets[n]),
                                                       self.near_count, radius, min_gap=self.min_gap)
                defaults[n] = targets[n]
                if forced is not None:
                    # same RNG draws as without the option, so the scene (layout, yaw, robot noise) is unchanged
                    if int(forced) not in eligible:
                        raise ValueError(f"target_slot {forced} is not target-eligible (eligible slots {eligible})")
                    targets[n] = int(forced)
                pos[n, :, :2] = torch.as_tensor(layout.positions_xy, dtype=torch.float32)
                pos[n, :, 2] = self.object_zs[i] + DROP_CLEARANCE
                yaw[n] = torch.as_tensor(layout.yaws, dtype=torch.float32)
                qpos[n, :-2] += rng.normal(0, self.robot_init_qpos_noise, qpos.shape[1] - 2)
                name = self.object_set.names[self.scene_model_ids[i][int(targets[n])]]
                self.instructions[i] = instruction_for(name)

            quat = yaw_to_quat_wxyz(yaw)
            for j, slot in enumerate(self.obj_slots):
                slot.set_pose(Pose.create_from_pq(p=pos[:, j], q=quat[:, j]))

            self.agent.reset(torch.as_tensor(qpos, dtype=torch.float32))
            self.agent.robot.set_root_pose(sapien.Pose([-0.615, 0, 0]))

            self.target_idx[env_idx] = targets
            self.default_target_idx[env_idx] = defaults
            self.init_obj_pos[env_idx] = pos
            self.target_init_z[env_idx] = pos[torch.arange(b), targets, 2]
            self.hold_counter[env_idx] = 0
            self.collided_ever[env_idx] = False
            self.disturbed_ever[env_idx] = False
            self._last_eval_step[env_idx] = -1

    # ---- task state helpers -------------------------------------------------

    def _slot_positions(self) -> torch.Tensor:
        return torch.stack([slot.pose.p for slot in self.obj_slots], dim=1)  # (B, K, 3)

    def _robot_contact_force(self, slot: Actor) -> torch.Tensor:
        """(B,) total contact-force magnitude between any robot link and this object slot."""
        total = torch.zeros(self.num_envs, device=self.device)
        for link in self.agent.robot.links:
            total = total + torch.linalg.norm(self.scene.get_pairwise_contact_forces(link, slot), dim=-1)
        return total

    def target_segmentation_ids(self) -> torch.Tensor:
        """(B,) actor segmentation id of each env's target (matches camera segmentation images)."""
        ids = torch.stack([slot.per_scene_id for slot in self.obj_slots], dim=1)
        return ids[torch.arange(self.num_envs, device=self.device), self.target_idx]

    def target_pose(self) -> torch.Tensor:
        """(B, 7) target pose [x, y, z, qw, qx, qy, qz] (privileged; for experts and evaluation)."""
        poses = torch.stack([slot.pose.raw_pose for slot in self.obj_slots], dim=1)
        return poses[torch.arange(self.num_envs, device=self.device), self.target_idx]

    def eligible_target_slots(self, i: int = 0) -> list[int]:
        """Slots of sub-scene i that can be the target (valid values of reset option 'target_slot')."""
        return [j for j, m in enumerate(self.scene_model_ids[i]) if m in self.object_set.target_ids]

    def target_model_ids(self) -> list[str]:
        idx = self.target_idx.tolist()
        return [self.scene_model_ids[i][idx[i]] for i in range(self.num_envs)]

    # ---- ManiSkill hooks ----------------------------------------------------

    def evaluate(self):
        B = self.num_envs
        ar = torch.arange(B, device=self.device)
        tgt = self.target_idx

        pos = self._slot_positions()
        lift = pos[ar, tgt, 2] - self.target_init_z
        is_lifted = lift >= self.lift_height
        grasping = torch.stack([self.agent.is_grasping(slot) for slot in self.obj_slots], dim=1)
        is_grasping_target = grasping[ar, tgt]

        non_target = torch.ones(B, self.num_objects, dtype=torch.bool, device=self.device)
        non_target[ar, tgt] = False
        contact = torch.stack([self._robot_contact_force(slot) for slot in self.obj_slots], dim=1)
        robot_object_contact = ((contact > self.contact_force_threshold) & non_target).any(dim=1)
        robot_nontarget_contact = robot_object_contact
        displacement = torch.linalg.norm(pos - self.init_obj_pos, dim=-1)
        max_nontarget_disp = torch.where(non_target, displacement, torch.zeros_like(displacement)).max(dim=1).values
        disturbed = max_nontarget_disp > self.displacement_threshold

        # episode accumulators advance once per control step, however often evaluate() is called
        step = self.elapsed_steps.to(torch.long)
        new_step = step > self._last_eval_step
        holding = is_grasping_target & is_lifted
        counted = torch.where(holding, self.hold_counter + 1, torch.zeros_like(self.hold_counter))
        self.hold_counter = torch.where(new_step, counted, self.hold_counter)
        self.collided_ever |= new_step & robot_nontarget_contact
        self.disturbed_ever |= new_step & disturbed
        self._last_eval_step = torch.where(new_step, step, self._last_eval_step)

        return dict(
            success=self.hold_counter >= self.hold_steps,
            is_grasping_target=is_grasping_target,
            is_lifted=is_lifted,
            lift=lift,
            hold_counter=self.hold_counter.clone(),
            robot_nontarget_contact=robot_nontarget_contact,
            collided=self.collided_ever.clone(),
            max_nontarget_displacement=max_nontarget_disp,
            disturbed=self.disturbed_ever.clone(),
            target_idx=tgt.clone(),
        )

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if "state" in self.obs_mode:
            target_pose = self.target_pose()
            obs.update(target_pose=target_pose, tcp_to_target_pos=target_pose[:, :3] - self.agent.tcp.pose.p)
        return obs


@register_env("OUAPickSingle-v0", max_episode_steps=150, asset_download_ids=["ycb"])
class OUAPickSingleEnv(OUAPickEnv):
    """Single-object variant: same task logic, one object in a smaller region."""

    def __init__(self, *args, num_objects: int = 1, region=(-0.1, 0.1, -0.1, 0.1), **kwargs):
        super().__init__(*args, num_objects=num_objects, region=region, **kwargs)
