"""Record scripted-expert demonstrations on OUAPick to a raw HDF5 file.

Every attempt is logged to <out>.attempts.jsonl; only episodes passing --keep are
written to <out> (default: clean successes = success and no robot/non-target
contact). Layout: see src/smolvla3d/data/demo_io.py.

Seed plan: demos use 20000+ (clutter) and 30000+ (single); development evaluation uses 500-599 and the
reserved final evaluation 50000+, so demo and evaluation scenes never overlap.

Mixed layouts and several targets per layout (--config, e.g. configs/demos/mixed_v1.yaml): seed s
gets layout cell cells[s % len(cells)] (K objects x uniform / near-target), so a shard's cells do not
depend on --seed-start. On each layout the seed's own target is recorded first, then up to
targets_per_layout - 1 other target-eligible objects of the same scene (reset option `target_slot`;
the scene is unchanged, only the instruction and target differ). Episodes are then named
ep_<seed>_t<slot> and carry their own env_kwargs / cell attributes.

The file is written as <out>.partial and renamed when the run finishes, so a killed run never leaves a
file that looks complete; rerunning the same command restarts that shard (run shards in parallel and
skip the ones whose output exists).

Example (smolvla3d env, A6000/A40/A100 node):
    PYTHONPATH=src python scripts/record_demos.py --env-id OUAPickClutter-v0 \
        --num-attempts 50 --seed-start 20000 \
        --out $SMOLVLA3D_ROOT/data/demos/pilot/ouapick_clutter_pilot.h5
    PYTHONPATH=src python scripts/record_demos.py --config configs/demos/mixed_v1.yaml \
        --num-attempts 60 --seed-start 21000 --out $SMOLVLA3D_ROOT/data/demos/mixed_v1/s21000-21059.h5
"""

import argparse
import json
import os
import subprocess
import time

import gymnasium as gym
import h5py
import numpy as np
import torch
import yaml

import smolvla3d
import smolvla3d.envs.ouapick  # noqa: F401  (registers envs)
from smolvla3d.data.demo_io import IMAGE_KEYS, LAYOUT_VERSION, write_episode
from smolvla3d.experts.action_noise import check_config, noise_rng, perturb
from smolvla3d.experts.scripted_picker import ScriptedPicker, Phase, GRIPPER_OPEN
from smolvla3d.utils.run_info import add_smoke_flag, apply_smoke

INFO_KEYS = (
    "success",
    "is_grasping_target",
    "is_lifted",
    "lift",
    "hold_counter",
    "robot_nontarget_contact",
    "collided",
    "max_nontarget_displacement",
    "disturbed",
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--env-id", default="OUAPickClutter-v0")
    p.add_argument("--num-attempts", type=int, default=50)
    p.add_argument("--seed-start", type=int, required=True)
    p.add_argument("--camera-res", type=int, default=256)
    p.add_argument("--keep", choices=["clean", "success", "all"], default="clean")
    p.add_argument("--config", default=None,
                   help="YAML with env_id, cells {name: env kwargs} and targets_per_layout (mixed layouts); "
                        "without it every seed uses the env defaults and its own target only")
    p.add_argument("--recovery-start", action="store_true",
                   help="Physically approach an offset pose, then record expert recovery only")
    p.add_argument("--out", required=True, help="output .h5 path; must not exist")
    add_smoke_flag(p)
    args = p.parse_args()
    args.smoke_overrides = apply_smoke(args, num_attempts=3)
    args.cfg = yaml.safe_load(open(args.config)) if args.config else None
    if args.cfg is not None:
        args.env_id = args.cfg.get("env_id", args.env_id)
        if args.cfg.get("action_noise"):
            check_config(args.cfg["action_noise"])
            if args.recovery_start:
                p.error("action_noise and --recovery-start are separate experiments; use one")
    return args


def layout_plan(cfg: dict | None) -> tuple[list[tuple[str, dict]], int]:
    """[(cell name, env kwargs)] in config order, and targets per layout (1 without a config)."""
    if cfg is None:
        return [("default", {})], 1
    cells = [(name, dict(kw)) for name, kw in cfg["cells"].items()]
    for _, kw in cells:
        if "near_radius" in kw:
            kw["near_radius"] = tuple(kw["near_radius"])
    return cells, int(cfg.get("targets_per_layout", 1))


def target_slots(seed: int, eligible: list[int], default: int, n: int) -> list[int]:
    """The seed's own target first, then up to n-1 other eligible slots drawn from a separate seeded stream."""
    others = [j for j in eligible if j != default]
    rng = np.random.default_rng([seed, 1])
    extra = [others[k] for k in rng.permutation(len(others))[: max(0, n - 1)]]
    return [default] + extra


def code_version() -> str:
    try:
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return subprocess.check_output(
            ["git", "-C", repo, "describe", "--always", "--dirty"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def to_np(x) -> np.ndarray:
    # always copy: ManiSkill reuses render buffers, so a view could change after later steps
    return x.detach().cpu().numpy().copy() if torch.is_tensor(x) else np.array(x, copy=True)


CAMERA_PARAM_KEYS = ("intrinsic_cv", "extrinsic_cv", "cam2world_gl")


class EpisodeBuffer:
    def __init__(self, cameras: tuple[str, ...]):
        self.cameras = tuple(cameras)  # static cameras + hand_camera
        self.images = {c: {k: [] for k in IMAGE_KEYS} for c in self.cameras}
        self.hand_params = {k: [] for k in CAMERA_PARAM_KEYS}
        self.obs = {k: [] for k in ("qpos", "qvel", "tcp_pose")}
        self.actions, self.env_states, self.target_pose, self.object_poses = [], [], [], []
        self.info = {k: [] for k in INFO_KEYS}

    def add_obs(self, obs, u):
        for c in self.cameras:
            data = obs["sensor_data"][c]
            self.images[c]["rgb"].append(to_np(data["rgb"][0]))
            self.images[c]["depth"].append(to_np(data["depth"][0, ..., 0]))
            self.images[c]["segmentation"].append(to_np(data["segmentation"][0, ..., 0]))
        for k in CAMERA_PARAM_KEYS:
            self.hand_params[k].append(to_np(obs["sensor_param"]["hand_camera"][k][0]).astype(np.float32))
        self.obs["qpos"].append(to_np(obs["agent"]["qpos"][0]))
        self.obs["qvel"].append(to_np(obs["agent"]["qvel"][0]))
        self.obs["tcp_pose"].append(to_np(obs["extra"]["tcp_pose"][0]))
        self.env_states.append(to_np(u.get_state()[0]))
        self.target_pose.append(to_np(u.target_pose()[0]))
        self.object_poses.append(np.stack([to_np(s.pose.raw_pose[0]) for s in u.obj_slots]))

    def add_step(self, action, info):
        self.actions.append(np.asarray(action, dtype=np.float32))
        for k in INFO_KEYS:
            self.info[k].append(to_np(info[k][0]))

    def as_episode(self, static_params: dict) -> dict:
        """static_params: {camera: {intrinsic_cv, extrinsic_cv, cam2world_gl}} for each fixed camera."""
        obs = {c: {k: np.stack(v) for k, v in self.images[c].items()} for c in self.cameras}
        obs.update({k: np.stack(v) for k, v in self.obs.items()})
        return dict(
            obs=obs,
            actions=np.stack(self.actions).astype(np.float32),
            env_states=np.stack(self.env_states).astype(np.float32),
            info={k: np.stack(v) for k, v in self.info.items()},
            privileged=dict(
                target_pose=np.stack(self.target_pose).astype(np.float32),
                object_poses=np.stack(self.object_poses).astype(np.float32),
            ),
            camera=dict(
                **static_params,
                hand_camera={k: np.stack(v) for k, v in self.hand_params.items()},
            ),
        )


def file_attrs(args, u, env_kwargs, cameras, cells, n_targets, version) -> dict:
    return dict(
        layout_version=LAYOUT_VERSION,
        env_id=args.env_id,
        env_kwargs=json.dumps(env_kwargs),  # shared kwargs; mixed files add each cell's kwargs per episode
        cells=json.dumps({name: kw for name, kw in cells}),
        targets_per_layout=n_targets,
        config=json.dumps(args.cfg) if args.cfg is not None else "",
        robot_uid=u.robot_uids,
        base_camera=json.dumps(dict(eye=u.base_camera_eye, target=u.base_camera_target, fov=float(u.base_camera_fov))),
        extra_cameras=json.dumps({k: dict(eye=list(v["eye"]), target=list(v["target"]), fov=float(v["fov"]))
                                  for k, v in u.extra_cameras.items()}),
        cameras=json.dumps(list(cameras)),
        keep=args.keep,
        seed_start=args.seed_start,
        num_attempts=args.num_attempts,
        control_freq=u.control_freq,
        code_version=version,
        smolvla3d_version=smolvla3d.__version__,
        created=time.strftime("%Y-%m-%dT%H:%M:%S"),
        smoke=bool(args.smoke),
    )


def main():
    args = parse_args()
    if os.path.exists(args.out):
        raise FileExistsError(f"{args.out} exists; refusing to overwrite")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    base_kwargs = dict(obs_mode="rgb+depth+segmentation", control_mode="pd_ee_delta_pose", camera_res=args.camera_res)
    cells, n_targets = layout_plan(args.cfg)
    multi = n_targets > 1
    version = code_version()
    stem = args.out[:-3] if args.out.endswith(".h5") else args.out
    partial, attempts_path = args.out + ".partial", stem + ".attempts.jsonl"
    for path in (partial, attempts_path + ".partial"):
        if os.path.exists(path):
            print(f"removing unfinished {path} from an interrupted run", flush=True)
            os.remove(path)
    seeds = list(range(args.seed_start, args.seed_start + args.num_attempts))
    kept, attempts, t0 = 0, 0, time.time()
    counts = {name: dict(layouts=0, layout_failed=0, attempts=0, kept=0) for name, _ in cells}

    with h5py.File(partial, "w") as h5, open(attempts_path + ".partial", "w") as log:
        # one env per cell, built only while its seeds are recorded (episodes are keyed by seed, order is irrelevant)
        for c, (cell, cell_kwargs) in enumerate(cells):
            cell_seeds = [s for s in seeds if s % len(cells) == c]
            if not cell_seeds:
                continue
            env_kwargs = dict(base_kwargs, **cell_kwargs)
            env = gym.make(args.env_id, **env_kwargs)
            u = env.unwrapped
            static_cams = tuple(u.static_cameras)
            cameras = static_cams + ("hand_camera",)
            if not h5.attrs:
                h5.attrs.update(file_attrs(args, u, base_kwargs, cameras, cells, n_targets, version))
            for seed in cell_seeds:
                counts[cell]["layouts"] += 1
                try:
                    env.reset(seed=seed)
                except RuntimeError as e:  # K = 12 does not always fit the region: counted, not hidden
                    counts[cell]["layout_failed"] += 1
                    log.write(json.dumps(dict(seed=seed, cell=cell, kept=False, outcome="layout_failed",
                                              error=str(e)[:200])) + "\n")
                    continue
                default = int(u.default_target_idx[0])
                slots = target_slots(seed, u.eligible_target_slots(), default, n_targets)
                for slot in slots:
                    attempts += 1
                    counts[cell]["attempts"] += 1
                    obs, _ = env.reset(seed=seed, options={"target_slot": slot})
                    assert int(u.target_idx[0]) == slot and int(u.default_target_idx[0]) == default
                    ok = record_attempt(args, env, u, obs, seed, slot, default, cell, env_kwargs, static_cams, cameras,
                                        h5, log, version, multi)
                    kept += ok
                    counts[cell]["kept"] += ok
                    log.flush()
            env.close()
    os.replace(partial, args.out)
    os.replace(attempts_path + ".partial", attempts_path)
    size_mb = os.path.getsize(args.out) / 1e6
    summary = dict(
        out=args.out, layouts=len(seeds), attempts=attempts, kept=kept, keep_rule=args.keep,
        targets_per_layout=n_targets, yield_rate=kept / max(attempts, 1), per_cell=counts, file_mb=round(size_mb, 1),
        mb_per_episode=round(size_mb / max(kept, 1), 2), seconds=round(time.time() - t0, 1), code_version=version,
    )
    with open(stem + ".summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def record_attempt(args, env, u, obs, seed, slot, default, cell, env_kwargs, static_cams, cameras, h5, log, version,
                   multi) -> bool:
    static = {c: {k: to_np(obs["sensor_param"][c][k][0]).astype(np.float32) for k in CAMERA_PARAM_KEYS}
              for c in static_cams}
    expert_options = (args.cfg or {}).get("expert") or {}  # ScriptedPicker clip / yaw_margin (configs/demos/*.yaml)
    picker = ScriptedPicker(env, seed=seed, **expert_options)
    grasp = picker.plan()
    record = dict(seed=seed, cell=cell, target_slot=slot, default_target=slot == default,
                  target=u.target_model_ids()[0], instruction=u.instructions[0])
    if grasp is None:
        record.update(kept=False, outcome="no_feasible_grasp")
        log.write(json.dumps(record) + "\n")
        return False
    recovery = {}
    if args.recovery_start:
        rng = np.random.default_rng([seed, slot, 918])
        angle = rng.uniform(-np.pi, np.pi)
        radius = rng.uniform(0.02, 0.06)
        offset = radius * np.array([np.cos(angle), np.sin(angle), 0.0])
        height = rng.uniform(0.06, 0.12)
        destination = grasp.tcp_position + offset + np.array([0.0, 0.0, height])
        picker.phases = [Phase("offset_start", destination, GRIPPER_OPEN, 0.005, 60)]
        while picker.phase != "done":
            obs, _, term, trunc, info = env.step(picker.act())
            if bool(term[0] or trunc[0]):
                break
        if bool(term[0] or trunc[0]) or picker.log.phase_timeouts or bool(info["collided"][0]):
            record.update(kept=False, outcome="offset_setup_failed", offset_m=offset.tolist())
            log.write(json.dumps(record) + "\n")
            return False
        actual = picker._tcp_position().copy()
        picker.set_grasp(grasp)
        picker.phases[0].position = grasp.tcp_position + np.array([0.0, 0.0, height])
        recovery = dict(recovery_offset_m=offset.tolist(), recovery_height_m=float(height),
                        recovery_start_tcp=actual.tolist())
        record.update(recovery)
    buf = EpisodeBuffer(cameras)
    buf.add_obs(obs, u)
    done = False
    noise_cfg = (args.cfg or {}).get("action_noise")  # DART-style demos (src/smolvla3d/experts/action_noise.py)
    nrng = noise_rng(noise_cfg, seed, slot) if noise_cfg else None
    executed, perturbed = [], []
    while not done:
        phase = picker.phase  # the phase this action belongs to (act() may advance it)
        action = picker.act()  # the clean expert action is always the recorded label
        run = action
        if noise_cfg:
            height = float(picker._tcp_position()[2] - grasp.tcp_position[2])
            run, hit = perturb(action, phase, height, noise_cfg, nrng)
            executed.append(run)
            perturbed.append(hit)
        obs, _, term, trunc, info = env.step(run)
        buf.add_step(action, info)
        buf.add_obs(obs, u)
        done = bool(term[0] or trunc[0])
    # the fixed cameras are static: parameters must not change during the episode
    for c in static_cams:
        for k, v in static[c].items():
            assert np.allclose(to_np(obs["sensor_param"][c][k][0]), v, atol=1e-6), f"{c} {k} changed"
    success, collided = bool(info["success"][0]), bool(info["collided"][0])
    keep = {"clean": success and not collided, "success": success, "all": True}[args.keep]
    record.update(
        kept=keep,
        outcome="success" if success else "failure",
        collided=collided,
        disturbed=bool(info["disturbed"][0]),
        steps=len(buf.actions),
    )
    if keep:
        attrs = dict(
            seed=seed,
            env_id=args.env_id,
            env_kwargs={k: v for k, v in env_kwargs.items()},
            cell=cell,
            instruction=u.instructions[0],
            target_model_id=u.target_model_ids()[0],
            target_idx=slot,
            default_target_idx=default,
            target_seg_id=int(u.target_segmentation_ids()[0]),
            scene_model_ids=list(u.scene_model_ids[0]),
            scene_seg_ids=[int(s.per_scene_id[0]) for s in u.obj_slots],
            success=success,
            collided=collided,
            disturbed=bool(info["disturbed"][0]),
            num_steps=len(buf.actions),
            grasp_tcp_position=grasp.tcp_position.tolist(),
            grasp_closing=grasp.closing.tolist(),
            grasp_width=float(grasp.width),
            expert="ScriptedPicker/topdown",
            code_version=version,
        )
        attrs.update(recovery)
        if expert_options:
            attrs.update(expert_options=expert_options)
        episode = buf.as_episode(static)
        if noise_cfg:
            episode["executed_actions"] = np.stack(executed).astype(np.float32)  # what the simulator ran
            episode["action_perturbed"] = np.asarray(perturbed, bool)
            attrs.update(action_noise=noise_cfg, perturbed_fraction=float(np.mean(perturbed)))
        write_episode(h5, seed, episode, attrs, target_slot=slot if multi else None)
    log.write(json.dumps(record) + "\n")
    return keep


if __name__ == "__main__":
    main()
