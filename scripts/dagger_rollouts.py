"""DAgger data: closed-loop rollouts of a trained SmolVLA policy, labelled by the corrective scripted expert.

At each step the executed action is the expert's with probability `beta` (DAgger mixing), else the policy's. Every
`label_every`-th frame (and every frame where the expert acts) is labelled with the action chunk the scripted expert
would execute from that exact state (src/smolvla3d/experts/corrective.py: the state is copied into a second,
non-rendering env and the expert is simulated there). Training then uses only the labelled frames, each with its own
expert chunk as the target (smolvla3d.vla.smolvla_policy.DemoFrames reads the `labels` group).

Episodes use demo layout v3 (src/smolvla3d/data/demo_io.py: all four cameras with rgb / depth / segmentation, env states,
info, privileged poses), with `actions` = the executed actions, plus
    labels/action_chunks (T, C, 7) float32  expert chunk from obs[t] (zeros where not labelled)
    labels/chunk_len     (T,)       int16
    labels/labeled       (T,)       bool
    labels/phase         (T,)       int8     inferred expert phase (corrective.PHASES index, -1 if not labelled)
    labels/replanned     (T,)       bool     the grasp was re-planned because the target had been moved
    policy_actions       (T, 7)     float32  the policy's action at every step (executed or not)
    expert_executed      (T,)       bool
Every rollout is kept, failures included (the states a failing policy reaches are what DAgger needs). Scenes whose
layout cannot be placed (K = 12) or that have no feasible grasp are counted, not hidden. Output: <out> (written as
<out>.partial, renamed when the shard finishes; rerunning restarts an unfinished shard), <stem>.attempts.jsonl and
<stem>.summary.json. `smolvla3d-vla` env, GPU node. --smoke: 2 layouts x 30 steps.

    PYTHONPATH=src python scripts/dagger_rollouts.py --config configs/dagger/dagger_v1.yaml \
        --policy $SMOLVLA3D_ROOT/outputs/smolvla/e0_c4_mixed_v1_b32_s20k/policy_best --iteration 1 \
        --seed-start 26000 --num-layouts 30 --out $SMOLVLA3D_ROOT/data/dagger/dagger_v1_it1/dagger_v1_it1_s26000-26029.h5
"""

import argparse
import json
import os
import sys
import time

import gymnasium as gym
import h5py
import numpy as np
import torch
import yaml

import smolvla3d.envs.ouapick  # noqa: F401  (registers envs)
from smolvla3d.data.demo_io import LAYOUT_VERSION, write_episode
from smolvla3d.eval.layouts import cell_for_seed, load_cells
from smolvla3d.eval.rollout import to_numpy
from smolvla3d.experts.corrective import PHASES, CorrectiveExpert, LabelerConfig
from smolvla3d.utils.run_info import add_smoke_flag, apply_smoke, git_info

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from record_demos import CAMERA_PARAM_KEYS, EpisodeBuffer, target_slots, to_np  # noqa: E402  (same storage as demos)

REQUIRED = ("env_id", "layouts", "targets_per_layout", "seeds", "beta", "beta_seed_offset", "label_every",
            "n_action_steps", "chunk", "max_steps", "camera_res", "labeler")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--policy", required=True, help="SmolVLA checkpoint dir (<train out-dir>/policy_best)")
    p.add_argument("--iteration", type=int, required=True, help="DAgger iteration (recorded; part of the RNG seed)")
    p.add_argument("--seed-start", type=int, required=True)
    p.add_argument("--num-layouts", type=int, required=True)
    p.add_argument("--max-steps", type=int, default=None, help="default: config max_steps")
    p.add_argument("--out", required=True, help="output .h5; must not exist")
    add_smoke_flag(p)
    a = p.parse_args()
    a.cfg = yaml.safe_load(open(a.config))
    missing = [k for k in REQUIRED if k not in a.cfg]
    if missing:
        p.error(f"{a.config} is missing {missing}")
    a.max_steps = a.max_steps or int(a.cfg["max_steps"])
    a.smoke_overrides = apply_smoke(a, num_layouts=2, max_steps=30)
    return a


def main():
    a = parse_args()
    cfg = a.cfg
    if os.path.exists(a.out):
        raise FileExistsError(f"{a.out} exists; refusing to overwrite")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    stem = a.out[:-3] if a.out.endswith(".h5") else a.out
    partial, log_path = a.out + ".partial", stem + ".attempts.jsonl"
    for path in (partial, log_path + ".partial"):
        if os.path.exists(path):
            print(f"removing unfinished {path} from an interrupted run", flush=True)
            os.remove(path)

    from smolvla3d.vla.smolvla_policy import load_agent

    agent = load_agent(a.policy, n_action_steps=int(cfg["n_action_steps"]))
    if int(agent.policy.config.chunk_size) != int(cfg["chunk"]):
        raise ValueError(f"config chunk {cfg['chunk']} != policy chunk_size {agent.policy.config.chunk_size}")
    lab_cfg = LabelerConfig.from_dict(cfg["labeler"])
    cells = load_cells(cfg["layouts"])
    base = dict(control_mode="pd_ee_delta_pose", camera_res=int(cfg["camera_res"]))
    envs = {}  # cell name -> (rollout env, label env)
    beta, label_every = float(cfg["beta"]), int(cfg["label_every"])
    meta = dict(script="dagger_rollouts", config=cfg, config_path=a.config, policy=a.policy, iteration=a.iteration,
                seed_start=a.seed_start, num_layouts=a.num_layouts, max_steps=a.max_steps, smoke=bool(a.smoke),
                smoke_overrides=a.smoke_overrides, **git_info())
    counts = {name: dict(layouts=0, layout_failed=0, attempts=0, no_feasible_grasp=0, kept=0, success=0,
                         grasp=0, frames=0, labelled=0) for name, _ in cells}
    t_start = time.time()

    with h5py.File(partial, "w") as h5, open(log_path + ".partial", "w") as log:
        h5.attrs.update(layout_version=LAYOUT_VERSION, kind="dagger", meta=json.dumps(meta),
                        created=time.strftime("%Y-%m-%dT%H:%M:%S"), smoke=bool(a.smoke))
        for seed in range(a.seed_start, a.seed_start + a.num_layouts):
            cell, cell_kwargs = cell_for_seed(seed, cells)
            if cell not in envs:
                envs[cell] = (gym.make(cfg["env_id"], obs_mode="rgb+depth+segmentation", **base, **cell_kwargs),
                              gym.make(cfg["env_id"], obs_mode="none", **base, **cell_kwargs))
            env, label_env = envs[cell]
            u = env.unwrapped
            counts[cell]["layouts"] += 1
            try:
                env.reset(seed=seed)
            except RuntimeError as e:  # K = 12 does not always fit the region: counted, not hidden
                if not str(e).startswith("could not place"):
                    raise
                counts[cell]["layout_failed"] += 1
                log.write(json.dumps(dict(seed=seed, cell=cell, outcome="layout_failed", error=str(e)[:200])) + "\n")
                continue
            default = int(u.default_target_idx[0])
            for slot in target_slots(seed, u.eligible_target_slots(), default, int(cfg["targets_per_layout"])):
                counts[cell]["attempts"] += 1
                rec = rollout(a, cfg, agent, env, label_env, lab_cfg, seed, slot, default, cell, cell_kwargs, base,
                              beta, label_every, h5)
                c = counts[cell]
                if rec["outcome"] == "no_feasible_grasp":
                    c["no_feasible_grasp"] += 1
                else:
                    c["kept"] += 1
                    c["success"] += int(rec["success"])
                    c["grasp"] += int(rec["grasp_success"])
                    c["frames"] += rec["steps"]
                    c["labelled"] += rec["labelled"]
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"seed {seed} slot {slot} {cell}: {rec['outcome']} steps {rec.get('steps')} "
                      f"labelled {rec.get('labelled')} ({time.time() - t_start:.0f} s)", flush=True)
        for env, label_env in envs.values():
            env.close()
            label_env.close()
    os.replace(partial, a.out)
    os.replace(log_path + ".partial", log_path)
    kept = sum(c["kept"] for c in counts.values())
    summary = dict(out=a.out, kept=kept, per_cell=counts, seconds=round(time.time() - t_start, 1),
                   seconds_per_episode=round((time.time() - t_start) / max(kept, 1), 1),
                   file_mb=round(os.path.getsize(a.out) / 1e6, 1), **meta)
    with open(stem + ".summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in ("kept", "seconds", "seconds_per_episode", "file_mb")}))


def rollout(a, cfg, agent, env, label_env, lab_cfg, seed, slot, default, cell, cell_kwargs, base, beta, label_every,
            h5) -> dict:
    u = env.unwrapped
    obs, _ = env.reset(seed=seed, options={"target_slot": slot})
    label_env.reset(seed=seed, options={"target_slot": slot})  # same objects; its state is overwritten per label
    if label_env.unwrapped.target_model_ids()[0] != u.target_model_ids()[0]:
        raise RuntimeError(f"seed {seed}: the label env built a different scene")
    rec = dict(seed=seed, cell=cell, target_slot=slot, target=u.target_model_ids()[0], instruction=u.instructions[0])
    expert = CorrectiveExpert(label_env, seed, lab_cfg, int(cfg["chunk"]))
    grasp = expert.plan(to_np(u.get_state()[0]))
    if grasp is None:
        return dict(rec, outcome="no_feasible_grasp")
    static_cams = tuple(u.static_cameras)
    cameras = static_cams + ("hand_camera",)
    static = {c: {k: to_np(obs["sensor_param"][c][k][0]).astype(np.float32) for k in CAMERA_PARAM_KEYS}
              for c in static_cams}
    agent.reset(env, seed)
    torch.manual_seed(seed * 31 + slot)  # flow-matching noise, as in evaluation
    rng = np.random.default_rng([seed, slot, int(cfg["beta_seed_offset"]), a.iteration])
    C, T_max = int(cfg["chunk"]), a.max_steps
    chunks = np.zeros((T_max, C, 7), np.float32)
    chunk_len = np.zeros(T_max, np.int16)
    labeled, replanned, expert_exec = (np.zeros(T_max, bool) for _ in range(3))
    phase = np.full(T_max, -1, np.int8)
    policy_actions = np.zeros((T_max, 7), np.float32)
    buf = EpisodeBuffer(cameras)
    buf.add_obs(obs, u)
    grasping, grasped_ever, t, info = False, False, 0, None
    while True:
        policy_actions[t] = agent.act(to_numpy(obs))  # every step, so the policy's action queue runs as in evaluation
        use_expert = bool(rng.random() < beta)
        if use_expert or t % label_every == 0:
            lab = expert.label(to_np(u.get_state()[0]), grasping)
            chunks[t], chunk_len[t], labeled[t] = lab["actions"], C, True
            phase[t], replanned[t] = lab["phase"], lab["replanned"]
        run = chunks[t, 0] if use_expert else policy_actions[t]
        expert_exec[t] = use_expert
        obs, _, term, trunc, info = env.step(run[None])
        buf.add_step(run, info)
        buf.add_obs(obs, u)
        grasping = bool(info["is_grasping_target"][0])
        grasped_ever |= grasping
        t += 1
        if bool(term[0] or trunc[0]) or t >= T_max:
            break
    episode = buf.as_episode(static)
    episode["labels"] = dict(action_chunks=chunks[:t], chunk_len=chunk_len[:t], labeled=labeled[:t],
                             phase=phase[:t], replanned=replanned[:t])
    episode["policy_actions"] = policy_actions[:t]
    episode["expert_executed"] = expert_exec[:t]
    success = bool(info["success"][0])
    attrs = dict(seed=seed, env_id=cfg["env_id"], env_kwargs=dict(base, obs_mode="rgb+depth+segmentation", **cell_kwargs),
                 cell=cell, instruction=u.instructions[0], target_model_id=u.target_model_ids()[0], target_idx=slot,
                 default_target_idx=default, target_seg_id=int(u.target_segmentation_ids()[0]),
                 scene_model_ids=list(u.scene_model_ids[0]), scene_seg_ids=[int(s.per_scene_id[0]) for s in u.obj_slots],
                 success=success, collided=bool(info["collided"][0]), disturbed=bool(info["disturbed"][0]),
                 grasp_success=grasped_ever, num_steps=t, grasp_tcp_position=grasp.tcp_position.tolist(),
                 grasp_closing=grasp.closing.tolist(), grasp_width=float(grasp.width), policy=a.policy,
                 iteration=a.iteration, beta=beta, label_every=label_every, replans=expert.replans,
                 expert="CorrectiveExpert/ScriptedPicker-topdown", smoke=bool(a.smoke))
    write_episode(h5, seed, episode, attrs, target_slot=slot)
    phases = {PHASES[k]: int((phase[:t] == k).sum()) for k in range(len(PHASES))}
    return dict(rec, outcome="kept", success=success, grasp_success=grasped_ever, collided=attrs["collided"], steps=t,
                labelled=int(labeled[:t].sum()), expert_fraction=float(expert_exec[:t].mean()), replans=expert.replans,
                label_phases=phases)


if __name__ == "__main__":
    main()
