"""Closed-loop policy evaluation on OUAPick.

A policy is any object with
    name: str
    reset(env, seed) -> None             called after env.reset(seed=...), before the first act()
    act(obs) -> np.ndarray (7,)          normalized pd_ee_delta_pose action for env 0

`run_episode` resets the env, steps the policy until the episode ends, and returns one flat record:
success (grasped, lifted >= 10 cm, held 10 steps), grasp success (target grasped at any step),
collision (robot contact with any non-target object), non-target displacement > 2 cm, steps,
and per-call policy latency.

Observations are copied to numpy before the policy sees them (ManiSkill reuses render
buffers). Only num_envs == 1. Learned policies (SmolVLA and its variants) plug in through the same
interface from the `smolvla3d-vla` env; this module needs only numpy + torch + mani_skill.
"""

from __future__ import annotations

import time
from typing import Protocol

import numpy as np

ACTION_DIM = 7


class Policy(Protocol):
    name: str

    def reset(self, env, seed: int) -> None: ...

    def act(self, obs) -> np.ndarray: ...


def to_numpy(obs):
    """Deep-copy a (nested) observation to numpy; drops the batch axis of size 1."""
    if isinstance(obs, dict):
        return {k: to_numpy(v) for k, v in obs.items()}
    if hasattr(obs, "detach"):
        a = obs.detach().cpu().numpy().copy()
    else:
        a = np.array(obs, copy=True)
    return a[0] if a.ndim > 0 and a.shape[0] == 1 else a


class RandomPolicy:
    """Uniform random actions in [-1, 1]^7, seeded per episode (lower-bound sanity check)."""

    name = "random"

    def __init__(self, seed_offset: int = 0):
        self.seed_offset = seed_offset
        self.rng = np.random.default_rng(seed_offset)

    def reset(self, env, seed: int) -> None:
        self.rng = np.random.default_rng([seed, self.seed_offset])

    def act(self, obs) -> np.ndarray:
        return self.rng.uniform(-1.0, 1.0, ACTION_DIM).astype(np.float32)


class ExpertPolicy:
    """The privileged scripted picker behind the policy interface (upper-bound check). It reads
    the simulator state, not `obs`. If planning finds no feasible grasp it holds still."""

    name = "expert"

    def __init__(self, **picker_options):
        self.picker = None
        self.no_grasp = False
        self.picker_options = picker_options  # ScriptedPicker clip / yaw_margin (a demo config's `expert` section)

    def reset(self, env, seed: int) -> None:
        from smolvla3d.experts.scripted_picker import ScriptedPicker

        self.picker = ScriptedPicker(env, seed=seed, **self.picker_options)
        self.no_grasp = self.picker.plan() is None

    def act(self, obs) -> np.ndarray:
        if self.no_grasp:
            a = np.zeros(ACTION_DIM, dtype=np.float32)
            a[6] = 1.0
            return a
        return np.asarray(self.picker.act(), dtype=np.float32).reshape(-1)[:ACTION_DIM]


def _b(info, key) -> bool:
    return bool(info[key][0])


def run_episode(env, policy: Policy, seed: int, max_steps: int | None = None,
                target_slot: int | None = None) -> dict:
    """One closed-loop episode. `target_slot`: pick that object of seed's scene instead of the seed's own target
    (OUAPick reset option)."""
    options = {}
    if target_slot is not None:
        options["target_slot"] = int(target_slot)
    options = options or None
    obs, _ = env.reset(seed=seed, options=options)
    u = env.unwrapped
    if u.num_envs != 1:
        raise NotImplementedError("run_episode supports num_envs == 1")
    record = dict(
        env_id=u.spec.id if u.spec else None,
        policy=policy.name,
        seed=int(seed),
        target=u.target_model_ids()[0],
        target_slot=int(u.target_idx[0]),
        num_objects=int(u.num_objects),
        layout_mode=getattr(u, "layout_mode", None),
        instruction=u.instructions[0],
    )
    policy.reset(env, seed)
    grasped_ever = False
    latencies = []
    info, steps, terminated, truncated = {}, 0, False, False
    while not (terminated or truncated):
        o = to_numpy(obs)
        t0 = time.perf_counter()
        action = np.asarray(policy.act(o), dtype=np.float32).reshape(ACTION_DIM)
        latencies.append(time.perf_counter() - t0)
        if not np.all(np.isfinite(action)):
            raise ValueError(f"policy {policy.name} returned a non-finite action at step {steps}: {action}")
        obs, _, term, trunc, info = env.step(action[None])
        terminated, truncated = bool(term[0]), bool(trunc[0])
        grasped_ever |= _b(info, "is_grasping_target")
        steps += 1
        if max_steps is not None and steps >= max_steps:
            break
    success = _b(info, "success")
    record.update(
        success=success,
        grasp_success=grasped_ever,
        collided=_b(info, "collided"),
        disturbed=_b(info, "disturbed"),
        clean_success=bool(success and not _b(info, "collided")),
        max_nontarget_displacement=round(float(info["max_nontarget_displacement"][0]), 4),
        final_lift=round(float(info["lift"][0]), 4),
        grasping_at_end=_b(info, "is_grasping_target"),
        steps=steps,
        terminated=terminated,
        truncated=truncated,
        policy_latency_ms_mean=round(1e3 * float(np.mean(latencies)), 3) if latencies else 0.0,
        policy_latency_ms_p95=round(1e3 * float(np.percentile(latencies, 95)), 3) if latencies else 0.0,
    )
    if not success:
        if not grasped_ever:
            record["failure"] = "never_grasped"
        elif not record["grasping_at_end"]:
            record["failure"] = "dropped"
        elif not _b(info, "is_lifted"):
            record["failure"] = "grasped_not_lifted"
        else:
            record["failure"] = "hold_incomplete"
    else:
        record["failure"] = None
    return record


METRICS = ("success", "clean_success", "grasp_success", "collided", "disturbed")


def summarize(records: list[dict]) -> dict:
    """Rates with Wilson 95 % intervals plus a failure breakdown."""
    from collections import Counter

    from smolvla3d.eval.stats import wilson_interval

    n = len(records)
    out = dict(episodes=n)
    for m in METRICS:
        k = int(sum(bool(r[m]) for r in records))
        out[m] = dict(k=k, rate=k / n if n else float("nan"), wilson95=wilson_interval(k, n) if n else None)
    out["failures"] = dict(Counter(r["failure"] for r in records if r["failure"]))
    out["mean_steps"] = float(np.mean([r["steps"] for r in records])) if n else 0.0
    out["policy_latency_ms_mean"] = float(np.mean([r["policy_latency_ms_mean"] for r in records])) if n else 0.0
    return out
