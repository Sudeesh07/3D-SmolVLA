"""Noise injection while recording expert demonstrations (DART-style, Laskey et al. 2017).

The scripted expert's clean action is the training label; a perturbed copy is what the simulator executes. Because
the expert is a closed-loop proportional controller, every perturbation is followed by its own correction, so the
recorded demos contain off-path states together with the action that brings the gripper back. Configured by the
`action_noise` block of a demo config (e.g. configs/demos/dart_v1.yaml); without that block nothing changes.

    action_noise:
      phases: [pregrasp, descend]   # expert phases in which perturbations are allowed
      prob: 0.3                     # per-step probability of perturbing that step's executed action
      sigma: [sx, sy, sz, srx, sry, srz]   # Gaussian std per action dim, normalised action units (gripper never)
      min_height_m: 0.02            # no perturbation once the TCP is less than this above the grasp point
      seed_offset: 77               # noise RNG = default_rng([seed, target slot, seed_offset])
"""

from __future__ import annotations

import numpy as np

REQUIRED_KEYS = ("phases", "prob", "sigma", "min_height_m", "seed_offset")


def check_config(cfg: dict) -> dict:
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"action_noise config is missing {missing}")
    if len(cfg["sigma"]) != 6:
        raise ValueError("action_noise.sigma needs 6 values (x, y, z, rx, ry, rz); the gripper is never perturbed")
    if not 0.0 <= float(cfg["prob"]) <= 1.0:
        raise ValueError("action_noise.prob must be in [0, 1]")
    return cfg


def noise_rng(cfg: dict, seed: int, slot: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(slot), int(cfg["seed_offset"])])


def perturb(action: np.ndarray, phase: str, height_above_grasp: float, cfg: dict,
            rng: np.random.Generator) -> tuple[np.ndarray, bool]:
    """(executed action, perturbed?) for one step. `action` is the expert's clean normalised action (7,).

    The random stream is consumed identically on every step (one uniform + six normals), so whether one step is
    perturbed never shifts the noise drawn for later steps."""
    u = rng.random()
    eps = rng.standard_normal(6)
    if phase not in cfg["phases"] or height_above_grasp < float(cfg["min_height_m"]) or u >= float(cfg["prob"]):
        return np.asarray(action, np.float32).copy(), False
    out = np.asarray(action, np.float64).copy()
    out[:6] += np.asarray(cfg["sigma"], np.float64) * eps
    return np.clip(out, -1.0, 1.0).astype(np.float32), True
