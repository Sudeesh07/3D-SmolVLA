"""Aim check (smolvla3d.vla.aim) of saved SmolVLA E0 / oracle-waypoint checkpoints on their run's held-out layouts.

For runs trained before --aim-episodes existed, and to compare runs on the same episodes. The held-out episodes come
from the train_log.json of --train-dir (default: the directory above the first checkpoint); DAgger rollouts are
skipped. Writes one report per checkpoint to --out. `smolvla3d-vla` env, GPU (CPU works, ~45 s per frame).

    PYTHONPATH=src python scripts/probe_aim.py \
        --checkpoint <run>/policy_best <run>/policy --out <run>/aim.json
"""

import argparse
import json
import os

import h5py
import numpy as np
import torch

from smolvla3d.utils.run_info import git_info
from smolvla3d.vla.aim import HORIZON, aim_report, commanded_xy, first_frames, predict_chunks, subset
from smolvla3d.vla.smolvla_policy import STATE_KEY, OracleWaypointAgent, SmolVLAAgent, load_agent, oracle_waypoint


def demo_episodes(identifiers: list[str], limit: int) -> list[str]:
    out = []
    for ident in identifiers:
        path, name = ident.rsplit(":", 1)
        with h5py.File(path, "r") as f:
            g = f[name]
            if "labels" not in g and "grasp_tcp_position" in g.attrs and g["actions"].shape[0] >= HORIZON:
                out.append(ident)
        if len(out) == limit:
            break
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", nargs="+", required=True)
    p.add_argument("--train-dir", default=None)
    p.add_argument("--max-episodes", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    train_dir = a.train_dir or os.path.dirname(os.path.abspath(a.checkpoint[0]))
    with open(os.path.join(train_dir, "train_log.json")) as f:
        episodes = demo_episodes(json.load(f)["val_episodes"], a.max_episodes)
    results = {}
    for ckpt in a.checkpoint:
        agent = load_agent(ckpt, device=a.device)
        if type(agent) not in (SmolVLAAgent, OracleWaypointAgent):
            raise ValueError(f"{ckpt}: the aim check is for E0 / oracle-waypoint checkpoints, not {type(agent).__name__}")
        ff = first_frames(episodes, agent.cameras)
        preds = []
        for k in range(0, len(episodes), a.batch_size):
            sl = slice(k, k + a.batch_size)
            extra = None
            if isinstance(agent, OracleWaypointAgent):
                tcp = ff["raw"][STATE_KEY][sl, 9:12].numpy()
                extra = torch.from_numpy(oracle_waypoint(ff["grasp"][sl], ff["closing"][sl], tcp))
            agent.policy.reset()
            preds.append(predict_chunks(agent.policy, agent.pre, agent.post, subset(ff["raw"], sl), extra))
        goal = ff["grasp"][:, :2] - ff["raw"][STATE_KEY][:, 9:11].numpy()
        results[ckpt] = aim_report(commanded_xy(np.concatenate(preds)), commanded_xy(ff["expert"]), goal, ff["groups"])
        print(ckpt, json.dumps(results[ckpt]), flush=True)
        del agent
        torch.cuda.empty_cache()
    with open(a.out, "w") as f:
        json.dump(dict(meta=dict(script="probe_aim", args=vars(a), **git_info()), episodes=episodes, results=results),
                  f, indent=1)


if __name__ == "__main__":
    main()
