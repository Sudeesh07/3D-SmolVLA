"""Test the final direct-action policy on both instructions for each pilot layout."""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"grasp_models"))
from evaluate import MeasuredAgent
from smolvla3d.eval.layouts import EnvPool, cell_for_seed, load_cells
from smolvla3d.eval.rollout import run_episode
from smolvla3d.vla.smolvla_policy import load_agent


class InitialReach(MeasuredAgent):
    def reset(self, env, seed):
        super().reset(env, seed)
        self.initial_xy = []

    def act(self, obs):
        action = super().act(obs)
        if len(self.initial_xy) < 10:
            self.initial_xy.append(action[:2].copy())
        return action


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    args = parser.parse_args()
    log = json.loads((args.run/"train_log.json").read_text())
    val = {s.rsplit(":",1)[1] for s in log["val_episodes"]}
    rows = json.loads((Path(__file__).parent/"inputs/pilot.json").read_text())
    agent = load_agent(str(args.run/"policy"),n_action_steps=10)
    cells = load_cells("configs/demos/mixed_v1.yaml")
    results = []
    for a,b in zip(rows[::2],rows[1::2]):
        assert a["seed"] == b["seed"] and (a["episode"] in val)==(b["episode"] in val)
        pool = EnvPool("OUAPickClutter-v0",obs_mode="rgb+depth+segmentation",control_mode="pd_ee_delta_pose")
        try:
            reaches, labels = [], []
            for row,other in ((a,b),(b,a)):
                policy = InitialReach(args.run.name,row,None,agent,other["xyz"])
                _,kwargs = cell_for_seed(row["seed"],cells)
                record = run_episode(pool.get(kwargs),policy,row["seed"],target_slot=row["slot"])
                record.update(policy.measured,split="val" if row["episode"] in val else "train")
                reaches.append(np.sum(policy.initial_xy,axis=0))
                with h5py.File(row["file"],"r") as f:
                    labels.append(f[row["episode"]]["actions"][:10,:2].sum(0))
                results.append(record)
            matches = bool((reaches[0]-reaches[1]) @ (labels[0]-labels[1]) > 0)
            for r in results[-2:]:
                r["instruction_switch_correct"] = matches
        finally:
            pool.close()
    (args.run/"paired_rollouts.json").write_text(json.dumps(results,indent=2))
    for split in ("train","val"):
        rs=[r for r in results if r["split"]==split]
        print(split,len(rs),"episodes",{k:sum(r[k] for r in rs) for k in
              ("selected","grasp_success","clean_success","collided")},
              "switch-correct layouts",sum(r["instruction_switch_correct"] for r in rs[::2]),
              "of",len(rs)//2,flush=True)


if __name__=="__main__":
    main()
