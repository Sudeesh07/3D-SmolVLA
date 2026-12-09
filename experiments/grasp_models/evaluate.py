"""Evaluate one arm on the frozen two-instruction-per-layout panel."""
import argparse
import json
import math

import cv2
import h5py
import numpy as np
import torch

import smolvla3d.envs.ouapick
from smolvla3d.eval.layouts import EnvPool, cell_for_seed, load_cells
from smolvla3d.eval.rollout import run_episode
from smolvla3d.experts.scripted_picker import ScriptedPicker
from smolvla3d.experts.topdown_grasp import GraspCandidate
from smolvla3d.vla.smolvla_policy import load_agent
from prepare import CAMS, E0, OUT, SEED


class MeasuredAgent:
    def __init__(self, name, row, waypoint, agent, other, refiner=None):
        self.name, self.row, self.waypoint = name, row, waypoint
        self.agent, self.other = agent, np.array(other)
        self.refiner = refiner
        self.step = 0
        self.measured = dict(selected=False, pair_choice=False, selected_slot=None,
                             close_step=None, xy_mm=None, yaw_deg=None)

    def reset(self, env, seed):
        self.picker = ScriptedPicker(env)
        u = env.unwrapped
        assert u.instructions[0] == self.row["task"]
        self.hulls = [cv2.convexHull(np.ascontiguousarray(
            obj.get_first_collision_mesh(to_world_frame=True).vertices[:,:2],dtype=np.float32))
            for obj in u._scene_objs[0]]
        if self.agent is not None:
            torch.manual_seed(SEED + seed)
            self.agent.reset(env,seed)
        elif self.refiner is None:
            self.set_waypoint(*self.waypoint)

    def set_waypoint(self, xyz, yaw):
        self.picker.set_grasp(GraspCandidate(np.asarray(xyz), np.array([np.cos(yaw), np.sin(yaw), 0.]),
                                             np.array([0.,0.,-1.]), 0., 0.))

    def act(self, obs):
        if self.step == 0:
            with h5py.File(self.row["file"],"r") as f:
                g = f[self.row["episode"]]
                differences = [np.abs(obs["sensor_data"][c]["rgb"].astype(float) -
                                      g[f"obs/{c}/rgb"][0]).mean() for c in (*CAMS,"hand_camera")]
            self.measured["max_camera_mae"] = max(differences)
            assert max(differences) < .1, (self.row["seed"],differences)
            if self.refiner is not None:
                xyz, yaw = self.waypoint
                views = [(obs["sensor_data"][c]["depth"][..., 0],
                          obs["sensor_param"][c]["intrinsic_cv"], obs["sensor_param"][c]["extrinsic_cv"])
                         for c in CAMS]
                refined = self.refiner(views, xyz, yaw, self.picker.u.instructions[0])
                self.measured.update(rgb_xyz=xyz, refined_xyz=refined.tolist(), commanded_yaw=yaw)
                self.set_waypoint(refined, yaw)
        a = self.agent.act(obs) if self.agent else self.picker.act()
        if a[-1] < 0 and self.measured["close_step"] is None:
            xy = self.picker._tcp_position()[:2]
            closing = self.picker._tcp_rotation()[:,1]
            dist = [cv2.pointPolygonTest(h,tuple(xy),True) for h in self.hulls]
            slot = int(np.argmax(dist)) if max(dist) >= -.02 else None
            error = np.linalg.norm(xy-np.array(self.row["xyz"][:2]))
            yaw = math.atan2(closing[1],closing[0])
            target_yaw = math.atan2(*self.row["closing"][1::-1])
            self.measured.update(selected=slot==self.row["slot"],selected_slot=slot,
                                 pair_choice=bool(error<np.linalg.norm(xy-self.other[:2])),
                                 close_step=self.step,xy_mm=1000*error,
                                 yaw_deg=math.degrees(abs((yaw-target_yaw+math.pi/2)%math.pi-math.pi/2)))
        self.step += 1
        return a


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm",choices=["recorded", "learned", "E0",
                                      "recorded_xyz", "recorded_yaw", "observed"])
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    arm = args.arm
    rows = json.loads((OUT/"episodes.json").read_text())
    panel = json.loads((OUT/"split.json").read_text())["panel"]
    if args.fresh:
        panel = json.loads((OUT/"fresh_panel.json").read_text())
    learned_xyz = arm in ("learned", "recorded_yaw", "observed")
    learned_yaw = arm in ("learned", "recorded_xyz", "observed")
    predicted = ({r["index"]:r for r in json.loads((OUT/"predictions.json").read_text())}
                 if learned_xyz or learned_yaw else {})
    refiner = None
    if arm == "observed":
        from observed import DepthRefiner
        refiner = DepthRefiner()
    agent = load_agent(str(E0),n_action_steps=10) if arm=="E0" else None
    cells = load_cells("configs/demos/mixed_v1.yaml")
    suffix = "_fresh" if args.fresh else ""
    path = OUT/f"rollouts_{arm}{suffix}.jsonl"
    done = {r["index"] for r in map(json.loads,path.read_text().splitlines())} if path.exists() else set()
    pool,previous = None,None
    try:
        for j,i in enumerate(panel):
            if i in done:
                continue
            r = rows[i]
            cell,kw = cell_for_seed(r["seed"],cells)
            assert cell==r["cell"] and r["seed"]==rows[panel[j^1]]["seed"]
            if cell!=previous:
                if pool:
                    pool.close()
                pool = EnvPool("OUAPickClutter-v0", obs_mode="rgb+depth" if refiner else "rgb",
                               control_mode="pd_ee_delta_pose")
                previous=cell
            xyz = predicted[i]["xyz"] if learned_xyz else r["xyz"]
            yaw = predicted[i]["yaw"] if learned_yaw else math.atan2(*r["closing"][1::-1])
            waypoint = (xyz, yaw)
            policy = MeasuredAgent(arm,r,waypoint,agent,rows[panel[j^1]]["xyz"],refiner)
            record = run_episode(pool.get(kw),policy,r["seed"],target_slot=r["slot"])
            record.update(policy.measured,index=i,cell=cell)
            with path.open("a") as f:
                f.write(json.dumps(record)+"\n")
            print(arm,j+1,r["seed"],r["task"],"clean",record["clean_success"],flush=True)
    finally:
        if pool:
            pool.close()

if __name__=="__main__":
    main()
