"""Learned 3D grasp head on the target's points: observed only vs + inferred vs + inferred with confidence.

Input (<out>/grasp_data.npz, from grasp_data.py; no simulator mask): the target's observed points from the learned
mask and, depending on the arm, the completion's inferred points and their calibrated confidence, plus the
instruction. A PointNet (shared MLP, max + mean pooling) with a task embedding predicts the grasp position as an
offset from the observed centroid and the yaw as (cos 2 theta, sin 2 theta). Labels: the demos' recorded grasps.
Arms, identical except for the input points / features:
  observed   observed points
  completed  observed + inferred points (provenance flag)
  confident  observed + inferred points, provenance flag and confidence as a point feature
Same layout split as the waypoint head (train.py); reports grasp xy / z / yaw error on held-out layouts and saves
<out>/grasp_head_<arm>.pt (<out> = $SMOLVLA3D_ROOT/outputs/grasp_models). CPU: a few minutes per arm.

--head vote (GraspVote) replaces the single regressed offset with a per-point prediction: every point scores how close
it lies to the grasp and predicts its own offset to the grasp and the yaw; the best-scoring point's prediction is the
output. Regression averages the grasps of objects that have several (any point of a mug's rim, anywhere along a
banana) and lands between them; scoring points picks one. Saves <out>/grasp_vote_<arm>.pt and grasp_vote_report.json.

    PYTHONPATH=src python experiments/grasp_models/grasp_head.py [--arms observed completed confident] [--head vote]
"""
import argparse
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare import OUT, SEED
from train import split

ARMS = ("observed", "completed", "confident")
SCALE = 0.05  # offsets in units of 5 cm
SIGMA = 0.01  # GraspVote: points within ~1 cm (x / y) of the labelled grasp are the score targets
TRAIN_POINTS = 512  # GraspVote: points sampled per training example (all points at test time)


class GraspHead(nn.Module):
    def __init__(self, n_tasks, arm):
        super().__init__()
        self.arm = arm
        d_in = 3 + (arm != "observed") + (arm == "confident")
        self.point = nn.Sequential(nn.Linear(d_in, 64), nn.GELU(), nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 256))
        self.task = nn.Embedding(n_tasks, 32)
        self.out = nn.Sequential(nn.Linear(512 + 32, 256), nn.GELU(), nn.Linear(256, 5))

    def inputs(self, obs, inf, conf):
        center = obs.mean(1, keepdim=True)
        o = (obs - center) / SCALE
        if self.arm == "observed":
            return o, center
        i = (inf - center) / SCALE
        feats = [torch.cat([o, i], 1), torch.cat([torch.zeros_like(o[..., :1]), torch.ones_like(i[..., :1])], 1)]
        if self.arm == "confident":
            feats.append(torch.cat([torch.ones_like(o[..., :1]), conf[..., None]], 1))
        return torch.cat(feats, -1), center

    def forward(self, obs, inf, conf, task):
        """-> grasp position (B, 3) world and yaw vector (B, 2)."""
        x, center = self.inputs(obs, inf, conf)
        h = self.point(x)
        z = torch.cat([h.max(1).values, h.mean(1), self.task(task)], -1)
        y = self.out(z)
        return center[:, 0] + SCALE * y[:, :3], y[:, 3:]


class GraspVote(GraspHead):
    def __init__(self, n_tasks, arm):
        super().__init__(n_tasks, arm)
        self.out = nn.Sequential(nn.Linear(256 + 512 + 32, 128), nn.GELU(), nn.Linear(128, 6))

    def per_point(self, obs, inf, conf, task):
        """-> input points (B, N, 3) world, score logits (B, N), grasp position predicted by each point (B, N, 3)
        world, yaw vectors (B, N, 2)."""
        x, center = self.inputs(obs, inf, conf)
        h = self.point(x)
        z = torch.cat([h.max(1).values, h.mean(1), self.task(task)], -1)
        y = self.out(torch.cat([h, z[:, None].expand(-1, h.shape[1], -1)], -1))
        points = center + SCALE * x[..., :3]
        return points, y[..., 0], points + SCALE * y[..., 1:4], y[..., 4:]

    def forward(self, obs, inf, conf, task):
        _, logit, pos, yaw = self.per_point(obs, inf, conf, task)
        b, best = torch.arange(len(logit)), logit.argmax(1)
        return pos[b, best], yaw[b, best]

    def loss(self, obs, inf, conf, task, grasp, yaw_label):
        """Score: cross-entropy to a softmax target over the points' x / y distance to the grasp; offset and yaw:
        errors weighted by that target, so only points near the grasp learn them."""
        points, logit, pos, yaw = self.per_point(obs, inf, conf, task)
        q = torch.softmax(-((points[..., :2] - grasp[:, None, :2]) ** 2).sum(-1) / (2 * SIGMA ** 2), 1)
        score = -(q * torch.log_softmax(logit, 1)).sum(1)
        offset = F.smooth_l1_loss((pos - grasp[:, None]) / 0.01, torch.zeros_like(pos), beta=1.0, reduction="none")
        yaw_err = ((yaw - yaw_label[:, None]) ** 2).sum(-1)
        return (score + (q * (offset.sum(-1) / 3 + yaw_err / 2)).sum(1)).mean()


def errors(pos, yaw_vec, grasp, closing):
    xy = torch.linalg.norm(pos[:, :2] - grasp[:, :2], dim=1)
    dz = (pos[:, 2] - grasp[:, 2]).abs()
    yaw = 0.5 * torch.atan2(yaw_vec[:, 1], yaw_vec[:, 0])
    true = torch.atan2(closing[:, 1], closing[:, 0])
    dyaw = ((yaw - true + math.pi / 2) % math.pi - math.pi / 2).abs()
    return xy, dz, dyaw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--head", choices=["regress", "vote"], default="regress")
    a = p.parse_args()
    name = "grasp_head" if a.head == "regress" else "grasp_vote"
    torch.set_num_threads(1)
    rows = json.loads((OUT / "episodes.json").read_text())
    parts = split(rows)
    d = np.load(OUT / "grasp_data.npz")
    vocab = sorted({rows[i]["task"] for i in parts["train"]})
    task = torch.tensor([vocab.index(r["task"]) for r in rows])
    T = {k: torch.from_numpy(d[k]) for k in ("obs", "inf", "conf", "grasp", "closing")}
    valid = d["valid"]
    yaw_label = torch.stack([torch.cos(2 * torch.atan2(T["closing"][:, 1], T["closing"][:, 0])),
                             torch.sin(2 * torch.atan2(T["closing"][:, 1], T["closing"][:, 0]))], 1)
    idx = {k: np.array([i for i in parts[k] if valid[i]]) for k in ("train", "val", "test")}
    report = {}
    for arm in a.arms:
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        model = (GraspHead if a.head == "regress" else GraspVote)(len(vocab), arm)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

        def run(sub, train):
            model.train(train)
            with torch.set_grad_enabled(train):
                pos, yv = model(T["obs"][sub], T["inf"][sub], T["conf"][sub], task[sub])
            return pos, yv

        best, best_state = math.inf, None
        for epoch in range(1, a.epochs + 1):
            for sub in np.array_split(rng.permutation(idx["train"]), math.ceil(len(idx["train"]) / 32)):
                if a.head == "vote":
                    k = rng.choice(1024, TRAIN_POINTS if arm == "observed" else TRAIN_POINTS // 2, replace=False)
                    model.train(True)
                    loss = model.loss(T["obs"][sub][:, k], T["inf"][sub][:, k], T["conf"][sub][:, k], task[sub],
                                      T["grasp"][sub], yaw_label[sub])
                else:
                    pos, yv = run(sub, True)
                    loss = F.smooth_l1_loss((pos - T["grasp"][sub]) / 0.01, torch.zeros_like(pos), beta=1.0) \
                        + F.mse_loss(yv, yaw_label[sub])
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            pos, yv = run(idx["val"], False)
            xy, dz, dyaw = errors(pos, yv, T["grasp"][idx["val"]], T["closing"][idx["val"]])
            score = float(xy.mean() + dz.mean())
            if score < best:
                best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        torch.save(dict(model=best_state, vocab=vocab, arm=arm), OUT / f"{name}_{arm}.pt")
        pos, yv = run(idx["test"], False)
        xy, dz, dyaw = errors(pos, yv, T["grasp"][idx["test"]], T["closing"][idx["test"]])
        report[arm] = dict(n=len(idx["test"]), xy_mm_median=float(1000 * xy.median()), xy_mm_mean=float(1000 * xy.mean()),
                           z_mm_median=float(1000 * dz.median()), yaw_deg_median=float(math.degrees(dyaw.median())),
                           xy_within_10mm=float((xy < 0.01).float().mean()))
        print(arm, json.dumps({k: round(v, 3) for k, v in report[arm].items()}), flush=True)
    (OUT / f"{name}_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
