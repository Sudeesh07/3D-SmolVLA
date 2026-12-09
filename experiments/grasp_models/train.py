"""Fit an instruction-indexed multiview heatmap and parallel-jaw yaw head."""
import collections
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare import OUT, SEED


class Waypoints(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.view = nn.Parameter(torch.zeros(3, 96, 1, 1))
        self.net = nn.Sequential(nn.Conv2d(96, 96, 1), nn.GroupNorm(8, 96), nn.GELU(),
                                 nn.Conv2d(96, 64, 3, padding=1), nn.GroupNorm(8,64), nn.GELU(),
                                 nn.Conv2d(64, n * 3, 1))
        self.n = n

    def forward(self, feature, task):
        x = (feature.float() + self.view).flatten(0,1)
        out = self.net(x).reshape(len(task),3,self.n,3,32,32)
        return out[torch.arange(len(task),device=x.device), :, task]


def project(xyz, camera):
    q = torch.einsum("vdc,...c->...vd",camera, F.pad(xyz,(0,1),value=1.))
    return q[...,:2] / q[...,2:]


def grid_coords(pixel):
    return 2 * (pixel + 0.5) / 256 - 1


def decode(output, grid, projections):
    # Triangulate on a calibrated world grid by adding each view's spatial logit.
    B,V = output.shape[:2]
    coords = projections[None].expand(B,-1,-1,-1).reshape(B*V,1,-1,2)
    sampled = F.grid_sample(output.reshape(B*V,3,32,32),coords,align_corners=False)
    sampled = sampled.reshape(B,V,3,-1)
    scores = sampled[:,:,0].sum(1)
    scores = scores.masked_fill(~(projections.abs() < 1).all(-1).all(0), -float("inf"))
    best = scores.argmax(-1)
    yaw_vec = sampled.mean(1)[torch.arange(B,device=grid.device),1:,best]
    return grid[best], 0.5 * torch.atan2(yaw_vec[:,1],yaw_vec[:,0])


def split(rows):
    rng = np.random.default_rng(SEED)
    by_cell = collections.defaultdict(lambda: collections.defaultdict(list))
    for i,r in enumerate(rows):
        by_cell[r["cell"]][r["seed"]].append(i)
    parts = {"train":[], "val":[], "test":[], "panel":[]}
    for cell, groups in sorted(by_cell.items()):
        seeds = rng.permutation(sorted(groups)).tolist()
        n = max(1,round(.1*len(seeds)))
        for key, block in (("test",seeds[:n]),("val",seeds[n:2*n]),("train",seeds[2*n:])):
            parts[key].extend(i for s in block for i in groups[s])
        eligible = [s for s in seeds[:n] if len(groups[s]) >= 2]
        assert len(eligible) >= 2, cell
        for s in eligible[:2]:
            parts["panel"].extend(sorted(rng.choice(groups[s],2,replace=False).tolist()))
    return parts


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    rows = json.loads((OUT/"episodes.json").read_text())
    parts = split(rows)
    (OUT/"split.json").write_text(json.dumps(parts))
    seeds = sorted({r["image"]:r["seed"] for r in rows}.items())
    features = torch.from_numpy(np.stack([np.load(OUT/f"features_{s}.npy") for _,s in seeds])).cuda()
    vocab = sorted({rows[i]["task"] for i in parts["train"]})
    ids = torch.tensor([r["image"] for r in rows], device="cuda")
    tasks = torch.tensor([vocab.index(r["task"]) for r in rows],device="cuda")
    xyz = torch.tensor([r["xyz"] for r in rows],device="cuda",dtype=torch.float32)
    directions = np.array([r["closing"] for r in rows])
    angle = torch.tensor(np.arctan2(directions[:,1],directions[:,0]), dtype=torch.float32, device="cuda")
    yaw_label = torch.stack((torch.cos(2*angle),torch.sin(2*angle)),1)
    cam = torch.from_numpy(np.load(OUT/"cameras.npy")).float().cuda()
    uv = (project(xyz,cam)+0.5)/8 - .5
    axis = torch.arange(32,device="cuda")
    yy,xx = torch.meshgrid(axis,axis,indexing="ij")
    squared = (xx-uv[...,0,None,None]).square() + (yy-uv[...,1,None,None]).square()
    target = (-squared.flatten(2)/(2*.85**2)).softmax(-1)
    grid = torch.cartesian_prod(*(torch.arange(lo,hi+.001,.005,device="cuda") for lo,hi in
                                  [(-.20,.20),(-.27,.27),(.005,.18)]))
    proj = grid_coords(project(grid,cam)).transpose(0,1).contiguous()
    model = Waypoints(len(vocab)).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    best = float("inf")
    history = []
    def predictions(indices):
        records = []
        model.eval()
        with torch.no_grad():
            for subset in np.array_split(indices,math.ceil(len(indices)/8)):
                pred, yaw = decode(model(features[ids[subset]],tasks[subset]), grid, proj)
                for i,pos,rot in zip(subset,pred.tolist(),yaw.tolist()):
                    records.append(dict(index=int(i),xyz=pos,yaw=rot))
        return records
    for epoch in range(1,41):
        model.train()
        for sub in np.array_split(rng.permutation(parts["train"]),math.ceil(len(parts["train"])/24)):
            out = model(features[ids[sub]],tasks[sub]).flatten(-2)
            weights = target[sub]
            heat = -(weights * out[:,:,0].log_softmax(-1)).sum(-1).mean()
            orient = (out[:,:,1:] - yaw_label[sub,None,:,None]).square().sum(2)
            loss = heat + .35 * (weights*orient).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 4 == 0:
            val = predictions(parts["val"])
            error = np.mean([np.linalg.norm(np.array(r["xyz"])-rows[r["index"]]["xyz"]) for r in val])
            history.append([epoch,float(error)])
            print("epoch",epoch,"validation mean xyz mm",round(error*1000,1),flush=True)
            if error < best:
                best = error
                torch.save(dict(model=model.state_dict(),vocab=vocab,epoch=epoch),OUT/"head.pt")
    checkpoint = torch.load(OUT/"head.pt",weights_only=True)
    model.load_state_dict(checkpoint["model"])
    (OUT/"predictions.json").write_text(json.dumps(predictions(parts["test"])))
    (OUT/"history.json").write_text(json.dumps(history))
    print("selected epoch",checkpoint["epoch"],"split sizes",{k:len(v) for k,v in parts.items()})

if __name__ == "__main__":
    main()
