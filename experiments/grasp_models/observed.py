"""Train and run a measured-depth XYZ correction around the frozen RGB waypoint."""
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from smolvla3d.perception.geometry import backproject
from prepare import CAMS, OUT, SEED
from train import Waypoints, decode, grid_coords, project

ORIGIN = np.array([-.24, -.32])
SPACING = .003


def measured_surface(views):
    height = np.zeros((216,164), np.float32)
    for depth, K, E in views:
        p, _ = backproject(depth, K, E)
        x,y = np.floor((p[:,:2]-ORIGIN)/SPACING).astype(int).T
        z = p[:,2]
        inside = (x>=0)&(y>=0)&(x<height.shape[1])&(y<height.shape[0])&(z>.004)&(z<.26)
        np.maximum.at(height,(y[inside],x[inside]),z[inside])
    occupied = (height>0).astype(np.uint8)
    # Morphology only groups neighboring measurements. Empty cells never supply coordinates.
    grouped = cv2.morphologyEx(occupied,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _, labels = cv2.connectedComponents(grouped)
    y,x = np.nonzero(occupied)
    return np.column_stack([ORIGIN+(np.column_stack([x,y])+.5)*SPACING,height[y,x]]),labels[y,x]


def descriptor(surface, xyz):
    points, labels = surface
    keep = np.sum((points[:,:2]-xyz[:2])**2,axis=1)<.085**2
    points,labels=points[keep],labels[keep]
    if len(points):
        large=np.flatnonzero(np.bincount(labels)>=12)
        keep=np.isin(labels,large[large>0])
        points,labels=points[keep],labels[keep]
    if not len(points):
        return xyz.copy(), np.zeros(52)
    distance=np.linalg.norm(points[:,:2]-xyz[:2],axis=1)
    if distance.min()>.035:
        return xyz.copy(), np.zeros(52)
    p=points[labels==labels[distance.argmin()]]
    top=np.quantile(p[:,2],.95)
    anchor=np.r_[np.median(p[:,:2],axis=0),top]
    rel=100*(p-anchor)
    features=[1.,np.log1p(len(p)),*(100*(xyz-anchor)),top*100]
    for fraction in (0.,.5,.8):
        features.extend(np.quantile(rel[p[:,2]>=fraction*top],[.05,.25,.5,.75,.95],axis=0).ravel())
    features.append(np.mean(rel[:,0]*rel[:,1]))
    return anchor,np.array(features)


def frozen_predictions(rows, parts, ck):
    result={r["index"]:r for r in json.loads((OUT/"predictions.json").read_text())}
    model=Waypoints(len(ck["vocab"])).cuda().eval()
    model.load_state_dict(ck["model"])
    cam=torch.from_numpy(np.load(OUT/"cameras.npy")).float().cuda()
    grid=torch.cartesian_prod(*(torch.arange(lo,hi+.001,.005,device="cuda") for lo,hi in
                                [(-.20,.20),(-.27,.27),(.005,.18)]))
    proj=grid_coords(project(grid,cam)).transpose(0,1).contiguous()
    ids=sorted(parts["train"]+parts["val"])
    with torch.no_grad():
        for start in range(0,len(ids),8):
            batch=ids[start:start+8]
            img=np.stack([np.load(OUT/f"features_{rows[i]['seed']}.npy") for i in batch])
            tasks=torch.tensor([ck["vocab"].index(rows[i]["task"]) for i in batch],device="cuda")
            xyz,yaw=decode(model(torch.from_numpy(img).cuda(),tasks),grid,proj)
            for i,pos,angle in zip(batch,xyz.tolist(),yaw.tolist()):
                result[i]=dict(index=i,xyz=pos,yaw=angle)
    return result


def network(width):
    return nn.Sequential(nn.Linear(width,96),nn.LayerNorm(96),nn.SiLU(),
                         nn.Linear(96,64),nn.SiLU(),nn.Linear(64,3))


def rgb_features(xyz,yaw,task,vocab):
    return np.r_[100*xyz,np.cos(2*yaw),np.sin(2*yaw),np.eye(len(vocab))[vocab.index(task)]]


def refine(model,x,anchor,rgb,avg,sd):
    raw=anchor+model(((x-avg)/sd).clamp(-6,6))/100
    d=raw-rgb
    horizontal=d[:,:2]*(.04/d[:,:2].norm(dim=1,keepdim=True).clamp_min(1e-8)).clamp(max=1)
    return rgb+torch.cat([horizontal,d[:,2:].clamp(-.06,.06)],1)


class DepthRefiner:
    def __init__(self):
        ck=torch.load(OUT/"observed_head.pt",weights_only=True,map_location="cpu")
        self.vocab,self.avg,self.sd=ck["vocab"],ck["avg"],ck["sd"]
        self.model=network(len(self.avg)).eval()
        self.model.load_state_dict(ck["weights"])

    @torch.no_grad()
    def __call__(self,views,xyz,yaw,task):
        xyz=np.asarray(xyz)
        anchor,desc=descriptor(measured_surface(views),xyz)
        if not desc[0]:
            return xyz
        x=np.r_[rgb_features(xyz,yaw,task,self.vocab),desc]
        batch=[torch.tensor(a[None],dtype=torch.float32) for a in (x,anchor,xyz)]
        return refine(self.model,*batch,self.avg,self.sd)[0].numpy()


def training_data(rows,preds,train,vocab):
    rng=np.random.default_rng(SEED+2)
    result=[]
    path,scene,handle=None,None,None
    try:
        for i,r in enumerate(rows):
            if path!=r["file"]:
                if handle is not None:
                    handle.close()
                path=r["file"]
                handle=h5py.File(path,"r")
            if scene!=(path,r["seed"]):
                scene=(path,r["seed"])
                g=handle[r["episode"]]
                surface=measured_surface([(g[f"obs/{c}/depth"][0],g[f"camera/{c}/intrinsic_cv"][()],
                                           g[f"camera/{c}/extrinsic_cv"][()]) for c in CAMS])
            rgb=np.array(preds[i]["xyz"])
            yaw=preds[i]["yaw"]
            for n in range(6 if i in train else 1):
                xyz=rgb if n==0 else rgb+rng.normal(0,.012,3)
                anchor,desc=descriptor(surface,xyz)
                result.append((i,xyz,rgb_features(xyz,yaw,r["task"],vocab),anchor,desc,r["xyz"]))
    finally:
        if handle is not None:
            handle.close()
    return [torch.as_tensor(np.asarray(x),dtype=torch.float32) for x in zip(*result)]


def main():
    rows=json.loads((OUT/"episodes.json").read_text())
    parts=json.loads((OUT/"split.json").read_text())
    ck=torch.load(OUT/"head.pt",weights_only=True,map_location="cpu")
    vocab=ck["vocab"]
    preds=frozen_predictions(rows,parts,ck)
    ids,rgb,base,anchor,desc,target=training_data(rows,preds,set(parts["train"]),vocab)
    ids=ids.long()
    tr,val,test=[torch.where(torch.isin(ids,torch.tensor(parts[k])))[0] for k in ("train","val","test")]
    def scores(output,index):
        d=output-target[index]
        return dict(mean_xyz_mm=float(d.norm(dim=1).mean()*1000),
                    median_xy_mm=float(np.median(d[:,:2].norm(dim=1).numpy())*1000),
                    median_z_mm=float(np.median(d[:,2].abs().numpy())*1000))
    report={"rgb":scores(rgb[test],test)}
    for name,x,origin in (("rgb_postfit",base,rgb),("observed",torch.cat([base,desc],1),anchor)):
        torch.manual_seed(SEED+3)
        model=network(x.shape[1])
        avg=x[tr].mean(0)
        sd=x[tr].std(0).clamp_min(.05)
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        best=float("inf")
        def predict(index):
            out=refine(model,x[index],origin[index],rgb[index],avg,sd)
            return torch.where(desc[index,:1]>0,out,rgb[index]) if name=="observed" else out
        for epoch in range(1,101):
            for batch in tr[torch.randperm(len(tr))].split(128):
                loss=F.smooth_l1_loss(100*predict(batch),100*target[batch],beta=.5)
                opt.zero_grad()
                loss.backward()
                opt.step()
            if epoch%5==0:
                with torch.no_grad():
                    score=scores(predict(val),val)["mean_xyz_mm"]
                if score<best:
                    best=score
                    weights={k:v.detach().clone() for k,v in model.state_dict().items()}
                    selected=epoch
        model.load_state_dict(weights)
        with torch.no_grad():
            out=predict(test)
        report[name]=dict(**scores(out,test),epoch=selected,val_mean_xyz_mm=best)
        if name=="observed":
            torch.save(dict(weights=weights,vocab=vocab,avg=avg,sd=sd),OUT/"observed_head.pt")
            records=[dict(index=int(i),xyz=x.tolist(),yaw=preds[int(i)]["yaw"]) for i,x in zip(ids[test],out)]
            (OUT/"observed_predictions.json").write_text(json.dumps(records))
    (OUT/"depth_offline.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
