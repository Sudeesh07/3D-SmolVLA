"""Instruction-conditioned target mask from frozen SmolVLA (SigLIP) features: replaces the simulator's instance mask.

Same inputs as the waypoint head (prepare.py: the three static cameras, 32 x 32 patch features reduced to 96-D)
and the same layout split (train.py). Per view and instruction it predicts a 32 x 32 logit map of the target;
labels are the fraction of each 8 x 8 pixel patch covered by the target's simulator mask at t = 0 (training
labels only). At test time the logits are upsampled to 256 x 256 and thresholded; the selected depth pixels are
the target's observed points for completion. Reports, on held-out layouts: patch IoU, pixel IoU / precision /
recall, and how often the instance covering most of the predicted pixels is the instructed one.

    PYTHONPATH=src python experiments/grasp_models/target_mask.py   (CPU is fine: ~1 min per epoch)
"""
import json
import math
import time

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare import CAMS, OUT, SEED
from train import split

EPOCHS = 30


class TargetMask(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.view = nn.Parameter(torch.zeros(3, 96, 1, 1))
        self.net = nn.Sequential(nn.Conv2d(96, 96, 1), nn.GroupNorm(8, 96), nn.GELU(),
                                 nn.Conv2d(96, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
                                 nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
                                 nn.Conv2d(64, n, 1))

    def forward(self, feature, task):
        """feature (B, 3, 96, 32, 32), task (B,) -> logits (B, 3, 32, 32)."""
        B = len(task)
        x = (feature.float() + self.view).flatten(0, 1)
        out = self.net(x).reshape(B, 3, -1, 32, 32)
        return out[torch.arange(B), :, task]


def labels(rows):
    """Per episode at t = 0: (N, 3, 256, 256) bool target masks, int16 instance ids, (N, 12) object instance ids
    (-1 padded) and (N,) the target's id; cached in OUT. Evaluation uses the ids, training only the masks."""
    cache = OUT / "target_masks.npz"
    if cache.exists():
        d = np.load(cache)
        return np.unpackbits(d["mask"], axis=-1).astype(bool), d["seg"], d["objects"], d["target"]
    masks = np.zeros((len(rows), 3, 256, 256), bool)
    segs = np.zeros((len(rows), 3, 256, 256), np.int16)
    objects, target = np.full((len(rows), 12), -1, np.int16), np.zeros(len(rows), np.int16)
    handle, path = None, None
    for i, r in enumerate(rows):
        if r["file"] != path:
            if handle is not None:
                handle.close()
            handle, path = h5py.File(r["file"], "r"), r["file"]
        g = handle[r["episode"]]
        seg = np.stack([g[f"obs/{c}/segmentation"][0] for c in CAMS])
        target[i] = int(g.attrs["target_seg_id"])
        masks[i], segs[i] = seg == target[i], seg
        ids = json.loads(g.attrs["scene_seg_ids"])
        objects[i, :len(ids)] = ids
    handle.close()
    np.savez_compressed(cache, mask=np.packbits(masks, axis=-1), seg=segs, objects=objects, target=target)
    return masks, segs, objects, target


def evaluate(model, features, ids, tasks, masks, segs, objects, target, subset):
    model.eval()
    inter = union = tp = fp = fn = 0
    correct, pixel_iou = [], []
    with torch.no_grad():
        for sub in np.array_split(subset, math.ceil(len(subset) / 16)):
            logits = model(features[ids[sub]], tasks[sub])
            soft = torch.from_numpy(masks[sub].reshape(len(sub), 3, 32, 8, 32, 8).mean((3, 5))).float()
            pred_patch, true_patch = logits > 0, soft > 0.5
            inter += int((pred_patch & true_patch).sum())
            union += int((pred_patch | true_patch).sum())
            pix = F.interpolate(logits, size=(256, 256), mode="bilinear", align_corners=False).numpy() > 0
            for j, i in enumerate(sub):
                t = masks[i]
                tp_i, fp_i, fn_i = int((pix[j] & t).sum()), int((pix[j] & ~t).sum()), int((~pix[j] & t).sum())
                tp, fp, fn = tp + tp_i, fp + fp_i, fn + fn_i
                pixel_iou.append(tp_i / max(1, tp_i + fp_i + fn_i))
                under = segs[i][pix[j]]
                under = under[np.isin(under, objects[i][objects[i] >= 0])].astype(np.int64)  # object pixels only
                correct.append(bool(len(under)) and int(np.bincount(under).argmax()) == int(target[i]))
    model.train()
    return dict(patch_iou=inter / max(1, union), pixel_precision=tp / max(1, tp + fp), pixel_recall=tp / max(1, tp + fn),
                pixel_iou_median=float(np.median(pixel_iou)), majority_instance_correct=float(np.mean(correct)))


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    rows = json.loads((OUT / "episodes.json").read_text())
    parts = split(rows)
    t0 = time.time()
    masks, segs, objects, target = labels(rows)
    print(f"labels {masks.shape} in {time.time() - t0:.0f} s; mean target pixels per view "
          f"{masks.reshape(len(rows), 3, -1).sum(-1).mean():.0f}", flush=True)
    seeds = sorted({r["image"]: r["seed"] for r in rows}.items())
    features = torch.from_numpy(np.stack([np.load(OUT / f"features_{s}.npy") for _, s in seeds]))
    vocab = sorted({rows[i]["task"] for i in parts["train"]})
    ids = torch.tensor([r["image"] for r in rows])
    tasks = torch.tensor([vocab.index(r["task"]) for r in rows])
    soft = torch.from_numpy(masks.reshape(len(rows), 3, 32, 8, 32, 8).mean((3, 5))).float()
    model = TargetMask(len(vocab))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    pos_weight = torch.tensor(10.0)
    best, history = -1.0, []
    for epoch in range(1, EPOCHS + 1):
        t1 = time.time()
        for sub in np.array_split(rng.permutation(parts["train"]), math.ceil(len(parts["train"]) / 16)):
            logits = model(features[ids[sub]], tasks[sub])
            loss = F.binary_cross_entropy_with_logits(logits, soft[sub], pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 3 == 0 or epoch == EPOCHS:
            val = evaluate(model, features, ids, tasks, masks, segs, objects, target, np.array(parts["val"]))
            history.append(dict(epoch=epoch, **val))
            print(f"epoch {epoch} loss {loss.item():.4f} ({time.time() - t1:.0f} s) val "
                  + json.dumps({k: round(v, 3) for k, v in val.items()}), flush=True)
            if val["pixel_iou_median"] > best:
                best = val["pixel_iou_median"]
                torch.save(dict(model=model.state_dict(), vocab=vocab, epoch=epoch), OUT / "mask_head.pt")
    ck = torch.load(OUT / "mask_head.pt", weights_only=True)
    model.load_state_dict(ck["model"])
    test = evaluate(model, features, ids, tasks, masks, segs, objects, target, np.array(parts["test"]))
    report = dict(best_epoch=ck["epoch"], history=history, test=test)
    (OUT / "mask_head_report.json").write_text(json.dumps(report, indent=1))
    print("test (held-out layouts):", json.dumps({k: round(v, 3) for k, v in test.items()}))


if __name__ == "__main__":
    main()
