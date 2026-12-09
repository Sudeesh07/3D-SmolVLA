"""Does SmolVLA's 8 x 8 token grid still hold which object is the target and where it is?

SmolVLA (SmolVLM2) turns each camera's 32 x 32 SigLIP patches into 8 x 8 tokens by stacking every 4 x 4 block of
patches into one vector (pixel shuffle, scale 4) before its frozen projection. This regroups the cached features of
target_mask.py (32 x 32 x 96 per view) the same way, into 8 x 8 x 1536, and trains the same instruction-conditioned
head on them: each token predicts the target's coverage of its own 4 x 4 patches, so the output is still the
32 x 32 map that target_mask.evaluate scores. Same labels, split, epochs and seed as target_mask.py, whose held-out
result (32 x 32 input) is the reference. If the 8 x 8 grid matches it, a finer grid would not help E0 find the
instructed object. Writes $SMOLVLA3D_ROOT/outputs/grasp_models/grid_probe_report[_<tag>].json only (no checkpoint; nothing the pipeline reads changes).
--width sets the token width after the first (projection) layer: 96 as in target_mask.py, 960 as SmolVLA's tokens.
The test result is also split by layout cell.

    PYTHONPATH=src python experiments/grasp_models/grid_probe.py [--epochs 120 --width 960 --tag w960]
    (CPU: 7 s per epoch at width 96)
"""
import argparse
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare import OUT, SEED
from target_mask import EPOCHS, evaluate, labels
from train import split

S = 4  # SmolVLM2 pixel-shuffle scale factor: 32 x 32 patches -> 8 x 8 tokens


def to_tokens(features):
    """(B, 3, 96, 32, 32) -> (B, 3, 96 * S * S, 8, 8): each token stacks its S x S patches."""
    B, V, C, H, W = features.shape
    x = features.reshape(B, V, C, H // S, S, W // S, S).permute(0, 1, 2, 4, 6, 3, 5)
    return x.reshape(B, V, C * S * S, H // S, W // S)


class GridMask(nn.Module):
    """target_mask.TargetMask on 8 x 8 tokens; each token outputs S * S logits per task (its own patches)."""

    def __init__(self, n, width=96):
        super().__init__()
        self.n = n
        d = 96 * S * S
        self.view = nn.Parameter(torch.zeros(3, d, 1, 1))
        self.net = nn.Sequential(nn.Conv2d(d, width, 1), nn.GroupNorm(8, width), nn.GELU(),
                                 nn.Conv2d(width, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
                                 nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
                                 nn.Conv2d(64, n * S * S, 1))

    def forward(self, tokens, task):
        """tokens (B, 3, 1536, 8, 8), task (B,) -> logits (B, 3, 32, 32)."""
        B = len(task)
        x = (tokens.float() + self.view).flatten(0, 1)
        out = F.pixel_shuffle(self.net(x), S).reshape(B, 3, self.n, 32, 32)
        return out[torch.arange(B), :, task]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    rows = json.loads((OUT / "episodes.json").read_text())
    parts = split(rows)
    masks, segs, objects, target = labels(rows)
    seeds = sorted({r["image"]: r["seed"] for r in rows}.items())
    tokens = to_tokens(torch.from_numpy(np.stack([np.load(OUT / f"features_{s}.npy") for _, s in seeds])))
    vocab = sorted({rows[i]["task"] for i in parts["train"]})
    ids = torch.tensor([r["image"] for r in rows])
    tasks = torch.tensor([vocab.index(r["task"]) for r in rows])
    soft = torch.from_numpy(masks.reshape(len(rows), 3, 32, 8, 32, 8).mean((3, 5))).float()
    model = GridMask(len(vocab), a.width)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    pos_weight = torch.tensor(10.0)
    best, best_state, history = -1.0, None, []
    for epoch in range(1, a.epochs + 1):
        t1 = time.time()
        for sub in np.array_split(rng.permutation(parts["train"]), math.ceil(len(parts["train"]) / 16)):
            logits = model(tokens[ids[sub]], tasks[sub])
            loss = F.binary_cross_entropy_with_logits(logits, soft[sub], pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 3 == 0 or epoch == a.epochs:
            val = evaluate(model, tokens, ids, tasks, masks, segs, objects, target, np.array(parts["val"]))
            history.append(dict(epoch=epoch, **val))
            print(f"epoch {epoch} loss {loss.item():.4f} ({time.time() - t1:.0f} s) val "
                  + json.dumps({k: round(v, 3) for k, v in val.items()}), flush=True)
            if val["pixel_iou_median"] > best:
                best, best_epoch = val["pixel_iou_median"], epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test = evaluate(model, tokens, ids, tasks, masks, segs, objects, target, np.array(parts["test"]))
    cells = {}
    for i in parts["test"]:
        cells.setdefault(rows[i]["cell"], []).append(i)
    by_cell = {c: dict(n=len(sub), **evaluate(model, tokens, ids, tasks, masks, segs, objects, target, np.array(sub)))
               for c, sub in sorted(cells.items())}
    reference = json.loads((OUT / "mask_head_report.json").read_text())["test"]
    report = dict(grid="8x8 tokens (pixel shuffle 4)", width=a.width, epochs=a.epochs, best_epoch=best_epoch,
                  history=history, test=test, test_by_cell=by_cell, reference_32x32=reference)
    (OUT / f"grid_probe_report{'_' + a.tag if a.tag else ''}.json").write_text(json.dumps(report, indent=1))
    print(f"test (held-out layouts), 8 x 8, width {a.width}, best epoch {best_epoch}:",
          json.dumps({k: round(v, 3) for k, v in test.items()}))
    for c, r in by_cell.items():
        print(f"  {c:12s} n={r['n']:3d} right object {r['majority_instance_correct']:.3f} "
              f"pixel IoU {r['pixel_iou_median']:.3f}")
    print("reference, 32 x 32:          ", json.dumps({k: round(v, 3) for k, v in reference.items()}))


if __name__ == "__main__":
    main()
