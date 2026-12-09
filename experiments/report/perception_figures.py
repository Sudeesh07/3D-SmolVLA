"""Figures of the learned 3D perception path for the project report (CPU, cached data only).

1. masks.png: the instruction-conditioned target mask on one held-out layout, one row per instruction, over the
   three fixed cameras (mask head on the cached frozen SigLIP features).
2. grasp_<task>.png: one held-out episode per object: observed points (from the learned mask), completed points
   coloured by calibrated confidence, the expert's grasp, the regression head's grasp and the per-point head's
   grasp, from above and from the side.
3. completion_<task>.mp4: the same point cloud turning, for the report's video section.
4. grasp_errors.json: per-episode errors of both heads on the 136 held-out episodes, by object.

    PYTHONPATH=src:experiments/grasp_models python experiments/report/perception_figures.py --out experiments/report/site/img
"""
import argparse
import json
from pathlib import Path

import h5py
import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from grasp_head import GraspHead, GraspVote, errors
from prepare import CAMS, OUT
from target_mask import TargetMask
from train import split

INK, OBS = "#1d2327", "#8a949c"
COLORS = dict(expert="#111111", regress="#e8740c", vote="#0f9d58")


def heads(vocab_rows):
    out = {}
    for name, cls in (("regress", GraspHead), ("vote", GraspVote)):
        ck = torch.load(OUT / f"{'grasp_head' if name == 'regress' else 'grasp_vote'}_completed.pt", weights_only=True,
                        map_location="cpu")
        m = cls(len(ck["vocab"]), "completed").eval()
        m.load_state_dict(ck["model"])
        out[name] = (m, ck["vocab"])
    return out


def grasp_predictions(d, rows, idx, models):
    T = {k: torch.from_numpy(d[k][idx]) for k in ("obs", "inf", "conf")}
    res = {}
    with torch.no_grad():
        for name, (m, vocab) in models.items():
            task = torch.tensor([vocab.index(rows[i]["task"]) for i in idx])
            pos, yv = m(T["obs"], T["inf"], T["conf"], task)
            res[name] = (pos.numpy(), (0.5 * torch.atan2(yv[:, 1], yv[:, 0])).numpy())
    return res


def jaw(ax, xyz, yaw, color, dims, label, marker="o"):
    c = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    a, b = xyz + 0.04 * c, xyz - 0.04 * c
    ax.plot([a[dims[0]], b[dims[0]]], [a[dims[1]], b[dims[1]]], color=color, lw=2.2, solid_capstyle="round")
    ax.scatter([xyz[dims[0]]], [xyz[dims[1]]], s=60, color=color, marker=marker, zorder=5, label=label,
               edgecolors="white", linewidths=1.0)


def grasp_figure(path, i, d, rows, pred, j):
    obs, inf, conf = d["obs"][i], d["inf"][i], d["conf"][i]
    g = d["grasp"][i]
    gyaw = np.arctan2(d["closing"][i, 1], d["closing"][i, 0])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), dpi=130)
    for ax, dims, title in ((axes[0], (0, 1), "from above (x, y)"), (axes[1], (0, 2), "from the side (x, z)")):
        ax.scatter(obs[:, dims[0]], obs[:, dims[1]], s=3, color=OBS, alpha=0.55, label="observed (learned mask)")
        sc = ax.scatter(inf[:, dims[0]], inf[:, dims[1]], s=3, c=conf, cmap="viridis", vmin=0, vmax=1,
                        label="completed (colour = confidence)")
        jaw(ax, g, gyaw, COLORS["expert"], dims, "expert grasp (label)", "X")
        jaw(ax, pred["regress"][0][j], pred["regress"][1][j], COLORS["regress"], dims, "regression head")
        jaw(ax, pred["vote"][0][j], pred["vote"][1][j], COLORS["vote"], dims, "per-point head")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(title, fontsize=10, color=INK)
        ax.tick_params(labelsize=7)
        ax.set_xlabel("m", fontsize=8)
    cb = fig.colorbar(sc, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("calibrated confidence P(error < 5 mm)", fontsize=8)
    axes[0].legend(loc="upper left", fontsize=7, framealpha=0.85, markerscale=1.2)
    fig.suptitle(f'"{rows[i]["task"]}"  ({rows[i]["cell"]}, held-out layout {rows[i]["seed"]})', fontsize=11,
                 color=INK)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def turning_video(path, i, d, rows, pred, j, frames=96):
    obs, inf, conf = d["obs"][i], d["inf"][i], d["conf"][i]
    center = np.concatenate([obs, inf]).mean(0)
    writer = imageio_ffmpeg.write_frames(str(path), (640, 480), fps=24, codec="libx264", quality=None,
                                         output_params=["-crf", "26", "-movflags", "+faststart"])
    writer.send(None)
    for f in range(frames):
        fig = plt.figure(figsize=(6.4, 4.8), dpi=100)
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(*(obs - center).T, s=2, color=OBS, alpha=0.6)
        ax.scatter(*(inf - center).T, s=2, c=conf, cmap="viridis", vmin=0, vmax=1)
        for name, (xyz, yaw), col in (("expert", (d["grasp"][i], np.arctan2(d["closing"][i, 1], d["closing"][i, 0])), COLORS["expert"]),
                                      ("regress", (pred["regress"][0][j], pred["regress"][1][j]), COLORS["regress"]),
                                      ("vote", (pred["vote"][0][j], pred["vote"][1][j]), COLORS["vote"])):
            c = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            seg = np.stack([xyz + 0.04 * c, xyz - 0.04 * c]) - center
            ax.plot(*seg.T, color=col, lw=2.5)
            ax.scatter(*(xyz - center), s=40, color=col)
        r = 0.07
        ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(-r, r)
        ax.view_init(elev=28, azim=f * 360 / frames)
        ax.set_axis_off()
        ax.set_title(f'"{rows[i]["task"]}": grey observed, coloured completed by confidence\n'
                     "black expert grasp, orange regression head, green per-point head", fontsize=9)
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        writer.send(np.ascontiguousarray(img))
        plt.close(fig)
    writer.close()


def mask_figure(path, rows, d_idx):
    """Mask head on one held-out layout, one row per instruction recorded on it."""
    ck = torch.load(OUT / "mask_head.pt", weights_only=True, map_location="cpu")
    vocab = ck["vocab"]
    model = TargetMask(len(vocab)).eval()
    model.load_state_dict(ck["model"])
    first = rows[d_idx[0]]
    feats = torch.from_numpy(np.load(OUT / f"features_{first['seed']}.npy")).float()[None]
    with h5py.File(first["file"], "r") as f:
        rgb = [f[first["episode"]][f"obs/{c}/rgb"][0] for c in CAMS]
    fig, axes = plt.subplots(len(d_idx), 3, figsize=(9, 3.05 * len(d_idx)), dpi=110)
    for r, i in enumerate(d_idx):
        with torch.no_grad():
            logits = model(feats, torch.tensor([vocab.index(rows[i]["task"])]))[0]
        prob = torch.sigmoid(F.interpolate(logits[:, None], size=(256, 256), mode="bilinear", align_corners=False))[:, 0]
        for c in range(3):
            ax = axes[r, c]
            ax.imshow(rgb[c])
            overlay = np.zeros((256, 256, 4))
            overlay[..., 1] = 1.0
            overlay[..., 3] = 0.55 * (prob[c].numpy() > 0.5)
            ax.imshow(overlay)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(CAMS[c].replace("_", " "), fontsize=9)
            if c == 0:
                ax.set_ylabel(f'"{rows[i]["task"]}"', fontsize=9)
    fig.suptitle(f"Same scene, different instructions: the mask head (green) selects the named object "
                 f"(held-out layout {first['seed']}, {first['cell']})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--videos", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.videos.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows = json.loads((OUT / "episodes.json").read_text())
    parts = split(rows)
    d = np.load(OUT / "grasp_data.npz")
    test = np.array([i for i in parts["test"] if d["valid"][i]])
    models = heads(rows)
    pred = grasp_predictions(d, rows, test, models)
    g = torch.from_numpy(d["grasp"][test]); c = torch.from_numpy(d["closing"][test])
    per = []
    for name in ("regress", "vote"):
        pos = torch.from_numpy(pred[name][0])
        yv = torch.stack([torch.cos(2 * torch.from_numpy(pred[name][1])), torch.sin(2 * torch.from_numpy(pred[name][1]))], 1)
        xy, dz, dyaw = errors(pos, yv, g, c)
        per.append((name, xy.numpy(), dz.numpy(), np.degrees(dyaw.numpy())))
    table = [dict(episode=rows[i]["episode"], task=rows[i]["task"], cell=rows[i]["cell"],
                  **{f"{n}_{k}": float(v[j]) for n, xy, dz, dy in per for k, v in (("xy_mm", 1000 * xy), ("z_mm", 1000 * dz), ("yaw_deg", dy))})
             for j, i in enumerate(test)]
    (a.out / "grasp_errors.json").write_text(json.dumps(table, indent=1))
    # one held-out episode per object of interest: the median-error one for that object (not cherry-picked)
    chosen = {}
    for task in ("pick up the mug", "pick up the banana", "pick up the sugar box", "pick up the golf ball"):
        js = [j for j, i in enumerate(test) if rows[i]["task"] == task]
        if not js:
            continue
        err = np.array([per[1][1][j] for j in js])
        chosen[task] = js[int(np.argsort(err)[len(err) // 2])]
    for task, j in chosen.items():
        tag = task.replace("pick up the ", "").replace(" ", "_")
        grasp_figure(a.out / f"grasp_{tag}.png", test[j], d, rows, pred, j)
        print("figure", tag, rows[test[j]]["episode"], flush=True)
    j = chosen["pick up the mug"]
    turning_video(a.videos / "completion_mug.mp4", test[j], d, rows, pred, j)
    print("video mug", flush=True)
    by_seed = {}
    for i in parts["test"]:
        by_seed.setdefault(rows[i]["seed"], []).append(i)
    seed = max(by_seed, key=lambda s: (len(by_seed[s]), rows[by_seed[s][0]]["cell"].startswith("k8")))
    mask_figure(a.out / "masks.png", rows, sorted(by_seed[seed])[:3])
    print("masks", seed, flush=True)


if __name__ == "__main__":
    main()
