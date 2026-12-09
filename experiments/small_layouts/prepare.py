"""Freeze demo links for the paired policy pilot and disjoint completion splits."""
import collections
import json
from pathlib import Path

import h5py
import numpy as np

from smolvla3d.utils.paths import OUTPUTS

OUT = Path(__file__).resolve().parent / "inputs"
SOURCE = OUTPUTS / "grasp_models"


def main():
    rows = json.loads((SOURCE / "episodes.json").read_text())
    parts = json.loads((SOURCE / "split.json").read_text())
    rng = np.random.default_rng(7342)
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for i in parts["train"]:
        r = rows[i]
        groups[r["cell"]][r["seed"]].append(i)
    pilot = []
    for cell, seeds in sorted(groups.items()):
        count = 2 if cell == "k5_uniform" else 1
        for seed in rng.choice(sorted(s for s,v in seeds.items() if len(v)>=2),count,replace=False):
            pilot.extend(sorted(rng.choice(seeds[seed],2,replace=False).tolist()))
    val_seeds = sorted({rows[i]["seed"] for i in parts["val"]})
    cal = set(rng.permutation(val_seeds)[:len(val_seeds)//2])
    splits = dict(train=parts["train"], val=[i for i in parts["val"] if rows[i]["seed"] not in cal],
                  calibration=[i for i in parts["val"] if rows[i]["seed"] in cal], test=parts["test"])
    assigned = set()
    OUT.mkdir(exist_ok=True)
    for split, indices in {**splits,"pilot":pilot}.items():
        seeds = {rows[i]["seed"] for i in indices}
        if split != "pilot":
            assert not seeds & assigned
            assigned.update(seeds)
        path = OUT / (split + ".h5")
        with h5py.File(path, "w") as f:
            for i in indices:
                r = rows[i]
                f[r["episode"]] = h5py.ExternalLink(r["file"], "/" + r["episode"])
        with h5py.File(path, "r") as f:
            assert all(int(f[rows[i]["episode"]].attrs["seed"])==rows[i]["seed"] for i in indices)
        print(split, len(indices), "episodes", len(seeds), "layouts")
    (OUT/"pilot.json").write_text(json.dumps([rows[i] for i in pilot],indent=2))


if __name__ == "__main__":
    main()
