"""Audit clean demonstrations and hold out entire layouts within each clutter cell."""
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from smolvla3d.utils.paths import DEMOS


def main():
    root = DEMOS / "recovery_v1"
    out = Path(__file__).resolve().parent / "inputs"
    out.mkdir(exist_ok=True)
    sources = defaultdict(dict)
    recovery_errors = []
    toward = []
    for mode in ("standard", "recovery"):
        for path in sorted(root.glob(f"{mode}_*.h5")):
            with h5py.File(path) as f:
                for name, group in f.items():
                    assert group.attrs["success"] and not group.attrs["collided"]
                    sources[mode][name] = path
                    if mode == "recovery":
                        goal = np.array(json.loads(group.attrs["grasp_tcp_position"]))[:2]
                        error = goal - group["obs/tcp_pose"][0, :2]
                        recovery_errors.append(1000 * np.linalg.norm(error))
                        toward.append(error @ group["actions"][0, :2] > 0)
    paired = sorted(sources["standard"].keys() & sources["recovery"].keys())
    assert len(paired) == 176
    by_cell = defaultdict(set)
    for name in paired:
        seed = int(name.split("_")[1])
        by_cell[seed % 6].add(seed)
    rng = np.random.default_rng(163)
    test = set()
    for layouts in by_cell.values():
        test.update(rng.choice(sorted(layouts), max(1, round(0.2 * len(layouts))), replace=False))
    for mode in sources:
        for split in ("fit", "test"):
            with h5py.File(out / f"{split}_{mode}.h5", "w") as dest:
                for name in paired:
                    seed = int(name.split("_")[1])
                    if (seed in test) == (split == "test"):
                        dest[name] = h5py.ExternalLink(str(sources[mode][name]), "/" + name)
                print(mode, split, len(dest))
    print("Test layouts", len(test), "of", sum(map(len, by_cell.values())))
    print("Recovery initial actual XY offsets mm min/median/max", np.percentile(recovery_errors, [0, 50, 100]))
    print("First action toward goal", sum(toward), "of", len(toward))


if __name__ == "__main__":
    main()
