"""Verify paired inputs and report clean lifts with and without live depth refinement."""
import csv
import json
from statistics import median

from smolvla3d.utils.paths import OUTPUTS

OUT = OUTPUTS / "grasp_models"


def read(name):
    return json.loads((OUT / name).read_text())


def records(arm, suffix, panel):
    path = OUT / f"rollouts_{arm}{suffix}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    indexed = {r["index"]: r for r in rows}
    if len(rows) != len(panel) or set(indexed) != set(panel):
        raise ValueError(f"Incomplete or duplicate episodes in {path}")
    return [indexed[i] for i in panel]


def main():
    split = read("split.json")
    predictions = {r["index"]: r for r in read("predictions.json")}
    rows = []
    seeds_seen = set()
    for name, panel, suffix in (("original", split["panel"], ""),
                                ("fresh", read("fresh_panel.json"), "_fresh")):
        rgb = records("learned", suffix, panel)
        obs = records("observed", suffix, panel)
        seeds = {r["seed"] for r in obs}
        assert not seeds & seeds_seen
        seeds_seen.update(seeds)
        for a, b in zip(rgb, obs):
            assert all(a[k] == b[k] for k in ("seed", "target_slot", "instruction", "cell"))
            pred = predictions[b["index"]]
            assert b["commanded_yaw"] == pred["yaw"] and b["rgb_xyz"] == pred["xyz"]
            assert b["max_camera_mae"] < .1
        for arm, runs in (("RGB", rgb), ("RGB + observed depth", obs)):
            row = dict(panel=name, arm=arm, episodes=len(panel))
            for key in ("selected", "grasp_success", "success", "clean_success", "collided"):
                row[key] = sum(r[key] for r in runs)
            row["median_preclose_xy_mm"] = round(median(r["xy_mm"] for r in runs if r["xy_mm"] is not None), 2)
            row["recovered_vs_rgb"] = sum(b["clean_success"] and not a["clean_success"] for a,b in zip(rgb,runs))
            row["lost_vs_rgb"] = sum(a["clean_success"] and not b["clean_success"] for a,b in zip(rgb,runs))
            rows.append(row)
    with (OUT / "observed_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
