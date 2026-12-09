"""Compare the four combinations of RGB-predicted and recorded grasp components."""
import csv
import json
from statistics import median

from smolvla3d.utils.paths import OUTPUTS

OUT = OUTPUTS / "grasp_models"
ARMS = ("learned", "recorded_yaw", "recorded_xyz", "recorded")


def main():
    panel = json.loads((OUT / "split.json").read_text())["panel"]
    episodes = json.loads((OUT / "episodes.json").read_text())
    groups = {}
    changes = {}
    metrics = []
    for arm in ARMS:
        records = [json.loads(line) for line in (OUT / f"rollouts_{arm}.jsonl").read_text().splitlines()]
        by_id = {r["index"]: r for r in records}
        if set(by_id) != set(panel) or len(records) != len(panel):
            raise ValueError(f"{arm}: incomplete or duplicate panel")
        for i in panel:
            r, ep = by_id[i], episodes[i]
            if (r["seed"], r["target_slot"], r["instruction"], r["cell"], r["policy"]) != (
                    ep["seed"], ep["slot"], ep["task"], ep["cell"], arm):
                raise ValueError(f"{arm}: episode mismatch at index {i}")
        groups[arm] = by_id
        base = groups["learned"]
        recovered = {i for i in panel if by_id[i]["clean_success"] and not base[i]["clean_success"]}
        lost = {i for i in panel if base[i]["clean_success"] and not by_id[i]["clean_success"]}
        changes[arm] = (recovered, lost)
        closed = [r for r in records if r["close_step"] is not None]
        result = dict(arm=arm, episodes=len(records), closed=len(closed))
        for key in ("selected", "grasp_success", "success", "clean_success", "collided"):
            result[key] = sum(r[key] for r in records)
        result.update(median_xy_mm=round(median(r["xy_mm"] for r in closed), 2),
                      median_yaw_deg=round(median(r["yaw_deg"] for r in closed), 2),
                      recovered_clean=len(recovered), lost_clean=len(lost),
                      max_reset_camera_mae=max(r["max_camera_mae"] for r in records))
        metrics.append(result)
    with (OUT / "substitution_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=metrics[0])
        writer.writeheader()
        writer.writerows(metrics)
    with (OUT / "substitution_episodes.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "seed", "slot", "task", "cell", *[arm + "_clean" for arm in ARMS]])
        for i in panel:
            ep = episodes[i]
            writer.writerow([i, ep["seed"], ep["slot"], ep["task"], ep["cell"],
                             *[int(groups[arm][i]["clean_success"]) for arm in ARMS]])
    print(json.dumps(metrics, indent=2))
    xyz, yaw = changes["recorded_xyz"][0], changes["recorded_yaw"][0]
    failures = {i for i in panel if not groups["learned"][i]["clean_success"]}
    print("Previously unsuccessful episodes recovered by XYZ alone only, yaw alone only, either, neither:",
          len(xyz - yaw), len(yaw - xyz), len(xyz & yaw), len(failures - xyz - yaw))


if __name__ == "__main__":
    main()
