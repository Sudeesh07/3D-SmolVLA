"""Write paired results, including no-close cases in all rate denominators."""
import csv
import json

import numpy as np
from prepare import OUT, SEED


def main():
    panel = json.loads((OUT/"split.json").read_text())["panel"]
    all_rows, groups = [], {}
    for arm in ("recorded","learned","E0"):
        rows = [json.loads(line) for line in (OUT/f"rollouts_{arm}.jsonl").read_text().splitlines()]
        assert len(rows)==len(panel) and {r["index"] for r in rows}==set(panel)
        rows.sort(key=lambda r: panel.index(r["index"]))
        groups[arm] = rows
        closed = [r for r in rows if r["close_step"] is not None]
        result = {"arm":arm,"episodes":len(rows),"closed":len(closed)}
        for key in ("selected","pair_choice","grasp_success","success","clean_success","collided"):
            result[key] = sum(r[key] for r in rows)
        for key in ("xy_mm","yaw_deg"):
            result["median_"+key] = round(float(np.median([r[key] for r in closed])),2) if closed else None
        all_rows.append(result)
    with (OUT/"paired_results.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    # Both targets stay together when resampling layouts.
    difference = np.array([int(a["clean_success"])-int(b["clean_success"])
                           for a,b in zip(groups["learned"],groups["E0"])]).reshape(-1,2).mean(1)
    # Two sampled layouts in each of the six conditions.
    cells = np.array([r["cell"] for r in groups["learned"][::2]])
    rng = np.random.default_rng(SEED)
    by_cell = [rng.choice(difference[cells == c], (10000, sum(cells == c)), replace=True)
               for c in sorted(set(cells))]
    draws = np.concatenate(by_cell, axis=1).mean(1)
    bounds = np.quantile(draws, [.025, .975])
    episodes = json.loads((OUT/"episodes.json").read_text())
    predictions = json.loads((OUT/"predictions.json").read_text())
    errors = []
    for pred in predictions:
        row = episodes[pred["index"]]
        delta = np.array(pred["xyz"]) - row["xyz"]
        angle = np.arctan2(*row["closing"][1::-1])
        yaw = abs((pred["yaw"] - angle + np.pi/2) % np.pi - np.pi/2)
        errors.append([1000*np.linalg.norm(delta[:2]), 1000*abs(delta[2]), np.degrees(yaw)])
    parts = json.loads((OUT/"split.json").read_text())
    layouts = {k:{episodes[i]["seed"] for i in parts[k]} for k in ("train","val","test")}
    assert not (layouts["train"] & layouts["val"] or layouts["train"] & layouts["test"]
                or layouts["val"] & layouts["test"])
    assert {r["index"] for r in predictions} == set(parts["test"])
    report = dict(rows=all_rows, learned_minus_e0_clean_rate=float(difference.mean()),
                  stratified_layout_bootstrap_interval=bounds.tolist(),
                  layouts={k:len(v) for k,v in layouts.items()},
                  demonstrations={k:len(v) for k,v in parts.items()},
                  test_waypoint_median=dict(zip(("xy_mm","height_mm","yaw_deg"),np.median(errors,0))),
                  largest_reset_camera_mae=max(r["max_camera_mae"] for group in groups.values() for r in group),
                  metric_definition="Selection uses the nearest reset object XY collision footprint at the first close, with a 20 mm reach tolerance. No-close counts as a miss. Jaw angles are modulo 180 degrees. Position and angle medians use episodes with a close.")
    (OUT/"summary.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
