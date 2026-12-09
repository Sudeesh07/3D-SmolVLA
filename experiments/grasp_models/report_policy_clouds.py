"""Paired clean-pick contrasts on identical placed scenes, with paired scene-bootstrap intervals."""
import json
import sys
from pathlib import Path

import numpy as np

ARMS = ("baseline", "observed", "completed", "confident")


def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    by_seed = {row["seed"]: row for row in rows}
    if len(rows) != 100 or set(by_seed) != set(range(500, 600)):
        raise ValueError(f"incomplete or repeated seeds in {path}")
    return by_seed


def contrast(left, right, seeds):
    diff = np.array([int(right[s]["clean_success"]) - int(left[s]["clean_success"]) for s in seeds])
    if not len(diff):
        return {"placed": 0}
    rng = np.random.default_rng(7341)
    interval = np.quantile(rng.choice(diff, size=(10000, len(diff))).mean(1), [.025, .975])
    return dict(placed=len(seeds), left_clean=sum(int(left[s]["clean_success"]) for s in seeds),
                right_clean=sum(int(right[s]["clean_success"]) for s in seeds),
                gained=int((diff > 0).sum()), lost=int((diff < 0).sum()), delta=float(diff.mean()),
                paired_bootstrap95=interval.tolist())


def report(root):
    baseline = read(root / "baseline/normal.jsonl")
    placed = [s for s,r in sorted(baseline.items()) if not r.get("layout_failed")]
    groups = {"all": placed}
    for s in placed:
        groups.setdefault(str(baseline[s]["clutter_bin"]), []).append(s)
    runs, summary = {}, {}
    for arm in ARMS:
        summary[arm] = {}
        for path in sorted((root / arm).glob("*.jsonl")):
            rows = read(path)
            runs[arm, path.stem] = rows
            if set(placed) != {s for s,r in rows.items() if not r.get("layout_failed")}:
                raise ValueError(f"placement mismatch: {path}")
            for s in placed:
                if rows[s]["target"] != baseline[s]["target"] or rows[s]["cell"] != baseline[s]["cell"]:
                    raise ValueError(f"scene mismatch: {path}, seed {s}")
                np.testing.assert_allclose(rows[s]["waypoint"], baseline[s]["waypoint"], atol=1e-4, rtol=0,
                                           err_msg=f"waypoint mismatch: {path}, seed {s}")
            summary[arm][path.stem] = dict(
                placed=len(placed), layout_failed=len(baseline)-len(placed),
                **{m: sum(int(rows[s][m]) for s in placed) for m in
                   ("clean_success", "success", "grasp_success", "collided", "disturbed")})
    pairs = [(("baseline", "normal"), (a, "normal")) for a in ARMS[1:]]
    pairs += [(("observed", "normal"), ("completed", "normal")), (("completed", "normal"), ("confident", "normal"))]
    for arm in ARMS[1:]:
        modes = ["remove", "shuffle"] + (["uniform_conf"] if arm == "confident" else [])
        pairs.extend([((arm, mode), (arm, "normal")) for mode in modes])
    effects = {".".join(l) + "_to_" + ".".join(r):
               {g: contrast(runs[l], runs[r], ids) for g, ids in groups.items()} for l,r in pairs}
    (root / "paired_report.json").write_text(json.dumps(dict(outcomes=summary, contrasts=effects), indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    report(Path(sys.argv[1]))

