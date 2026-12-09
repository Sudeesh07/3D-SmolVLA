"""Compare confidence against measured 5 mm surface accuracy on the same test frames."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
reports = [json.loads((root / f"test_{tag}/report.json").read_text()) for tag in ("v1","v2")]
with np.load(root/"test_v1/frames.npz") as a, np.load(root/"test_v2/frames.npz") as b:
    for key in ("model_id","episode","phase","pose","grasped"):
        np.testing.assert_array_equal(a[key],b[key])
assert all(np.isclose(r["meta"]["tau_m"], .005) for r in reports)
with (root/"heldout_calibration.csv").open("w",newline="") as f:
    writer = csv.writer(f)
    writer.writerow(("model","group","confidence","fraction_within_5mm","signed_overconfidence","ece"))
    for model,rep in zip(("v1","v2"),reports):
        groups = {"overall":rep["overall"], **rep["by_phase"], **rep["by_grasp"]}
        for name,stats in groups.items():
            if not stats["frames"]:
                continue
            c, accuracy = stats["mean_confidence"],stats["frac_within_tau"]
            writer.writerow((model,name,c,accuracy,c-accuracy,stats["ece"]))
            print(model,name,"confidence",round(c,3),"within 5 mm",round(accuracy,3),"ECE",round(stats["ece"],3))
