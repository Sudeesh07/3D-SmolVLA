"""Where data, checkpoints and outputs live (stdlib only).

Everything generated (demos, completion datasets, checkpoints, evaluations) goes under one root directory,
`$SMOLVLA3D_ROOT` (default: ./smolvla3d_data), never into the repository:

    $SMOLVLA3D_ROOT/data/demos/<set>/*.h5        expert demonstrations (scripts/record_demos.py)
    $SMOLVLA3D_ROOT/outputs/smolvla/<run>/       SmolVLA training runs (scripts/train_smolvla.py)
    $SMOLVLA3D_ROOT/outputs/grasp_models/        grasp-model features, heads and reports (experiments/grasp_models)
    $SMOLVLA3D_ROOT/outputs/trajectory_conf_v1/  completion model and confidence calibrator used by the 3D grasp path
"""

import os
from pathlib import Path

ROOT = Path(os.environ.get("SMOLVLA3D_ROOT", "smolvla3d_data")).expanduser()
DEMOS = ROOT / "data" / "demos"
OUTPUTS = ROOT / "outputs"
