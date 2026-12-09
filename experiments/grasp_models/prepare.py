"""Cache frozen RGB features and expert labels once per reset layout."""
import glob
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from smolvla3d.utils.paths import OUTPUTS, ROOT
from smolvla3d.vla.smolvla_policy import load_agent
from smolvla3d.vla.vision_features import smolvla_patch_features

OUT = OUTPUTS / "grasp_models"
# Any SmolVLA checkpoint fine-tuned from lerobot/smolvla_base: only its frozen SigLIP vision encoder is used.
E0 = OUTPUTS / "smolvla/e0_c4_v3_b32_s20k/policy_best"
CAMS = ("base_camera", "left_camera", "right_camera")
SEED = 7341


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    agent = load_agent(str(E0))
    torch.manual_seed(SEED)
    projection = torch.linalg.qr(torch.randn(768, 96)).Q.cuda()
    torch.save(projection.cpu(), OUT / "projection.pt")
    rows, seeds = [], []
    matrix = None
    paths = sorted(glob.glob(str(ROOT / "data/demos/mixed_v1/*.h5")))
    for path in paths:
        with h5py.File(path, "r") as f:
            groups = {}
            for name in sorted(f):
                if name.startswith("ep_"):
                    groups.setdefault(int(f[name].attrs["seed"]), []).append(name)
            keys = sorted(groups)
            for start in range(0, len(keys), 4):
                images = []
                for seed in keys[start:start+4]:
                    names = groups[seed]
                    first = f[names[0]]
                    rgb = np.stack([first[f"obs/{c}/rgb"][0] for c in CAMS])
                    images.append(rgb)
                    cameras = np.stack([first[f"camera/{c}/intrinsic_cv"][()] @
                                        first[f"camera/{c}/extrinsic_cv"][()] for c in CAMS])
                    if matrix is None:
                        matrix = cameras
                    assert np.allclose(matrix, cameras)
                    for name in names:
                        g = f[name]
                        if name != names[0]:
                            assert all(np.array_equal(rgb[i], g[f"obs/{c}/rgb"][0]) for i,c in enumerate(CAMS))
                        rows.append(dict(seed=seed, image=len(seeds), slot=int(g.attrs["target_idx"]),
                                         task=str(g.attrs["instruction"]), cell=str(g.attrs["cell"]),
                                         xyz=g.attrs["grasp_tcp_position"].tolist() if not isinstance(g.attrs["grasp_tcp_position"], str) else json.loads(g.attrs["grasp_tcp_position"]),
                                         closing=g.attrs["grasp_closing"].tolist() if not isinstance(g.attrs["grasp_closing"], str) else json.loads(g.attrs["grasp_closing"]),
                                         episode=name, file=path))
                    seeds.append(seed)
                x = torch.as_tensor(np.stack(images),device="cuda").permute(0,1,4,2,3).float()/255
                with torch.no_grad():
                    feats = smolvla_patch_features(agent.policy, x, pool=1)
                    feats = torch.nn.functional.layer_norm(feats.movedim(2,-1), (768,)) @ projection
                for seed, feature in zip(keys[start:start+4], feats):
                    np.save(OUT / f"features_{seed}.npy", feature.movedim(-1,1).half().cpu().numpy())
        print(Path(path).name, len(seeds), "layouts", flush=True)
    np.save(OUT/"cameras.npy", matrix)
    (OUT/"episodes.json").write_text(json.dumps(rows))

if __name__ == "__main__":
    main()
