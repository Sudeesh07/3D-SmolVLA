"""completion.data.select_cameras: camera subsets of a stored multi-camera split (pure numpy)."""

import unittest

import numpy as np

from smolvla3d.completion.data import ARRAY_KEYS_PER_SAMPLE, select_cameras
from smolvla3d.perception.occlusion import OBJECT, SELF, VISIBLE


def synthetic(num_cams=3):
    # sample 0: 2 points from cam 0, 3 from cam 1, 1 from cam 2; sample 1: 4 points from cam 2 only
    cams = [np.array([0, 0, 1, 1, 1, 2]), np.array([2, 2, 2, 2])]
    pts = [np.arange(len(c) * 3, dtype=np.float32).reshape(-1, 3) + 100 * i for i, c in enumerate(cams)]
    K = 4  # complete points per sample
    lpv = np.array([[[VISIBLE, SELF, OBJECT, SELF], [SELF, VISIBLE, OBJECT, SELF], [SELF, SELF, VISIBLE, OBJECT]]] * 2,
                   dtype=np.int8)
    data = dict(obs_points=np.concatenate(pts), obs_rgb=np.zeros((10, 3), np.uint8),
                obs_camera=np.concatenate(cams).astype(np.int8), obs_offsets=np.array([0, 6, 10]),
                config=dict(cameras=[f"c{i}" for i in range(num_cams)]),
                scene_depth=np.zeros((1, num_cams, 2, 2), np.int16), scene_K=np.zeros((1, num_cams, 3, 3)),
                scene_E=np.zeros((1, num_cams, 3, 4)), scene_rgb=np.zeros((1, num_cams, 2, 2, 3), np.uint8))
    for k in ARRAY_KEYS_PER_SAMPLE:
        data[k] = np.zeros((2,) + {"complete_points": (K, 3), "complete_label": (K,), "complete_label_per_view": (num_cams, K),
                                    "camera_centers": (num_cams, 3), "occlusion": (num_cams,), "visible_px": (num_cams,),
                                    "amodal_px": (num_cams,)}.get(k, ()))
    data["complete_label_per_view"] = lpv
    data["camera_centers"] = np.arange(2 * num_cams * 3, dtype=np.float32).reshape(2, num_cams, 3)
    data["model_id"] = np.array(["a", "b"])
    return data


class TestSelectCameras(unittest.TestCase):
    def test_subset_points_labels_and_scene_arrays(self):
        d = synthetic()
        out = select_cameras(d, [0, 2])
        self.assertEqual(out["obs_offsets"].tolist(), [0, 3, 7])  # sample 0: cams 0 (2) + 2 (1); sample 1: 4
        self.assertEqual(out["obs_camera"].tolist(), [0, 0, 1, 1, 1, 1, 1])  # cam 2 renumbered to 1
        np.testing.assert_array_equal(out["obs_points"][:2], d["obs_points"][:2])
        np.testing.assert_array_equal(out["obs_points"][2], d["obs_points"][5])
        # visible if any chosen view sees it, else the first chosen view's label
        self.assertEqual(out["complete_label"][0].tolist(), [VISIBLE, SELF, VISIBLE, SELF])
        self.assertEqual(out["scene_rgb"].shape[1], 2)
        np.testing.assert_array_equal(out["camera_centers"][0], d["camera_centers"][0][[0, 2]])

    def test_keep_mask(self):
        d = synthetic()
        out = select_cameras(d, [0, 1], keep=np.array([True, False]))
        self.assertEqual(out["obs_offsets"].tolist(), [0, 5])
        self.assertEqual(out["model_id"].tolist(), ["a"])
        self.assertEqual(out["source_index"].tolist(), [0])


if __name__ == "__main__":
    unittest.main()
