"""SmolVLA vision-encoder patch features for the fusion (vla/vision_features.py). Needs the `smolvla3d-vla` env,
a CUDA GPU and the cached `lerobot/smolvla_base` weights (HF_HOME); skipped otherwise."""

import os
import unittest

import torch

try:
    from lerobot.policies.smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.modeling_smolvla import resize_with_pad

    from smolvla3d.vla.vision_features import smolvla_patch_features

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    AVAILABLE = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (7, 5)
except ImportError:
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, "needs lerobot (smolvla3d-vla env), a CC>=7.5 GPU and cached smolvla_base")
class TestSmolVLAPatchFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").cuda().eval()
        except Exception as e:  # weights not cached
            raise unittest.SkipTest(f"smolvla_base unavailable: {e}")

    def test_shape_matches_vision_model_and_is_local(self):
        torch.manual_seed(0)
        rgb = torch.rand(1, 2, 3, 256, 256, device="cuda")
        f = smolvla_patch_features(self.policy, rgb, pool=2)
        self.assertEqual(tuple(f.shape), (1, 2, 768, 16, 16))
        vm = self.policy.model.vlm_with_expert.get_vlm_model().vision_model
        x = resize_with_pad(rgb[0], 512, 512, pad_value=0) * 2 - 1
        with torch.no_grad():
            ref = vm(pixel_values=x.to(vm.dtype)).last_hidden_state.float().view(2, 32, 32, 768).permute(0, 3, 1, 2)
        torch.testing.assert_close(torch.nn.functional.avg_pool2d(ref, 2), f[0], atol=1e-3, rtol=1e-3)
        rgb2 = rgb.clone()
        rgb2[0, 1, :, 32:48, 192:208] = torch.rand(3, 16, 16, device="cuda")  # grid cell (2, 12) of view 1
        diff = (smolvla_patch_features(self.policy, rgb2, pool=2) - f)[0, 1].norm(dim=0)
        self.assertEqual(divmod(int(diff.argmax()), 16), (2, 12))


if __name__ == "__main__":
    unittest.main()
