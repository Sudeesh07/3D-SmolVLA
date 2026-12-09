import unittest

import numpy as np

import torch
import torch.nn as nn

from smolvla3d.vla.grounding import GroundingHeads, InputTap, StateTap, TargetHead, coverage_blocks, grounding_loss
from smolvla3d.vla.lora import LoRALinear, adapter_state, apply_lora, load_adapters, unwrapped


class _Layer(nn.Module):
    """Minimal stand-in for a language-model layer with the attribute names the tap and LoRA use."""

    def __init__(self, d):
        super().__init__()
        self.self_attn = nn.Module()
        for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self.self_attn, n, nn.Linear(d, d))
        self.post_attention_layernorm = nn.LayerNorm(d)
        self.mlp = nn.Linear(d, d)

    def forward(self, h):
        a = self.self_attn
        h = h + a.o_proj(a.v_proj(h) + a.q_proj(h) + a.k_proj(h))
        return h + self.mlp(self.post_attention_layernorm(h))


class TestLoRA(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(_Layer(12) for _ in range(3))
        self.x = torch.randn(2, 5, 12)

    def run_model(self):
        h = self.x
        for layer in self.model.layers:
            h = layer(h)
        return h

    def test_identity_at_init_save_and_reload(self):
        before = self.run_model()
        self.assertEqual(len(apply_lora(self.model, 4)), 12)
        self.assertTrue(torch.equal(before, self.run_model()))
        with torch.no_grad():
            for m in self.model.modules():
                if isinstance(m, LoRALinear):
                    m.B.normal_(0, 0.1)
        adapted = self.run_model()
        self.assertFalse(torch.allclose(before, adapted))
        with unwrapped(self.model):  # what save_pretrained sees: the plain base model
            self.assertTrue(torch.equal(before, self.run_model()))
            base_state = {k: v.clone() for k, v in self.model.state_dict().items()}
        saved = adapter_state(self.model)
        fresh = nn.Module()
        fresh.layers = nn.ModuleList(_Layer(12) for _ in range(3))
        fresh.load_state_dict(base_state)
        self.assertEqual(load_adapters(fresh, saved), 12)
        self.model = fresh
        self.assertTrue(torch.equal(adapted, self.run_model()))  # exactly the trained model

    def test_only_adapters_train(self):
        for p in self.model.parameters():
            p.requires_grad_(False)
        apply_lora(self.model, 2)
        self.run_model().sum().backward()
        lora = [m for m in self.model.modules() if isinstance(m, LoRALinear)]
        self.assertTrue(all(m.B.grad is not None for m in lora))
        self.assertTrue(all(m.base.weight.grad is None for m in lora))


class TestGrounding(unittest.TestCase):
    def test_coverage_blocks_token_order(self):
        mask = np.zeros((1, 256, 256), bool)
        mask[0, 40:90, 100:150] = True  # rows 40-89 -> token rows 1-2; cols 100-149 -> token cols 3-4
        cov = coverage_blocks(mask)[0].astype(np.float32)
        self.assertEqual(sorted(np.flatnonzero(cov).tolist()), [11, 12, 19, 20])
        self.assertAlmostEqual(float(cov[19]), 26 * 28 / 1024, places=3)  # rows 64-89 x cols 100-127 of its block
        self.assertAlmostEqual(float(cov.sum() * 32 * 32), 50 * 50, places=0)

    def test_loss_prefers_target_and_skips_unseen_cameras(self):
        cov = torch.zeros(1, 2, 64)
        cov[0, 0, 5] = 1.0  # camera 1 does not see the target
        good = {8: torch.full((1, 2, 64), -5.0)}
        good[8][0, 0, 5] = 5.0
        bad = {8: torch.zeros(1, 2, 64)}
        lg, ig = grounding_loss(good, cov)
        lb, _ = grounding_loss(bad, cov)
        self.assertLess(lg.item(), lb.item())
        self.assertEqual(ig["seen"], 1)
        self.assertEqual(ig["top1"][8], 1.0)

    def test_tap_records_layer_output(self):
        model = nn.Module()
        model.layers = nn.ModuleList(_Layer(8) for _ in range(2))
        tap = StateTap(model, [2])
        x = torch.randn(1, 70, 8)
        with tap.capture() as states:
            h = x
            for layer in model.layers:
                h = layer(h)
        self.assertTrue(torch.allclose(states[2], h))
        heads = GroundingHeads([2], 8)
        self.assertEqual(tuple(heads(states, 1)[2].shape), (1, 1, 64))
        with torch.no_grad():  # inactive outside capture
            model.layers[0](x)
        self.assertEqual(tap._mid, {})


    def test_target_head_reads_tapped_input(self):
        proj = nn.Linear(6, 2)
        tap = InputTap(proj)
        x = torch.randn(3, 5, 6, requires_grad=True)
        with tap.capture() as hid:
            proj(x)
        self.assertIs(hid.x, x)
        head = TargetHead(6, 8)
        pred = head(hid.x)
        self.assertEqual(tuple(pred.shape), (3, 3))
        pred.sum().backward()
        self.assertIsNotNone(x.grad)  # the loss reaches the states that produce the actions
        proj(x)  # inactive outside capture
        self.assertIs(hid.x, x)


if __name__ == "__main__":
    unittest.main()
