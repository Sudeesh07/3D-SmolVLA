"""Zero-init geometry injection on a toy residual expert (CPU, both envs).

The toy expert reproduces SmolVLA's per-layer arithmetic
(h = attn(h) + h; out = mlp(norm(h)) + h), so the hook contract tested here is the one
the SmolVLA wrapper relies on.
"""

import unittest

try:
    import torch
    import torch.nn as nn

    from smolvla3d.vla.injection import (
        GeometryContext,
        GeometryCrossAttentionBlock,
        GlobalConfidenceGate,
        ResidualInjector,
        default_injection_layers,
        log_confidence_bias,
    )
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


if HAVE_TORCH:
    class ToyLayer(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.attn = nn.Linear(d, d)
            self.norm = nn.LayerNorm(d)
            self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

        def forward(self, h):
            h = self.attn(h) + h
            return self.mlp(self.norm(h)) + h

    class ToyExpert(nn.Module):
        def __init__(self, d=48, n=6):
            super().__init__()
            self.layers = nn.ModuleList([ToyLayer(d) for _ in range(n)])
            self.head = nn.Linear(d, 7)

        def forward(self, h):
            for layer in self.layers:
                h = layer(h)
            return self.head(h)


@unittest.skipUnless(HAVE_TORCH, "torch not available")
class TestInjection(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.d, self.dg = 48, 32
        self.expert = ToyExpert(self.d)
        for p in self.expert.parameters():
            p.requires_grad_(False)
        self.inj = ResidualInjector([(self.expert.layers[i].mlp, self.d) for i in (3, 5)], d_geo=self.dg, num_heads=4)
        self.h = torch.randn(2, 10, self.d)
        self.ctx = GeometryContext(torch.randn(2, 5, self.dg))

    def test_identity_at_init(self):
        self.assertTrue(self.inj.zero_init_ok())
        base = self.expert(self.h)
        with self.inj.geometry(self.ctx):
            out = self.expert(self.h)
        self.assertTrue(torch.equal(base, out))  # exact, not just close
        self.assertEqual(self.inj.calls, 2)

    def test_hook_is_live_and_context_scoped(self):
        base = self.expert(self.h)
        with torch.no_grad():
            for b in self.inj.blocks:
                b.zero_out.weight.normal_(std=0.05)
        with self.inj.geometry(self.ctx):
            changed = self.expert(self.h)
        self.assertGreater((changed - base).abs().max().item(), 1e-4)
        self.assertTrue(torch.equal(self.expert(self.h), base))  # no context -> base policy
        self.inj.enabled = [False, False]
        with self.inj.geometry(self.ctx):
            self.assertTrue(torch.equal(self.expert(self.h), base))  # skipped blocks
        self.inj.enabled = [True, True]
        self.inj.remove()
        with self.inj.geometry(self.ctx):
            self.assertTrue(torch.equal(self.expert(self.h), base))  # hooks removed

    def test_context_rules(self):
        with self.inj.geometry(self.ctx):
            with self.assertRaises(RuntimeError):
                with self.inj.geometry(self.ctx):
                    pass
        strict = ResidualInjector([(self.expert.layers[0].mlp, self.d)], d_geo=self.dg, require_context=True)
        with self.assertRaises(RuntimeError):
            self.expert(self.h)
        strict.remove()
        with self.assertRaises(ValueError):
            with self.inj.geometry(GeometryContext(torch.randn(3, 5, self.dg))):
                self.expert(self.h)  # batch mismatch

    def test_gradients_at_init(self):
        with self.inj.geometry(self.ctx):
            self.expert(self.h).square().mean().backward()
        for b in self.inj.blocks:
            self.assertGreater(b.zero_out.weight.grad.abs().max().item(), 0)
            # everything upstream of the zero layer gets exactly zero gradient at step 0
            self.assertEqual(b.q.weight.grad.abs().max().item(), 0.0)
        self.assertTrue(all(p.grad is None for p in self.expert.parameters()))
        opt = torch.optim.SGD(self.inj.parameters(), lr=0.1)
        opt.step()
        opt.zero_grad()
        with self.inj.geometry(self.ctx):
            self.expert(self.h).square().mean().backward()
        self.assertGreater(self.inj.blocks[0].q.weight.grad.abs().max().item(), 0)  # learning starts

    def test_mask_bias_gate(self):
        torch.manual_seed(1)
        blk = GeometryCrossAttentionBlock(self.d, self.dg, num_heads=4)
        nn.init.normal_(blk.zero_out.weight, std=0.1)
        h, g = torch.randn(1, 4, self.d), torch.randn(1, 3, self.dg)
        mask = torch.tensor([[True, True, False]])
        masked = blk(h, g, key_mask=mask)
        self.assertTrue(torch.allclose(masked, blk(h, g[:, :2]), atol=1e-6))  # mask == dropping the token
        # confidence -> 0 for an inferred token approaches masking it out
        conf = torch.tensor([[1.0, 1.0, 1e-12]])
        bias = log_confidence_bias(conf, torch.tensor([[False, False, True]]), floor=1e-12)
        self.assertEqual(bias[0, 0].item(), 0.0)  # observed tokens never biased
        self.assertTrue(torch.allclose(blk(h, g, key_bias=bias), masked, atol=1e-6))
        # no valid tokens at all: finite output through the null key
        out = blk(h, g, key_mask=torch.zeros(1, 3, dtype=torch.bool))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.equal(blk(h, g, gate=torch.zeros(1)), torch.zeros_like(out)))

    def test_bf16_host(self):
        expert = ToyExpert(self.d).to(torch.bfloat16)
        inj = ResidualInjector([(expert.layers[2].mlp, self.d)], d_geo=self.dg, num_heads=4)
        h = torch.randn(2, 10, self.d, dtype=torch.bfloat16)
        base = expert(h)
        with inj.geometry(self.ctx):
            out = expert(h)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(base, out))

    def test_gate_and_layers(self):
        gate = GlobalConfidenceGate()
        c = torch.rand(3, 6)
        inferred = torch.tensor([[True] * 3 + [False] * 3] * 3)
        out = gate(c, inferred)
        self.assertEqual(out.shape, (3,))
        self.assertTrue(torch.all((out > 0) & (out < 1)))
        self.assertTrue(torch.isfinite(gate(c, torch.zeros(3, 6, dtype=torch.bool))).all())
        self.assertEqual(default_injection_layers(16, 4), [8, 10, 13, 15])
        self.assertEqual(default_injection_layers(16, 1), [15])
        self.assertEqual(default_injection_layers(16, 8), list(range(8, 16)))
        with self.assertRaises(ValueError):
            default_injection_layers(16, 9)


if __name__ == "__main__":
    unittest.main()
