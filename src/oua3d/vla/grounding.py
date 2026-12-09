"""Grounding heads on SmolVLA's language-model image tokens (training-only auxiliary loss).

SmolVLA's prefix is [64 image tokens per camera, in camera order] + [instruction tokens] + [state token]; each camera's
64 tokens are its 8 x 8 grid after pixel shuffle, row-major (token k covers rows 32 * (k // 8) .. and columns
32 * (k % 8) .. of the 256 x 256 image). `StateTap` records the residual-stream output of chosen language-model layers
for the prefix during a training forward (hooks on the layer's post-attention norm and MLP; inactive otherwise).

`GroundingHeads` score every image token with one small MLP per tapped layer, shared by all instructions: the only way
to score the named object's tokens high is for the language model's states to carry the instruction, so the loss
trains the language model (through LoRA) to link instruction and object. Labels: the fraction of each token's 32 x 32
block covered by the target's segmentation (training data only). Loss per camera: cross-entropy between the softmax
over its 64 tokens and the normalised coverage; cameras that do not see the target are skipped.

`InputTap` + `TargetHead` (training only): the action expert's final states (the input of SmolVLA's action_out_proj)
are mean-pooled over the chunk and regressed onto the offset from the TCP to the target's grasp point (in 0.1 m), so
the action expert itself has to read the target from the language model's states.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID = 8  # tokens per side per camera
BLOCK = 32  # pixels per token side in a 256 x 256 view


def coverage_blocks(target: np.ndarray) -> np.ndarray:
    """(n, 256, 256) bool target masks -> (n, 64) float16 fraction of each token block covered."""
    n, H, W = target.shape
    if H != GRID * BLOCK or W != GRID * BLOCK:
        raise ValueError(f"expected {GRID * BLOCK} x {GRID * BLOCK} masks, got {H} x {W}")
    return target.reshape(n, GRID, BLOCK, GRID, BLOCK).mean((2, 4)).reshape(n, GRID * GRID).astype(np.float16)


class StateTap:
    """Records the output of language-model layers `layers` (1-based) for the prefix stream while active."""

    def __init__(self, text_model: nn.Module, layers: list[int]):
        self.layers, self.active, self.states, self._mid = list(layers), False, {}, {}
        self.handles = []
        for L in self.layers:
            layer = text_model.layers[L - 1]
            self.handles.append(layer.post_attention_layernorm.register_forward_pre_hook(self._pre(L)))
            self.handles.append(layer.mlp.register_forward_hook(self._post(L)))

    def _pre(self, L):
        def hook(module, inputs):
            if self.active:
                self._mid[L] = inputs[0]
        return hook

    def _post(self, L):
        def hook(module, inputs, output):
            if self.active and L in self._mid:
                self.states[L] = output + self._mid.pop(L)  # residual-stream output of layer L
        return hook

    @contextmanager
    def capture(self):
        self.active, self.states, self._mid = True, {}, {}
        try:
            yield self.states
        finally:
            self.active, self._mid = False, {}


class GroundingHeads(nn.Module):
    def __init__(self, layers: list[int], d_model: int = 960, hidden: int = 256):
        super().__init__()
        self.layers = list(layers)
        self.heads = nn.ModuleDict({str(L): nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, hidden), nn.GELU(),
                                                         nn.Linear(hidden, 1)) for L in self.layers})

    def forward(self, states: dict, num_cameras: int) -> dict:
        """states: layer -> (B, P, d) prefix states. Returns layer -> (B, V, 64) token logits."""
        out = {}
        n = num_cameras * GRID * GRID
        for L in self.layers:
            h = states[L]
            if h.shape[1] < n:
                raise ValueError(f"prefix has {h.shape[1]} tokens, fewer than {n} image tokens")
            out[L] = self.heads[str(L)](h[:, :n].float()).view(h.shape[0], num_cameras, GRID * GRID)
        return out


class InputTap:
    """Records the input of `module` while active (forward pre-hook)."""

    def __init__(self, module: nn.Module):
        self.active, self.x = False, None
        self.handle = module.register_forward_pre_hook(self._hook)

    def _hook(self, module, inputs):
        if self.active:
            self.x = inputs[0]

    @contextmanager
    def capture(self):
        self.active, self.x = True, None
        try:
            yield self
        finally:
            self.active = False


class TargetHead(nn.Module):
    """(B, chunk, d) action-expert states -> (B, 3) offset from the TCP to the target's grasp point, in 0.1 m."""

    def __init__(self, d_model: int = 720, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, 3))

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.net(states.float().mean(1))


def grounding_loss(logits: dict, coverage: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """logits: layer -> (B, V, 64); coverage (B, V, 64) in [0, 1]. Mean cross-entropy over cameras that see the
    target (and layers), plus diagnostics: top-1 = the highest-scoring token is on the target."""
    cov = coverage.float()
    seen = cov.sum(-1) > 0
    target = cov / cov.sum(-1, keepdim=True).clamp(min=1e-6)
    losses, top1 = [], []
    for L, s in logits.items():
        ce = -(target * F.log_softmax(s.float(), -1)).sum(-1)
        losses.append(ce[seen].mean() if seen.any() else s.sum() * 0.0)
        hit = torch.gather(cov, -1, s.argmax(-1, keepdim=True)).squeeze(-1) > 0
        top1.append(hit[seen].float().mean() if seen.any() else torch.tensor(float("nan")))
    loss = torch.stack(losses).mean()
    return loss, dict(top1={L: float(t) for L, t in zip(logits, top1)}, seen=int(seen.sum()))
