"""Zero-initialised residual geometry injection (backbone-independent, torch only).

Design (docs/METHOD.md §6): geometry tokens are injected into chosen
layers of the policy's action expert, not into the VLM prefix. Each injection block
reads the action-token hidden state h (B, T, d_model) at its hook point and returns a
residual update

    delta = gate * W_zero( y + MLP(y) ),   y = W_o CrossAttn(q = LN(h), kv = LN(geo) ∪ null)

that the hook adds to the layer's output. W_zero (weight and bias) starts at exactly 0,
so at initialisation every block returns 0 and the wrapped policy reproduces the base
policy bit for bit (checked against the pretrained SmolVLA during development). Only
W_zero receives gradient at the first step; the other block parameters start learning
once it moves away from 0 (the usual ControlNet / LoRA-B behaviour).

Uncertainty-aware fusion, both optional and per token:
  * key_bias (B, G): additive attention logit bias. Use `log_confidence_bias` for
    inferred tokens (log of a calibrated confidence in (0, 1]; 0 for observed tokens),
    so an inferred token with confidence c gets c times the attention weight it would
    otherwise have (before renormalisation).
  * key_mask (B, G) bool: False = padding.
  * gate (B,): a per-sample scalar multiplying the update (e.g. GlobalConfidenceGate).
A learned null key/value is always attendable, so a sample without any valid geometry
token gets a finite (learned) update instead of NaNs, and the block can learn to ignore
the geometry.

Everything runs in float32 inside the block; the update is cast to the host dtype only
when it is added.
"""

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def log_confidence_bias(confidence: torch.Tensor, is_inferred: torch.Tensor, floor: float = 1e-4) -> torch.Tensor:
    """(B, G) attention bias: log(clamp(c, floor, 1)) for inferred tokens, 0 for observed ones."""
    bias = torch.log(confidence.clamp(min=floor, max=1.0))
    return torch.where(is_inferred.bool(), bias, torch.zeros_like(bias))


class GeometryCrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int, d_geo: int, num_heads: int = 8, d_attn: int | None = None,
                 mlp_ratio: float = 2.0):
        super().__init__()
        d_attn = d_attn or d_model
        if d_attn % num_heads:
            raise ValueError(f"d_attn={d_attn} not divisible by num_heads={num_heads}")
        self.d_model, self.d_geo, self.num_heads, self.d_attn = d_model, d_geo, num_heads, d_attn
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_geo)
        self.q = nn.Linear(d_model, d_attn)
        self.k = nn.Linear(d_geo, d_attn)
        self.v = nn.Linear(d_geo, d_attn)
        self.null_kv = nn.Parameter(torch.zeros(2, d_attn))  # learned "attend to nothing" key/value
        nn.init.normal_(self.null_kv, std=0.02)
        self.attn_out = nn.Linear(d_attn, d_model)
        hidden = int(round(mlp_ratio * d_model))
        self.mlp = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, d_model))
        self.zero_out = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.zero_out.weight)
        nn.init.zeros_(self.zero_out.bias)

    def forward(self, h: torch.Tensor, geo: torch.Tensor, key_bias: torch.Tensor | None = None,
                key_mask: torch.Tensor | None = None, gate: torch.Tensor | None = None) -> torch.Tensor:
        """h (B, T, d_model), geo (B, G, d_geo) -> delta (B, T, d_model), float32."""
        B, T, _ = h.shape
        if geo.shape[0] != B or geo.shape[-1] != self.d_geo:
            raise ValueError(f"geometry tokens {tuple(geo.shape)} do not match batch {B} / d_geo {self.d_geo}")
        G, H, dh = geo.shape[1], self.num_heads, self.d_attn // self.num_heads
        h32, g32 = h.float(), geo.float()
        q = self.q(self.norm_q(h32)).view(B, T, H, dh).transpose(1, 2)
        kv_in = self.norm_kv(g32)
        k = torch.cat([self.null_kv[0].expand(B, 1, -1), self.k(kv_in)], dim=1)
        v = torch.cat([self.null_kv[1].expand(B, 1, -1), self.v(kv_in)], dim=1)
        k = k.view(B, G + 1, H, dh).transpose(1, 2)
        v = v.view(B, G + 1, H, dh).transpose(1, 2)
        bias = torch.zeros(B, G + 1, device=h.device, dtype=torch.float32)
        if key_bias is not None:
            bias[:, 1:] = key_bias.float()
        if key_mask is not None:
            bias[:, 1:] = bias[:, 1:].masked_fill(~key_mask.bool(), float("-inf"))
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[:, None, None, :])
        y = self.attn_out(attn.transpose(1, 2).reshape(B, T, self.d_attn))
        delta = self.zero_out(y + self.mlp(y))
        if gate is not None:
            delta = delta * gate.float().view(B, 1, 1)
        return delta


class GlobalConfidenceGate(nn.Module):
    """Per-sample gate in (0, 1) from summary statistics of the geometry bundle:
    [mean confidence of inferred tokens, fraction of inferred tokens, fraction of valid tokens]."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, confidence: torch.Tensor, is_inferred: torch.Tensor, key_mask: torch.Tensor | None = None):
        valid = torch.ones_like(confidence, dtype=torch.bool) if key_mask is None else key_mask.bool()
        inf = is_inferred.bool() & valid
        n_valid = valid.float().sum(1).clamp(min=1)
        n_inf = inf.float().sum(1)
        mean_c = (confidence.float() * inf).sum(1) / n_inf.clamp(min=1)
        feats = torch.stack([torch.where(n_inf > 0, mean_c, torch.ones_like(mean_c)), n_inf / n_valid,
                             n_valid / max(confidence.shape[1], 1)], dim=-1)
        return torch.sigmoid(self.net(feats)).squeeze(-1)


@dataclass
class GeometryContext:
    tokens: torch.Tensor  # (B, G, d_geo)
    key_bias: torch.Tensor | None = None  # (B, G)
    key_mask: torch.Tensor | None = None  # (B, G) bool
    gate: torch.Tensor | None = None  # (B,)


class ResidualInjector(nn.Module):
    """Attach GeometryCrossAttentionBlocks to arbitrary modules via forward hooks.

    hook_points: list of (module, d_model). Each block reads the hooked module's first
    input as h and adds its update to the module's output, i.e. the hooked module must
    be residual-friendly: output = f(input) and the host adds the residual afterwards
    (SmolVLA: the expert layer's MLP, whose output is added to the post-attention
    residual stream). Geometry is supplied per forward call with `with injector.geometry(ctx):`.
    Outside such a context the hooks are inactive (the base policy runs unchanged), unless
    require_context=True, in which case a forward pass without geometry raises.
    """

    def __init__(self, hook_points: list[tuple[nn.Module, int]], d_geo: int, num_heads: int = 8,
                 d_attn: int | None = None, mlp_ratio: float = 2.0, require_context: bool = False):
        super().__init__()
        self.blocks = nn.ModuleList([GeometryCrossAttentionBlock(d, d_geo, num_heads, d_attn, mlp_ratio)
                                     for _, d in hook_points])
        self.require_context = require_context
        self._ctx: GeometryContext | None = None
        self._handles = []
        self.calls = 0  # hook invocations with geometry (for tests / diagnostics)
        self.enabled = [True] * len(hook_points)
        for i, (module, _) in enumerate(hook_points):
            self._handles.append(module.register_forward_hook(self._make_hook(i)))

    def _make_hook(self, i: int):
        def hook(module, inputs, output):
            ctx = self._ctx
            if ctx is None:
                if self.require_context:
                    raise RuntimeError("geometry injection active but no geometry context was set")
                return output
            if not self.enabled[i]:
                return output
            self.calls += 1
            h = inputs[0]
            delta = self.blocks[i](h, ctx.tokens, ctx.key_bias, ctx.key_mask, ctx.gate)
            return output + delta.to(output.dtype)
        return hook

    @contextmanager
    def geometry(self, ctx: GeometryContext):
        if self._ctx is not None:
            raise RuntimeError("geometry contexts cannot be nested")
        self._ctx = ctx
        try:
            yield self
        finally:
            self._ctx = None

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def zero_init_ok(self) -> bool:
        return all(torch.count_nonzero(b.zero_out.weight) == 0 and torch.count_nonzero(b.zero_out.bias) == 0
                   for b in self.blocks)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def default_injection_layers(num_layers: int, num_blocks: int = 4) -> list[int]:
    """Evenly spaced layer indices over the upper half of the stack, always including the last layer."""
    lo = num_layers // 2
    if not 1 <= num_blocks <= num_layers - lo:
        raise ValueError(f"need 1 <= num_blocks <= {num_layers - lo} (upper half of {num_layers} layers)")
    if num_blocks == 1:
        return [num_layers - 1]
    step = (num_layers - 1 - lo) / (num_blocks - 1)
    return [int(math.floor(lo + k * step + 0.5)) for k in range(num_blocks)]
