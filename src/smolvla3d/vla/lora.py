"""Low-rank adapters (LoRA) for SmolVLA's frozen language model (torch only).

`apply_lora` wraps the attention projections (q, k, v, o) of every layer of a module tree in `LoRALinear`:

    y = W x + b + (alpha / r) * B A x,    A (r x in) small random, B (out x r) zero

so at initialisation the model is unchanged and only A, B train. A policy is saved inside `unwrapped` (every adapter
swapped back to its base layer, so the checkpoint is an ordinary SmolVLA checkpoint) with the adapters next to it
(`adapter_state` -> lora.pt); `smolvla_policy.load_agent` re-applies them. Merging B A into SmolVLA's bf16 weights
instead would round the update and change the policy's output.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
LORA_FILE = "lora.pt"  # adapters saved next to a policy (scripts/train_smolvla.py --lora-rank)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.rank, self.scale = base, rank, alpha / rank
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=dev))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    @property
    def weight(self):  # callers read .weight.dtype (lerobot casts inputs to it)
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))


def apply_lora(module: nn.Module, rank: int, alpha: float | None = None, targets=TARGETS) -> list[str]:
    """Wrap every nn.Linear named in `targets` under `module`; returns the wrapped module paths."""
    alpha = float(rank if alpha is None else alpha)
    wrapped = []
    for path, parent in list(module.named_modules()):
        for name in targets:
            child = getattr(parent, name, None)
            if isinstance(child, nn.Linear):
                setattr(parent, name, LoRALinear(child, rank, alpha))
                wrapped.append(f"{path}.{name}")
    if not wrapped:
        raise ValueError(f"no {targets} linear layers found to wrap")
    return wrapped


def _adapters(module: nn.Module):
    for parent in module.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                yield parent, name, child


@contextmanager
def unwrapped(module: nn.Module):
    """Within the block every adapter is replaced by its base layer (the frozen weights); restored afterwards."""
    swaps = [(parent, name, child) for parent, name, child in _adapters(module)]
    for parent, name, child in swaps:
        setattr(parent, name, child.base)
    try:
        yield module
    finally:
        for parent, name, child in swaps:
            setattr(parent, name, child)


def adapter_state(module: nn.Module) -> dict:
    """Rank, alpha and every adapter's A / B, keyed by module path (to save next to a policy)."""
    state, rank, alpha = {}, None, None
    for path, m in module.named_modules():
        if isinstance(m, LoRALinear):
            state[f"{path}.A"], state[f"{path}.B"] = m.A.detach().cpu(), m.B.detach().cpu()
            rank, alpha = m.rank, m.scale * m.rank
    return dict(rank=rank, alpha=alpha, state=state)


def load_adapters(module: nn.Module, saved: dict) -> int:
    """apply_lora with the saved rank / alpha, then load the saved A / B. Returns the number of adapters."""
    apply_lora(module, saved["rank"], saved["alpha"])
    adapters = {path: m for path, m in module.named_modules() if isinstance(m, LoRALinear)}
    if {f"{p}.{w}" for p in adapters for w in "AB"} != set(saved["state"]):
        raise ValueError("saved adapters do not match this model's projections")
    with torch.no_grad():
        for path, m in adapters.items():
            m.A.copy_(saved["state"][f"{path}.A"])
            m.B.copy_(saved["state"][f"{path}.B"])
    return len(adapters)
