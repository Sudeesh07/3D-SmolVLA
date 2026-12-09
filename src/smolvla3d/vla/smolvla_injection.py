"""Thin SmolVLA wrapper for zero-init geometry injection (the only SmolVLA-specific code).

Verified against lerobot 0.6.1 (`policies/smolvla/smolvlm_with_expert.py`, 2026-11-02):
  * the action expert `vlm_with_expert.lm_expert` has one decoder layer per VLM layer
    (16, hidden 720 = 0.75 x 960); in `cross_attn` mode even layers run joint self-
    attention over prefix + action tokens, odd layers cross-attend to the VLM keys/values;
  * `SmolVLMWithExpertModel.forward` computes every layer by hand as
        h = o_proj(attn) + h;  out = mlp(post_attention_layernorm(h)) + h
    so a forward hook on `lm_expert.layers[i].mlp` receives the normalised action-token
    hidden state and its output is added to the residual stream -- exactly the
    `ResidualInjector` contract;
  * the expert only processes suffix (noisy action + time) tokens; during prefix KV-cache
    filling it is not called, so hooks fire once per expert layer per denoising step
    (10 steps at inference) and once per layer in the training forward.

Nothing in SmolVLA is modified or subclassed; removing the injector restores the stock
policy object.
"""

from smolvla3d.vla.injection import ResidualInjector, default_injection_layers


def expert_layers(policy):
    """The action-expert decoder layers of a lerobot SmolVLAPolicy."""
    return policy.model.vlm_with_expert.lm_expert.layers


def expert_hidden_size(policy) -> int:
    return int(policy.model.vlm_with_expert.lm_expert.config.hidden_size)


def attach_geometry_injection(policy, d_geo: int, layer_indices: list[int] | None = None, num_blocks: int = 4,
                              num_heads: int = 8, mlp_ratio: float = 2.0, device=None) -> ResidualInjector:
    """Hook zero-init injection blocks onto the MLPs of the chosen expert layers.

    The returned injector holds the only new parameters (float32). The caller decides what
    is trainable; `freeze_policy` freezes every SmolVLA parameter.
    """
    layers = expert_layers(policy)
    if layer_indices is None:
        layer_indices = default_injection_layers(len(layers), num_blocks)
    bad = [i for i in layer_indices if not 0 <= i < len(layers)]
    if bad:
        raise ValueError(f"layer indices {bad} out of range for {len(layers)} expert layers")
    d_model = expert_hidden_size(policy)
    injector = ResidualInjector([(layers[i].mlp, d_model) for i in layer_indices], d_geo=d_geo,
                                num_heads=num_heads, mlp_ratio=mlp_ratio)
    injector.layer_indices = list(layer_indices)
    if device is None:
        device = next(policy.parameters()).device
    return injector.to(device)


def freeze_policy(policy) -> int:
    """Set requires_grad=False on every policy parameter; returns how many were trainable before."""
    n = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    for p in policy.parameters():
        p.requires_grad_(False)
    return n
