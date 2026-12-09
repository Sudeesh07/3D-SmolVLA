"""Completion and uncertainty losses (docs/METHOD.md §3.3-3.4). All in network units.

  L_cd     Chamfer-L1 between p_obs ∪ p_inf and the true surface samples
           (mean of both directions; Euclidean, not squared)
  L_hidden completeness of the hidden part of the true surface by the *inferred* points
           only, so the model cannot win by copying visible points
  L_nll    d_i / sigma_i + log sigma_i with d_i = distance from inferred point i to the
           true surface samples, detached: the NLL trains sigma only and never pulls
           points towards the surface with a sigma-dependent weight
"""

import torch


def nearest_distance(a: torch.Tensor, b: torch.Tensor, b_mask: torch.Tensor | None = None) -> torch.Tensor:
    """(B, Na, 3), (B, Nb, 3) -> (B, Na) distance from each point of a to its nearest valid point of b."""
    d = torch.cdist(a, b)
    if b_mask is not None:
        d = d.masked_fill(~b_mask[:, None, :], float("inf"))
    return d.min(dim=-1).values


def completion_losses(obs, obs_mask, p_inf, gt, hidden, sigma=None, w_hidden: float = 1.0,
                      w_nll: float = 0.1) -> dict:
    B, M = p_inf.shape[:2]
    union = torch.cat([obs, p_inf], dim=1)
    union_mask = torch.cat([obs_mask, torch.ones(B, M, dtype=torch.bool, device=obs.device)], dim=1)
    d_gt_union = nearest_distance(gt, union, union_mask)  # completeness
    d_inf_gt = nearest_distance(p_inf, gt)  # accuracy of inferred points
    cd = 0.5 * (d_gt_union.mean(dim=1) + d_inf_gt.mean(dim=1))

    d_gt_inf = nearest_distance(gt, p_inf)
    hf = hidden.float()
    hidden_err = (d_gt_inf * hf).sum(dim=1) / hf.sum(dim=1).clamp(min=1.0)

    out = dict(cd=cd.mean(), hidden=hidden_err.mean(), d_inf_gt=d_inf_gt.detach())
    total = out["cd"] + w_hidden * out["hidden"]
    if sigma is not None:
        nll = d_inf_gt.detach() / sigma + torch.log(sigma)
        out["nll"] = nll.mean()
        total = total + w_nll * out["nll"]
    out["total"] = total
    return out
