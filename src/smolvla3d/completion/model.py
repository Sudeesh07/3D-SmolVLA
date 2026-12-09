"""Generic target completion with a heteroscedastic uncertainty head (single-stream PointNet baseline).

Architecture (PCN-style; Yuan et al. 2018, coarse stage only):
  encoder  two-stage PointNet over observed target points with a masked max-pool
  decoder  MLP(global feature) -> M inferred points (network frame, see completion.data)
  sigma    per inferred point: MLP([global feature, point, distance to nearest observed
           point]) -> softplus + sigma_min, the expected distance (network units) from that
           point to the true surface

Invariants:
  * the model only *adds* points; observed points are never moved or returned modified
  * sigma indexes inferred points only
  * with detach_sigma=True (default) the uncertainty head receives detached inputs, so the
    geometry is trained identically with and without it (so the uncertainty head never changes the geometry)

MC-dropout baseline: with dropout > 0 the decoder has a Dropout layer after each hidden
ReLU. `mc_dropout_predict` keeps the deterministic prediction (dropout off) as the
inferred points and uses the spread of K stochastic passes per output slot as an
alternative uncertainty signal. dropout = 0 (default) builds exactly the original
decoder, so existing checkpoints load unchanged.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from smolvla3d.completion.data import IN_DIM


def _mlp1d(dims):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Conv1d(dims[i], dims[i + 1], 1))
        if i < len(dims) - 2:
            layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def masked_max(features: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """(B, C, N) features, (B, N) bool mask -> (B, C) max over valid points."""
    if mask is not None:
        features = features.masked_fill(~mask[:, None, :], float("-inf"))
    return features.max(dim=-1).values


class CompletionNet(nn.Module):
    def __init__(self, in_dim: int = IN_DIM, num_inferred: int = 1024, global_dim: int = 1024,
                 predict_sigma: bool = True, detach_sigma: bool = True, sigma_min: float = 1e-3,
                 dropout: float = 0.0):
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.num_inferred, self.predict_sigma, self.detach_sigma, self.sigma_min = (
            num_inferred, predict_sigma, detach_sigma, sigma_min)
        self.dropout = dropout
        self.enc1 = _mlp1d([in_dim, 128, 256])
        self.enc2 = _mlp1d([512, 512, global_dim])
        hidden = [nn.Linear(global_dim, 1024), nn.ReLU(inplace=True)]
        if dropout > 0:
            hidden.append(nn.Dropout(dropout))
        hidden += [nn.Linear(1024, 1024), nn.ReLU(inplace=True)]
        if dropout > 0:
            hidden.append(nn.Dropout(dropout))
        self.decoder = nn.Sequential(*hidden, nn.Linear(1024, num_inferred * 3))
        if predict_sigma:
            self.sigma_head = nn.Sequential(
                nn.Linear(global_dim + 4, 256), nn.ReLU(inplace=True),
                nn.Linear(256, 128), nn.ReLU(inplace=True),
                nn.Linear(128, 1),
            )

    def encode(self, feats: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = feats.transpose(1, 2)  # (B, C, N)
        f = self.enc1(x)
        g = masked_max(f, mask)
        f2 = self.enc2(torch.cat([f, g[:, :, None].expand_as(f)], dim=1))
        return masked_max(f2, mask)

    def forward(self, feats: torch.Tensor, obs: torch.Tensor, obs_mask: torch.Tensor | None = None) -> dict:
        """feats (B, N, IN_DIM), obs (B, N, 3) observed points (network frame), obs_mask (B, N).

        Returns p_inf (B, M, 3) and, if enabled, sigma (B, M) in network units.
        """
        g = self.encode(feats, obs_mask)
        p_inf = self.decoder(g).view(-1, self.num_inferred, 3)
        out = dict(p_inf=p_inf)
        if self.predict_sigma:
            d_obs = torch.cdist(p_inf, obs)
            if obs_mask is not None:
                d_obs = d_obs.masked_fill(~obs_mask[:, None, :], float("inf"))
            d_obs = d_obs.min(dim=-1).values
            inputs = [g[:, None, :].expand(-1, self.num_inferred, -1), p_inf, d_obs[..., None]]
            if self.detach_sigma:
                inputs = [t.detach() for t in inputs]
            out["sigma"] = F.softplus(self.sigma_head(torch.cat(inputs, dim=-1)).squeeze(-1)) + self.sigma_min
            out["dist_to_obs"] = d_obs.detach()
        return out


@torch.no_grad()
def mc_dropout_predict(model: CompletionNet, feats: torch.Tensor, obs: torch.Tensor,
                       obs_mask: torch.Tensor | None = None, num_samples: int = 8, seed: int = 0) -> dict:
    """Deterministic prediction plus MC-dropout spread (network units).

    Returns the dropout-off output dict (p_inf, sigma, dist_to_obs as in forward) plus
      mc_sigma  (B, M)  mean over K passes of |p_k,i - mean_k p_k,i| for each output slot i
      mc_bias   (B, M)  |mean_k p_k,i - p_det,i|
    The MLP decoder gives every output slot a fixed identity, so per-slot spread is defined.
    Only Dropout modules are switched to train mode; the model's mode is restored after.
    """
    if model.dropout <= 0:
        raise ValueError("model has no dropout layers (dropout=0); MC-dropout needs a model trained with dropout")
    if num_samples < 2:
        raise ValueError("num_samples must be >= 2")
    was_training = model.training
    model.eval()
    out = model(feats, obs, obs_mask)
    drops = [m for m in model.modules() if isinstance(m, nn.Dropout)]
    gen_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if feats.is_cuda else None
    try:
        torch.manual_seed(seed)
        for m in drops:
            m.train()
        g = model.encode(feats, obs_mask)
        samples = torch.stack([model.decoder(g).view(-1, model.num_inferred, 3) for _ in range(num_samples)])
    finally:
        for m in drops:
            m.eval()
        torch.random.set_rng_state(gen_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        model.train(was_training)
    mean = samples.mean(dim=0)
    out["mc_sigma"] = (samples - mean).norm(dim=-1).mean(dim=0)
    out["mc_bias"] = (mean - out["p_inf"]).norm(dim=-1)
    return out
