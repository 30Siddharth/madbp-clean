"""Test-time helpers: analytic collision guidance and plan scoring for best-of-K sampling.

Both work on normalised coordinates and need no autograd, so they are cheap and MPS-friendly.
They are **inference-time add-ons** (off by default): they change how a trained model is *used*,
and must be reported separately from the learned model.
"""

from __future__ import annotations

import torch


def collision_push(
    x: torch.Tensor,
    active: torch.Tensor,
    d_pair: float,
    obstacles: torch.Tensor | None = None,
    obstacle_mask: torch.Tensor | None = None,
    d_obs: float = 0.0,
) -> torch.Tensor:
    """Displacement ``[B,N,H,2]`` that separates violating pairs/obstacles at every timestep.

    Each member of a violating pair moves half of the shortfall ``d_pair - dist`` along the line
    joining them; an obstacle contact is resolved fully by the agent (obstacles are static).
    """
    B, N, H, _ = x.shape
    diff = x.unsqueeze(2) - x.unsqueeze(1)  # [B,N,N,H,2] = x_i - x_j
    dist = diff.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    eye = torch.eye(N, dtype=torch.bool, device=x.device).reshape(1, N, N)
    valid = (active.unsqueeze(2) & active.unsqueeze(1) & ~eye).reshape(B, N, N, 1, 1)
    viol = (d_pair - dist).clamp(min=0.0) * valid
    push = 0.5 * (viol * diff / dist).sum(dim=2)
    if obstacles is not None and obstacles.shape[1] > 0 and d_obs > 0.0:
        o = obstacles.reshape(B, 1, -1, 1, 2)
        od = x.unsqueeze(2) - o  # [B,N,M,H,2]
        odist = od.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        m = torch.ones(B, 1, o.shape[2], 1, 1, device=x.device) if obstacle_mask is None else obstacle_mask.reshape(B, 1, -1, 1, 1).float()
        oviol = (d_obs - odist).clamp(min=0.0) * m
        push = push + (oviol * od / odist).sum(dim=2)
    return push * active.reshape(B, N, 1, 1)


def plan_cost(
    x: torch.Tensor,
    active: torch.Tensor,
    d_pair: float,
    obstacles: torch.Tensor | None = None,
    obstacle_mask: torch.Tensor | None = None,
    d_obs: float = 0.0,
    w_coll: float = 100.0,
    w_obs: float = 100.0,
    w_jerk: float = 1.0,
    w_len: float = 0.1,
) -> torch.Tensor:
    """Scalar cost per sample ``[B]`` (lower is better) for ranking candidate plans ``[B,N,H,2]``."""
    B, N, H, _ = x.shape
    n_act = active.sum(dim=1).clamp(min=1).to(x.dtype)
    diff = x.unsqueeze(2) - x.unsqueeze(1)
    dist = diff.norm(dim=-1)  # [B,N,N,H]
    eye = torch.eye(N, dtype=torch.bool, device=x.device).reshape(1, N, N)
    valid = (active.unsqueeze(2) & active.unsqueeze(1) & ~eye).unsqueeze(-1)
    coll = ((d_pair - dist).clamp(min=0.0) ** 2 * valid).sum(dim=(1, 2, 3)) / 2.0
    cost = w_coll * coll / n_act

    if obstacles is not None and obstacles.shape[1] > 0 and d_obs > 0.0:
        o = obstacles.reshape(B, 1, -1, 1, 2)
        od = (x.unsqueeze(2) - o).norm(dim=-1)  # [B,N,M,H]
        m = torch.ones(B, 1, o.shape[2], 1, device=x.device) if obstacle_mask is None else obstacle_mask.reshape(B, 1, -1, 1).float()
        ov = ((d_obs - od).clamp(min=0.0) ** 2 * m * active.reshape(B, N, 1, 1)).sum(dim=(1, 2, 3))
        cost = cost + w_obs * ov / n_act

    if H >= 3:
        acc = x[:, :, 2:] - 2 * x[:, :, 1:-1] + x[:, :, :-2]
        jerk = (acc.pow(2).sum(-1).mean(-1) * active).sum(dim=1) / n_act
        cost = cost + w_jerk * jerk
    length = ((x[:, :, 1:] - x[:, :, :-1]).norm(dim=-1).sum(-1) * active).sum(dim=1) / n_act
    return cost + w_len * length
