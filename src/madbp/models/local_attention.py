"""Local, relative, count-agnostic agent interaction (the ``arch="local"`` pre-processor).

Why: the paper's pre-processor attends over *all* agents with absolute coordinates and a learned
agent-slot embedding. At deployment with more agents than in training, softmax runs over more keys
than it ever saw, and slot embeddings above the training size are untrained. This block instead

* feeds each agent **ego-centric** tokens (``x - start`` and ``goal - x``), so nothing depends on where
  the arena origin is or on which slot an agent occupies;
* lets each agent attend only to its ``k`` nearest neighbours (``k`` chosen <= ``n_train - 1`` so a
  query sees as many keys at deployment as it did in training);
* encodes **relative** neighbour geometry (offset and distance) both as an additive per-head attention
  bias and as an additive message term, so interaction depends on who is near, not who is where;
* never receives the team size.

Neighbour ranking distance comes from one of two sources (``neighbor_source``):

``"start"``  distance between the (clean, known) window start positions; constant over denoising.
``"noisy"``  minimum over time of the distance between the *current noisy* trajectories, recomputed at
             every denoising step (as in sparse-social-attention diffusion planners); pair it with
             ``k_noise_extra > 0`` to widen the neighbourhood at high noise, where the ranking is unreliable.

This is a hypothesis to be ablated against the paper's all-to-all block, not a proven improvement.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def neighbour_mask(
    dist: torch.Tensor, active: torch.Tensor, k: int | None, k_eff: torch.Tensor | None = None
) -> torch.Tensor:
    """Boolean ``[B, N, N]``: ``allowed[b, i, j]`` = agent ``i`` may attend to agent ``j``.

    ``dist`` is ``[B, N, N]`` (any symmetric distance); ``k`` the number of *other* agents kept
    (``None`` keeps every active agent); ``k_eff`` optionally overrides ``k`` per sample (``[B]`` long).
    The diagonal is always allowed so no row is ever fully masked.
    """
    B, N, _ = dist.shape
    eye = torch.eye(N, dtype=torch.bool, device=dist.device).unsqueeze(0)
    allowed = active.unsqueeze(1).expand(B, N, N) & active.unsqueeze(2).expand(B, N, N)
    if k is not None:
        d = dist.masked_fill(~active.unsqueeze(1).expand(B, N, N), float("inf"))
        d = d.masked_fill(eye, -1.0)  # self first
        sorted_d = d.sort(dim=-1).values  # [B,N,N]; index 0 = self, index m = m-th nearest other
        if k_eff is None:
            idx = torch.full((B,), int(k), dtype=torch.long, device=dist.device)
        else:
            idx = k_eff.to(torch.long)
        idx = idx.clamp(min=0, max=N - 1).reshape(B, 1, 1).expand(B, N, 1)
        thr = sorted_d.gather(-1, idx)  # [B,N,1]
        allowed = allowed & (d <= thr)
    return allowed | eye


class RelativeAgentAttention(nn.Module):
    """Multi-head attention over agents with relative-geometry bias/messages and a neighbour mask."""

    def __init__(self, dim: int, heads: int = 4, rel_dim: int = 32, use_rel: bool = True) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim {dim} must be divisible by heads {heads}")
        self.dim, self.heads, self.dh = dim, heads, dim // heads
        self.use_rel = use_rel
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)
        if use_rel:
            self.rel_mlp = nn.Sequential(nn.Linear(3, rel_dim), nn.SiLU(), nn.Linear(rel_dim, rel_dim), nn.SiLU())
            self.rel_bias = nn.Linear(rel_dim, heads)
            self.rel_val = nn.Linear(rel_dim, dim)

    def forward(self, h: torch.Tensor, pos: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        """``h`` ``[B,T,N,D]`` tokens; ``pos`` ``[B,T,N,2]`` positions; ``allowed`` ``[B,N,N]`` bool."""
        B, T, N, D = h.shape
        H, dh = self.heads, self.dh
        q = self.q(h).reshape(B, T, N, H, dh)
        k, v = self.kv(h).reshape(B, T, N, 2, H, dh).unbind(dim=3)
        logits = torch.einsum("btihd,btjhd->bthij", q, k) / math.sqrt(dh)

        vr = None
        if self.use_rel:
            rel = pos.unsqueeze(2) - pos.unsqueeze(3)  # [B,T,N(i),N(j),2] = p_j - p_i
            dist = rel.norm(dim=-1, keepdim=True)
            feat = self.rel_mlp(torch.cat([rel, dist], dim=-1))  # [B,T,N,N,rel_dim]
            logits = logits + self.rel_bias(feat).permute(0, 1, 4, 2, 3)  # [B,T,H,N,N]
            vr = self.rel_val(feat).reshape(B, T, N, N, H, dh)

        logits = logits.masked_fill(~allowed[:, None, None, :, :], -1e9)
        attn = torch.softmax(logits, dim=-1)
        out = torch.einsum("bthij,btjhd->btihd", attn, v)
        if vr is not None:
            out = out + torch.einsum("bthij,btijhd->btihd", attn, vr)
        return self.out(out.reshape(B, T, N, D))


class LocalAxialPreprocessor(nn.Module):
    """Drop-in replacement for :class:`~madbp.models.preprocessor.AxialPreprocessor` (``arch="local"``).

    ``forward(x, agent_mask, starts, goals, noise_level)`` returns ``[B, N, T, feat_dim]``.
    ``noise_level`` (``[B]`` in ``[0, 1]``, = ``1 - alpha_bar_t``) only matters when ``k_noise_extra > 0``.
    """

    def __init__(
        self,
        state_dim: int = 2,
        feat_dim: int = 128,
        num_heads: int = 4,
        T: int = 8,
        k: int | None = 3,
        k_noise_extra: int = 0,
        neighbor_source: str = "start",
        n_layers: int = 2,
        dropout: float = 0.1,
        use_rel: bool = True,
    ) -> None:
        super().__init__()
        if neighbor_source not in {"start", "noisy"}:
            raise ValueError(f"neighbor_source must be 'start' or 'noisy', got {neighbor_source!r}")
        self.T, self.k, self.k_noise_extra = T, k, int(k_noise_extra)
        self.neighbor_source = neighbor_source
        self.input_proj = nn.Linear(2 * state_dim, feat_dim)  # [x - start, goal - x]
        self.time_pos_emb = nn.Parameter(torch.randn(T, feat_dim) * 0.02)
        self.agent_attn = nn.ModuleList(RelativeAgentAttention(feat_dim, num_heads, use_rel=use_rel) for _ in range(n_layers))
        self.time_attn = nn.ModuleList(nn.MultiheadAttention(feat_dim, num_heads, batch_first=True) for _ in range(n_layers))
        self.norm1 = nn.ModuleList(nn.LayerNorm(feat_dim) for _ in range(n_layers))
        self.norm2 = nn.ModuleList(nn.LayerNorm(feat_dim) for _ in range(n_layers))
        self.mlp = nn.ModuleList(
            nn.Sequential(nn.Linear(feat_dim, feat_dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(feat_dim * 2, feat_dim))
            for _ in range(n_layers)
        )

    def _distance(self, x: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
        if self.neighbor_source == "start":
            return (starts.unsqueeze(2) - starts.unsqueeze(1)).norm(dim=-1)  # [B,N,N]
        diff = x.unsqueeze(2) - x.unsqueeze(1)  # [B,N,N,T,2]
        return diff.norm(dim=-1).min(dim=-1).values

    def forward(
        self,
        x: torch.Tensor,
        agent_mask: torch.Tensor,
        starts: torch.Tensor,
        goals: torch.Tensor,
        noise_level: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, N, T, _ = x.shape
        if T > self.T:
            raise ValueError(f"got horizon {T} but the block was built for {self.T}")
        active = ~agent_mask
        tok = torch.cat([x - starts.unsqueeze(2), goals.unsqueeze(2) - x], dim=-1)  # [B,N,T,4]
        h = self.input_proj(tok) + self.time_pos_emb[:T].unsqueeze(0).unsqueeze(0)

        k_eff = None
        if self.k is not None and self.k_noise_extra > 0 and noise_level is not None:
            k_eff = self.k + torch.round(self.k_noise_extra * noise_level.clamp(0, 1)).to(torch.long)
        allowed = neighbour_mask(self._distance(x, starts), active, self.k, k_eff)  # [B,N,N]
        pos = x.permute(0, 2, 1, 3)  # [B,T,N,2]

        for i in range(len(self.agent_attn)):
            ht = h.permute(0, 2, 1, 3)  # [B,T,N,D]
            ht = self.agent_attn[i](ht, pos, allowed)
            h = self.norm1[i](h + ht.permute(0, 2, 1, 3))
            flat = h.reshape(B * N, T, -1)
            t_out, _ = self.time_attn[i](flat, flat, flat)
            h = self.norm2[i](h + t_out.reshape(B, N, T, -1))
            h = h + self.mlp[i](h)
        return h
