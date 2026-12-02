"""Per-agent, ego-centric context encoder (``arch="local"``).

The paper's encoder produces ONE context vector per scene from (global image, mean-pooled poses,
agent count). Everything in it can change when the team gets larger. This encoder instead returns one
vector **per agent** (``[B, N, hid]``) that depends only on that agent's own situation:

* the goal offset ``goal - start`` (and its length / direction),
* optionally a local **patch** of the scenario image centred on the agent (obstacles around *it*),
* optionally the global scene image feature (shared, identical for every agent),

and never on the number of agents. ``scene="none" | "global" | "patch" | "both"`` selects the image
inputs. The patch needs to know how the image maps to normalised coordinates:
``u = sx * x + ox`` (column, in ``[-1, 1]``) and ``v = sy * y + oy`` (row, ``[-1, 1]``, top = -1);
the default ``[1, 0, -1, 0]`` assumes the image spans the normalised square with ``y`` pointing up.
Set it from your dataset (see ``img_world_bound`` in the training config) if the images do not.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class EgoContextEncoder(nn.Module):
    def __init__(
        self,
        img_ch: int = 3,
        pose_dim: int = 2,
        hid: int = 128,
        scene: str = "both",
        patch_px: int = 16,
        patch_half: float = 0.4,
        img_affine: tuple[float, float, float, float] | None = None,
    ) -> None:
        super().__init__()
        if scene not in {"none", "global", "patch", "both"}:
            raise ValueError(f"scene must be none|global|patch|both, got {scene!r}")
        self.scene, self.patch_px, self.patch_half = scene, patch_px, float(patch_half)
        self.hid = hid
        aff = img_affine if img_affine is not None else (1.0, 0.0, -1.0, 0.0)
        self.register_buffer("img_affine", torch.tensor(aff, dtype=torch.float32), persistent=True)

        self.goal_mlp = nn.Sequential(nn.Linear(pose_dim + 3, hid), nn.SiLU(), nn.Linear(hid, hid))
        if scene in {"global", "both"}:
            self.img_enc = nn.Sequential(
                nn.Conv2d(img_ch, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, hid),
            )
        if scene in {"patch", "both"}:
            self.patch_enc = nn.Sequential(
                nn.Conv2d(img_ch, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.SiLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
                nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, hid),
            )
        self.mix = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, hid))
        self.norm = nn.LayerNorm(hid)

    def crop_patches(self, img: torch.Tensor, centres: torch.Tensor) -> torch.Tensor:
        """Local crops ``[B*N, C, p, p]`` around normalised ``centres`` ``[B, N, 2]`` (world-aligned, y up)."""
        B, N, _ = centres.shape
        p = self.patch_px
        sx, ox, sy, oy = (self.img_affine[i] for i in range(4))
        gx = torch.linspace(-1.0, 1.0, p, device=img.device, dtype=img.dtype)
        gy = torch.linspace(1.0, -1.0, p, device=img.device, dtype=img.dtype)  # top row = +y
        u = (sx * centres[..., 0] + ox).unsqueeze(-1).unsqueeze(-1) + sx * self.patch_half * gx.view(1, 1, 1, p)
        v = (sy * centres[..., 1] + oy).unsqueeze(-1).unsqueeze(-1) + sy * self.patch_half * gy.view(1, 1, p, 1)
        u = u.expand(B, N, p, p)
        v = v.expand(B, N, p, p)
        grid = torch.stack([u, v], dim=-1).reshape(B, N * p, p, 2)  # stack agents along the row axis
        out = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)  # [B,C,N*p,p]
        C = out.shape[1]
        return out.reshape(B, C, N, p, p).permute(0, 2, 1, 3, 4).reshape(B * N, C, p, p)

    def forward(self, img: torch.Tensor, start: torch.Tensor, goal: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        """``img`` ``[B,C,H,W]``; ``start``/``goal`` ``[B,N,2]``; returns ``[B,N,hid]``."""
        B, N, _ = start.shape
        off = goal - start
        dist = off.norm(dim=-1, keepdim=True)
        direction = off / dist.clamp(min=1e-6)
        h = self.goal_mlp(torch.cat([off, dist, direction], dim=-1))  # [B,N,hid]
        if self.scene in {"global", "both"}:
            h = h + self.img_enc(img).unsqueeze(1)
        if self.scene in {"patch", "both"}:
            patches = self.crop_patches(img, start)
            h = h + self.patch_enc(patches).reshape(B, N, -1)
        return self.norm(h + self.mix(h))
