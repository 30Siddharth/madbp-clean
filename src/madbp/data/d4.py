"""Dihedral (D4) augmentation: the 8 rotations/reflections of the square arena.

Coordinates are normalised ``(x, y)`` with ``y`` pointing up; images follow the usual array layout
(row 0 on top), so pixel ``(row, col)`` shows the point ``x = 2*col/W - 1``, ``y = 1 - 2*row/H``.
Element ``g`` in ``0..7`` is ``flip`` (mirror ``x``) if ``g >= 4``, then ``k = g % 4`` counter-clockwise
quarter turns. The coordinate and image versions below are tested to agree (``tests/test_d4.py``).

Only valid when the dataset's normalised square is also the image's field of view (see
``EgoContextEncoder``) and the arena is roughly isotropic and centred; the trainer warns otherwise.
"""

from __future__ import annotations

import numpy as np


def _copy(a):
    return a.copy() if isinstance(a, np.ndarray) else a.clone()


def d4_xy(xy, g: int):
    """Apply group element ``g`` to coordinates ``[..., 2]`` (numpy or torch)."""
    k, flip = g % 4, g >= 4
    out = _copy(xy)
    if flip:
        out[..., 0] = -out[..., 0]
    for _ in range(k):
        x, y = _copy(out[..., 0]), _copy(out[..., 1])
        out[..., 0], out[..., 1] = -y, x
    return out


def d4_image_np(img: np.ndarray, g: int) -> np.ndarray:
    """Apply ``g`` to an ``[H, W, ...]`` numpy image."""
    k, flip = g % 4, g >= 4
    if flip:
        img = img[:, ::-1]
    return np.ascontiguousarray(np.rot90(img, k, axes=(0, 1)))


def d4_image_torch(img, g: int):
    """Apply ``g`` to a ``[..., H, W]`` torch tensor (same convention as :func:`d4_image_np`)."""
    import torch

    k, flip = g % 4, g >= 4
    if flip:
        img = img.flip(-1)
    return torch.rot90(img, k, dims=(-2, -1))


def augment_batch(b, generator=None):
    """Random D4 element per sample for a :class:`madbp.data.dataset.Batch`; returns a new Batch."""
    import torch

    B = b.frames.shape[0]
    if b.frames.shape[-1] != b.frames.shape[-2]:
        raise ValueError("D4 augmentation needs square scenario images")
    gidx = torch.randint(0, 8, (B,), generator=generator).to(b.frames.device)
    frames, starts, goals = b.frames.clone(), b.starts.clone(), b.goals.clone()
    trajs, obstacles = b.trajs.clone(), b.obstacles.clone()
    for g in range(1, 8):
        sel = (gidx == g).nonzero(as_tuple=True)[0]
        if sel.numel() == 0:
            continue
        frames[sel] = d4_image_torch(frames[sel], g)
        starts[sel] = d4_xy(starts[sel], g)
        goals[sel] = d4_xy(goals[sel], g)
        trajs[sel] = d4_xy(trajs[sel], g)
        if obstacles.shape[1] > 0:
            obstacles[sel] = d4_xy(obstacles[sel], g)
    return b._replace(frames=frames, starts=starts, goals=goals, trajs=trajs, obstacles=obstacles)
