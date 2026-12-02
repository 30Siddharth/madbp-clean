"""D4 augmentation: coordinate transform and image transform must describe the same motion (numpy only)."""

import numpy as np
import pytest

import importlib.util
import pathlib

# load d4.py by path: `madbp.data/__init__` imports torch/h5py, which this numpy-only test must not need
_spec = importlib.util.spec_from_file_location(
    "d4", pathlib.Path(__file__).resolve().parents[1] / "src" / "madbp" / "data" / "d4.py")
_d4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_d4)
d4_image_np, d4_xy = _d4.d4_image_np, _d4.d4_xy


def _pixel(x, y, size):
    col = int(round((x + 1) / 2 * size - 0.5))
    row = int(round((1 - y) / 2 * size - 0.5))
    return row, col


@pytest.mark.parametrize("g", range(8))
def test_image_and_coords_agree(g):
    size = 32
    rng = np.random.default_rng(g)
    for _ in range(20):
        x, y = rng.uniform(-0.9, 0.9, 2)
        img = np.zeros((size, size))
        r, c = _pixel(x, y, size)
        img[r, c] = 1.0
        out = d4_image_np(img, g)
        xn, yn = d4_xy(np.array([x, y]), g)
        r2, c2 = _pixel(xn, yn, size)
        assert out[r2, c2] == 1.0, (g, x, y)


def test_group_closure_and_distances():
    rng = np.random.default_rng(0)
    p = rng.normal(size=(5, 2))
    for g in range(8):
        q = d4_xy(p, g)
        d0 = np.linalg.norm(p[:, None] - p[None], axis=-1)
        d1 = np.linalg.norm(q[:, None] - q[None], axis=-1)
        assert np.allclose(d0, d1)
    # identity and 4 quarter turns return to the start
    assert np.allclose(d4_xy(d4_xy(d4_xy(d4_xy(p, 1), 1), 1), 1), p)
