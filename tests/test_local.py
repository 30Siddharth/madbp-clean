"""scalable-local additions (needs torch; skipped otherwise)."""

import pytest

torch = pytest.importorskip("torch")

from madbp.models.diffusion import LossWeights, MultiAgentDiffusionPlanner  # noqa: E402
from madbp.models.ego_context import EgoContextEncoder  # noqa: E402
from madbp.models.guidance import collision_push, plan_cost  # noqa: E402
from madbp.models.local_attention import LocalAxialPreprocessor, neighbour_mask  # noqa: E402


def _model(**kw):
    base = dict(max_agents=6, horizon=8, diffusion_steps=20, hid=32, arch="local", knn_k=2,
                schedule_type="cosine", max_noise_ratio=30.0)
    base.update(kw)
    return MultiAgentDiffusionPlanner(**base)


def _batch(B=2, N=6, n=4, H=8):
    g = torch.Generator().manual_seed(0)
    frames = torch.rand(B, 3, 32, 32, generator=g)
    starts = torch.rand(B, N, 2, generator=g) - 0.5
    goals = torch.rand(B, N, 2, generator=g) - 0.5
    trajs = starts.unsqueeze(2) + (goals - starts).unsqueeze(2) * torch.linspace(0, 1, H).reshape(1, 1, H, 1)
    active = torch.zeros(B, N, dtype=torch.bool)
    active[:, :n] = True
    return frames, starts, goals, trajs, active


def test_neighbour_mask_basics():
    pts = torch.tensor([[[0.0, 0], [1, 0], [3, 0], [10, 0]]])
    dist = torch.cdist(pts, pts)
    active = torch.tensor([[True, True, True, False]])
    m = neighbour_mask(dist, active, k=1)
    assert m.shape == (1, 4, 4)
    assert m[0].diag().all()
    assert m[0, 0, 1] and not m[0, 0, 2]  # agent 0: nearest other is agent 1
    assert not m[0, :3, 3].any()  # inactive agent is never a key
    assert neighbour_mask(dist, active, k=None)[0, 0, 2]  # k=None keeps every active agent


def test_local_preprocessor_is_count_invariant_and_permutation_equivariant():
    torch.manual_seed(0)
    T = 8
    pre = LocalAxialPreprocessor(feat_dim=32, num_heads=4, T=T, k=3, n_layers=2).eval()
    near = torch.rand(1, 4, T, 2) * 0.2
    far = torch.tensor([[[5.0, 5.0]], [[-5.0, 5.0]]]).reshape(1, 2, 1, 2).expand(1, 2, T, 2)
    x = torch.cat([near, far], dim=1)
    starts, goals = x[:, :, 0], x[:, :, -1] + 0.1
    a_small = torch.tensor([[True] * 4 + [False] * 2])
    a_big = torch.ones(1, 6, dtype=torch.bool)
    with torch.no_grad():
        o_small = pre(x, ~a_small, starts, goals)[:, :4]
        o_big = pre(x, ~a_big, starts, goals)[:, :4]
        # permutation equivariance of the slot order
        perm = torch.tensor([3, 1, 0, 2, 5, 4])
        o_perm = pre(x[:, perm], ~a_big[:, perm], starts[:, perm], goals[:, perm])
        o_ref = pre(x, ~a_big, starts, goals)
    assert torch.allclose(o_small, o_big, atol=1e-5), "adding far-away agents changed near agents' features"
    assert torch.allclose(o_perm, o_ref[:, perm], atol=1e-5)


def test_ego_context_shapes_and_patch_localisation():
    enc = EgoContextEncoder(hid=32, scene="both", patch_px=8, patch_half=0.15).eval()
    img = torch.zeros(1, 3, 32, 32)
    # bright block around world point (0.5, 0.25): column = (x+1)/2*32 = 24, row = (1-y)/2*32 = 12
    img[:, :, 10:15, 22:27] = 1.0
    centres = torch.tensor([[[0.5, 0.25], [-0.5, -0.5]]])
    patches = enc.crop_patches(img, centres)
    assert patches.shape == (2, 3, 8, 8)
    assert patches[0].mean() > 0.5 and patches[1].mean() < 0.05
    out = enc(img, centres, centres + 0.1, torch.ones(1, 2, dtype=torch.bool))
    assert out.shape == (1, 2, 32)


@pytest.mark.parametrize("arch,kw", [("local", {}), ("local", {"neighbor_source": "noisy", "k_noise_extra": 1}),
                                      ("paper", {})])
def test_train_step_and_sampling(arch, kw):
    m = _model(arch=arch, **kw)
    frames, starts, goals, trajs, active = _batch()
    out = m(frames, starts, goals, None, trajs, loss_weights=LossWeights(), active=active)
    assert torch.isfinite(out.total)
    out.total.backward()
    m.eval()
    x = m.sample(frames, starts, goals, active=active, steps=4)
    assert x.shape == (2, 6, 8, 2) and torch.isfinite(x).all()
    xg = m.sample(frames, starts, goals, active=active, steps=4, collision_guidance=0.5)
    assert torch.isfinite(xg).all()
    xb = m.sample_best_of_k(frames, starts, goals, active=active, k=3, steps=4)
    assert xb.shape == x.shape


def test_checkpoint_config_roundtrip():
    m = _model(scene_encoder="patch", patch_px=8, img_affine=(0.5, 0.0, -0.5, 0.0))
    m2 = MultiAgentDiffusionPlanner(**m.model_config())
    assert {k: v.shape for k, v in m.state_dict().items()} == {k: v.shape for k, v in m2.state_dict().items()}
    m2.load_state_dict(m.state_dict())


def test_guidance_reduces_violations_and_cost_ranks():
    x = torch.zeros(1, 2, 4, 2)
    x[0, 0, :, 0] = -0.02
    x[0, 1, :, 0] = 0.02  # 0.04 apart, d_pair = 0.1
    active = torch.ones(1, 2, dtype=torch.bool)
    pushed = x + collision_push(x, active, 0.1)
    d0 = (x[0, 0] - x[0, 1]).norm(dim=-1).min()
    d1 = (pushed[0, 0] - pushed[0, 1]).norm(dim=-1).min()
    assert d1 > d0 and d1 >= 0.1 - 1e-5
    far = x.clone()
    far[0, 1, :, 0] = 1.0
    assert plan_cost(far, active, 0.1)[0] < plan_cost(x, active, 0.1)[0]
