"""Time one training iteration on THIS machine and extrapolate the cost of a full run.

Needs no dataset (synthetic batch). Run it before committing to a long training run:

    python scripts/benchmark_train.py --device mps --hid 64 128 --batch-size 8 16 --agents 4
    python scripts/benchmark_train.py --config configs/madbp_mac.yaml --episodes 800 --epochs 300

One "iteration" = forward + backward + optimiser step on one moving window of a batch
(exactly what the trainer does per window).
"""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402

from madbp.models.diffusion import LossWeights, MultiAgentDiffusionPlanner  # noqa: E402
from madbp.utils.device import get_device  # noqa: E402


def sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def bench(dev, hid, batch, agents, horizon, steps, img, iters, warmup=3, schedule="cosine", **model_kw):
    m = MultiAgentDiffusionPlanner(max_agents=10, horizon=horizon, hid=hid, diffusion_steps=steps,
                                   schedule_type=schedule, max_noise_ratio=30.0, **model_kw).to(dev)
    n_params = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    B, N = batch, 10
    frames = torch.rand(B, 3, img, img, device=dev)
    starts = torch.rand(B, N, 2, device=dev) * 2 - 1
    goals = torch.rand(B, N, 2, device=dev) * 2 - 1
    trajs = torch.rand(B, N, horizon, 2, device=dev) * 2 - 1
    active = torch.zeros(B, N, dtype=torch.bool, device=dev)
    active[:, :agents] = True
    times = []
    for i in range(warmup + iters):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = m(frames, starts, goals, None, trajs, loss_weights=LossWeights(), active=active)
        out.total.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sync(dev)
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    return n_params, sum(times) / len(times)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--hid", type=int, nargs="+", default=[64, 128])
    p.add_argument("--batch-size", type=int, nargs="+", default=[8, 16])
    p.add_argument("--agents", type=int, default=4)
    p.add_argument("--horizon", type=int, default=8)
    p.add_argument("--diffusion-steps", type=int, default=150)
    p.add_argument("--img", type=int, default=64, help="scenario image side (match your dataset frames)")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--episodes", type=int, default=800, help="training episodes in your dataset")
    p.add_argument("--windows", type=float, default=5, help="windows per batch (T_full // H, or windows_per_batch)")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--arch", choices=["paper", "local"], default="paper", help="model variant to time")
    p.add_argument("--config", default=None, help="read hid/batch/epochs/windows from a train YAML")
    a = p.parse_args()
    a.model_kw = {"arch": a.arch}
    if a.config:
        import yaml

        cfg = yaml.safe_load(open(a.config))
        a.hid, a.batch_size = [cfg.get("hid", 128)], [cfg.get("batch_size", 16)]
        a.epochs = cfg.get("epochs", a.epochs)
        a.horizon = cfg.get("horizon", a.horizon)
        a.diffusion_steps = cfg.get("diffusion_steps", a.diffusion_steps)
        a.arch = cfg.get("arch", a.arch)
        a.model_kw = {k: cfg[k] for k in ("arch", "knn_k", "neighbor_source", "k_noise_extra", "n_attn_layers",
                                          "scene_encoder", "patch_px", "patch_half", "agent_pos") if k in cfg}
        if cfg.get("windows_per_batch"):
            a.windows = cfg["windows_per_batch"]

    dev = get_device(a.device)
    print(f"device={dev}  torch={torch.__version__}  arch={a.model_kw.get('arch')}  agents={a.agents}  img={a.img}px")
    print(f"{'hid':>4} {'batch':>5} {'params(M)':>10} {'s/iter':>8} {'s/epoch':>9} {'hours for run':>14}")
    for hid in a.hid:
        for bs in a.batch_size:
            try:
                n, t = bench(dev, hid, bs, a.agents, a.horizon, a.diffusion_steps, a.img, a.iters, **a.model_kw)
            except RuntimeError as e:  # e.g. out of memory
                print(f"{hid:>4} {bs:>5}  failed: {str(e)[:70]}")
                continue
            batches = a.episodes / bs
            epoch_s = t * a.windows * batches
            print(f"{hid:>4} {bs:>5} {n / 1e6:>10.1f} {t:>8.3f} {epoch_s:>9.0f} {epoch_s * a.epochs / 3600:>14.1f}")
    print("\nhours = s/iter * windows/batch * (episodes/batch_size) * epochs. "
          "Pick the largest setting that fits your time budget; use --max-minutes + --resume to split a run.")


if __name__ == "__main__":
    main()
