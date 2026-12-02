"""Moving-window training loop for MA-DBP (paper Sec. III-D).

    for epoch in range(epochs):
        n_active = curriculum(epoch)                  # agent count actually injected
        loader   = build_loader(active_agents=n_active, shuffle_slots=True)
        for batch in loader:
            for window in moving_windows(batch.trajs):  # length-H windows
                loss = model(frames, cur_pos, sub_goal, ..., window, weights)
                loss.total.backward(); opt.step()
                cur_pos = expert position at the end of the window

Sub-goals: the paper does not define the sub-goal of a non-final window.
``subgoal_mode="expert"`` (default) uses the expert (MAPPO) position at the end
of the window, i.e. a goal the demonstrator really reached; the last window uses
the true goal. ``"linear"`` reproduces the original straight-line interpolation.
At execution time the closed-loop executor uses a straight-line sub-goal whose
distance is capped by the mean window displacement stored in the checkpoint.
"""

from __future__ import annotations

import argparse
import copy
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # must precede the torch import (Apple MPS)
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from madbp.data.d4 import augment_batch
from madbp.data.dataset import NormalizedTrajectoryDataset, make_collate
from madbp.models.diffusion import LossWeights, MultiAgentDiffusionPlanner
from madbp.utils.device import get_device
from madbp.training.curriculum import (
    constant_curriculum,
    linear_stage_curriculum,
    sigmoid_curriculum,
)

LOSS_KEYS = ("total", "denoising", "boundary", "temporal", "velocity", "collision", "goal")


@dataclass
class TrainConfig:
    h5_path: str
    out_dir: str = "checkpoints"
    run_name: str = "madbp"
    max_agents: int = 10
    horizon: int = 8
    hid: int = 128  # model width; 64 is ~4x cheaper (use it on a Mac)
    diffusion_steps: int = 150
    schedule: str = "linear"
    max_noise_ratio: float = 3.0  # cosine schedule: terminal noise-to-signal cap (use >=30 for ~pure noise)
    aux_alpha_min: float = 0.1  # aux losses only where alpha_bar_t >= this (x0_hat is meaningless at ~pure noise)
    cfg_dropout_prob: float = 0.0
    min_snr_gamma: float | None = None  # off by default (not in the paper)
    epochs: int = 2000
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    num_workers: int = 4
    save_every: int = 200
    device: str = "auto"  # "auto" -> cuda, else mps (Apple silicon), else cpu
    # curriculum: "linear_stage" | "sigmoid" | "none"
    curriculum: str = "linear_stage"
    use_curriculum: bool = True  # kept for backwards compatibility; False == "none"
    n_train_max: int = 4
    stage_epochs: int | None = None
    shuffle_slots: bool = True
    # safety distances in WORLD units (converted to normalised units at runtime)
    d_min_world: float = 0.1
    d_obs_world: float = 0.1
    subgoal_mode: str = "expert"  # "expert" | "linear"
    # what the model is conditioned on as "goal": the window sub-goal (pinned end point, paper
    # Algorithm 2) or the FINAL goal with a free window end point (boundary loss then targets the
    # expert window end). Pair "final" with `pin_goal: false` at sampling.
    condition_on: str = "subgoal"  # "subgoal" | "final"
    # cost / robustness knobs for small machines
    windows_per_batch: int | None = None  # random subset of windows per batch (None = all)
    ema_decay: float | None = 0.999  # EMA of weights used for sampling (None = off)
    val_every: int = 10  # validation loss every N epochs (0 = off)
    val_batches: int = 20
    log_every: int = 1
    max_minutes: float | None = None  # stop gracefully (and save) after this wall-clock budget
    resume: str | None = None  # path to a *_last.pth / epoch checkpoint
    # ---- scalable-local additions (all default to the paper behaviour) ----
    arch: str = "paper"  # "paper" | "local" (kNN relative attention + per-agent ego context)
    knn_k: int | None = 3  # local: neighbours per agent; keep <= n_train_max - 1
    neighbor_source: str = "start"  # local: "start" | "noisy"
    k_noise_extra: int = 0  # local: extra neighbours at the noisiest steps
    n_attn_layers: int = 2
    scene_encoder: str = "both"  # local: none | global | patch | both
    patch_px: int = 16
    patch_half: float = 0.4  # patch half-width in normalised units
    img_world_bound: float | None = None  # world half-extent shown by the image (None: image == normalised square)
    agent_pos: str = "learned"  # paper arch: "learned" | "none" (drop the slot embedding)
    n_sampler: str = "curriculum"  # "curriculum" | "uniform" (random team size in [n_min, n_train_max] per episode)
    n_min: int = 1
    augment_d4: bool = False  # random rotation/reflection (needs images == normalised square, isotropic arena)
    loss_weights: LossWeights = field(default_factory=LossWeights)

    @classmethod
    def from_yaml(cls, path: str) -> TrainConfig:
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}
        lw = cfg.pop("loss_weights", {}) or {}
        cfg["loss_weights"] = LossWeights(**lw)
        known = set(cls.__dataclass_fields__)
        unknown = set(cfg) - known
        if unknown:
            print(f"[TrainConfig] ignoring unknown keys: {sorted(unknown)}")
            cfg = {k: v for k, v in cfg.items() if k in known}
        return cls(**cfg)


class Trainer:
    """Moving-window trainer with explicit curriculum injection, EMA, resume and a time budget."""

    def __init__(self, cfg: TrainConfig) -> None:
        self.cfg = cfg
        self.device = get_device(cfg.device)
        Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(os.path.join("runs", cfg.run_name))
        except Exception:  # tensorboard optional
            self.writer = None

        self.train_ds = NormalizedTrajectoryDataset(cfg.h5_path, split="train", max_agents=cfg.max_agents)
        self.test_ds = NormalizedTrajectoryDataset(cfg.h5_path, split="test", max_agents=cfg.max_agents)

        self.model = MultiAgentDiffusionPlanner(
            max_agents=cfg.max_agents,
            horizon=cfg.horizon,
            state_dim=2,
            img_ch=3,
            hid=cfg.hid,
            diffusion_steps=cfg.diffusion_steps,
            schedule_type=cfg.schedule,
            max_noise_ratio=cfg.max_noise_ratio,
            aux_alpha_min=cfg.aux_alpha_min,
            cfg_dropout_prob=cfg.cfg_dropout_prob,
            min_snr_gamma=cfg.min_snr_gamma,
            d_min=self.train_ds.norm_distance(cfg.d_min_world),
            d_obs=self.train_ds.norm_distance(cfg.d_obs_world),
            agent_pos=cfg.agent_pos,
            arch=cfg.arch,
            knn_k=cfg.knn_k,
            neighbor_source=cfg.neighbor_source,
            k_noise_extra=cfg.k_noise_extra,
            n_attn_layers=cfg.n_attn_layers,
            scene_encoder=cfg.scene_encoder,
            patch_px=cfg.patch_px,
            patch_half=cfg.patch_half,
            img_affine=self._img_affine(),
        ).to(self.device)
        if cfg.augment_d4:
            sx, sy = float(self.train_ds.xy_std[0]), float(self.train_ds.xy_std[1])
            mu = self.train_ds.xy_mean.abs().max().item()
            if max(sx, sy) / max(min(sx, sy), 1e-6) > 1.2 or mu > 0.25 * max(sx, sy):
                print("[warn] augment_d4: the arena looks anisotropic or off-centre "
                      f"(std={sx:.2f},{sy:.2f}, |mean|={mu:.2f}); rotations then change the data distribution.")
        n_params = sum(p.numel() for p in self.model.parameters())
        sig = self.model.terminal_signal_fraction()
        print(f"[model] {n_params / 1e6:.1f}M parameters on {self.device}; "
              f"terminal signal fraction sqrt(alpha_bar_T) = {sig:.3f}")
        if sig > 0.1:
            print("[warn] the noisiest training step still keeps "
                  f"{sig:.0%} of the clean signal, but Algorithm 2 samples from N(0, I). "
                  "Use schedule: cosine with max_noise_ratio >= 30 (see docs/weaknesses_and_plan.md).")

        self.ema = None
        if cfg.ema_decay:
            self.ema = copy.deepcopy(self.model).eval()
            for q in self.ema.parameters():
                q.requires_grad_(False)

        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=cfg.epochs, eta_min=1e-6)
        self.global_step = 0
        self.start_epoch = 0
        # running mean of per-window displacement (normalised units), for the executor
        self._disp_sum = 0.0
        self._disp_n = 0
        if cfg.resume:
            self._load(cfg.resume)

    def _img_affine(self):
        """Image->normalised-coordinate map ``(sx, ox, sy, oy)`` for the local patch encoder."""
        b = self.cfg.img_world_bound
        if b is None:
            return None  # image spans the normalised square
        d = self.train_ds
        return (float(3 * d.xy_std[0]) / b, float(d.xy_mean[0]) / b,
                -float(3 * d.xy_std[1]) / b, -float(d.xy_mean[1]) / b)

    # --------------------------------------------------------------
    def n_active(self, epoch: int) -> int:
        c = self.cfg
        mode = c.curriculum if c.use_curriculum else "none"
        if mode == "linear_stage":
            return linear_stage_curriculum(epoch, c.epochs, c.n_train_max, c.stage_epochs)
        if mode == "sigmoid":
            return sigmoid_curriculum(epoch, c.epochs, c.n_train_max)
        return constant_curriculum(epoch, c.epochs, c.n_train_max)

    # --------------------------------------------------------------
    def _windows(self, b):
        """Yield the moving windows of a batch: (cur_pos, context_goal, goal_target, window)."""
        c = self.cfg
        H = c.horizon
        trajs = b.trajs
        T_full = trajs.shape[2]
        n_windows = max(T_full // H, 1)
        ks = list(range(n_windows))
        if c.windows_per_batch and c.windows_per_batch < n_windows:
            ks = sorted(torch.randperm(n_windows)[: c.windows_per_batch].tolist())
        for k in ks:
            t0, t1 = k * H, k * H + H
            cur_pos = b.starts if k == 0 else trajs[:, :, t0 - 1, :]
            window = trajs[:, :, t0:t1, :].clone()
            window[:, :, 0, :] = cur_pos
            last = k == n_windows - 1
            if last:
                window[:, :, -1, :] = b.goals
                sub_goal = b.goals
            elif c.subgoal_mode == "linear":
                sub_goal = cur_pos + ((k + 1) / n_windows) * (b.goals - cur_pos)
                window[:, :, -1, :] = sub_goal
            else:  # expert end of the window
                sub_goal = window[:, :, -1, :]
            if c.condition_on == "final":
                yield cur_pos, b.goals, sub_goal, window
            else:
                yield cur_pos, sub_goal, None, window

    def _loss(self, b, cur_pos, ctx_goal, goal_target, window):
        has_obs = b.obstacles.shape[1] > 0
        return self.model(
            b.frames, cur_pos, ctx_goal, None, window,
            loss_weights=self.cfg.loss_weights,
            active=b.active,
            obstacles=b.obstacles if has_obs else None,
            obstacle_mask=b.obstacle_mask if has_obs else None,
            goal_targets=goal_target,
        )

    @torch.no_grad()
    def _ema_update(self) -> None:
        if self.ema is None:
            return
        d = min(self.cfg.ema_decay, (1 + self.global_step) / (10 + self.global_step))
        for pe, p in zip(self.ema.parameters(), self.model.parameters()):
            pe.mul_(d).add_(p.detach(), alpha=1.0 - d)
        for be, bb in zip(self.ema.buffers(), self.model.buffers()):
            be.copy_(bb)

    def _train_batch(self, b) -> dict[str, float]:
        agg = {k: 0.0 for k in LOSS_KEYS}
        n = 0
        for cur_pos, ctx_goal, goal_target, window in self._windows(b):
            self.opt.zero_grad(set_to_none=True)
            out = self._loss(b, cur_pos, ctx_goal, goal_target, window)
            out.total.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.opt.step()
            self.global_step += 1
            self._ema_update()
            for key in LOSS_KEYS:
                v = getattr(out, key)
                agg[key] += float(v.item() if torch.is_tensor(v) else v)
            n += 1
            with torch.no_grad():
                d = (window[:, :, -1] - window[:, :, 0]).norm(dim=-1)[b.active]
                if d.numel():
                    self._disp_sum += float(d.mean())
                    self._disp_n += 1
        return {k: v / max(n, 1) for k, v in agg.items()}

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        """Mean loss on held-out episodes (full training team, no curriculum)."""
        c = self.cfg
        loader = DataLoader(self.test_ds, batch_size=c.batch_size, shuffle=False, num_workers=0,
                            collate_fn=make_collate(c.max_agents, c.n_train_max, False))
        self.model.eval()
        agg = {k: 0.0 for k in LOSS_KEYS}
        n = 0
        for i, b in enumerate(loader):
            if i >= c.val_batches:
                break
            b = type(b)(*(x.to(self.device) for x in b))
            for cur_pos, ctx_goal, goal_target, window in self._windows(b):
                out = self._loss(b, cur_pos, ctx_goal, goal_target, window)
                for key in LOSS_KEYS:
                    v = getattr(out, key)
                    agg[key] += float(v.item() if torch.is_tensor(v) else v)
                n += 1
        self.model.train()
        return {k: v / max(n, 1) for k, v in agg.items()}

    # --------------------------------------------------------------
    def window_displacement(self) -> float:
        return self._disp_sum / max(self._disp_n, 1)

    def _state(self, epoch: int) -> dict:
        cfg = self.cfg
        return {
            "model": self.model.state_dict(),
            "ema": None if self.ema is None else self.ema.state_dict(),
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "global_step": self.global_step,
            "disp": (self._disp_sum, self._disp_n),
            "model_config": self.model.model_config(),
            "epoch": epoch,
            "cfg": {k: (asdict(v) if k == "loss_weights" else v) for k, v in cfg.__dict__.items()},
            "xy_mean": self.train_ds.xy_mean,
            "xy_std": self.train_ds.xy_std,
            "window_displacement": self.window_displacement(),
        }

    def save(self, epoch: int, tag: str | None = None) -> Path:
        cfg = self.cfg
        state = self._state(epoch)
        ckpt = Path(cfg.out_dir) / f"{cfg.run_name}_epoch_{epoch:05d}.pth"
        if tag != "last_only":
            torch.save(state, ckpt)
        torch.save(state, Path(cfg.out_dir) / f"{cfg.run_name}_last.pth")
        return ckpt

    def _load(self, path: str) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"])
        if self.ema is not None and ck.get("ema") is not None:
            self.ema.load_state_dict(ck["ema"])
        self.opt.load_state_dict(ck["opt"])
        self.sched.load_state_dict(ck["sched"])
        self.global_step = ck.get("global_step", 0)
        self._disp_sum, self._disp_n = ck.get("disp", (0.0, 0))
        self.start_epoch = int(ck["epoch"]) + 1
        print(f"[resume] {path}: continuing at epoch {self.start_epoch}")

    def fit(self) -> None:
        cfg = self.cfg
        t_start = time.time()
        pbar = tqdm(range(self.start_epoch, cfg.epochs), desc="train", initial=self.start_epoch, total=cfg.epochs)
        epoch = self.start_epoch - 1
        for epoch in pbar:
            t_ep = time.time()
            self.model.train()
            n_active = self.n_active(epoch)
            loader = DataLoader(
                self.train_ds,
                batch_size=cfg.batch_size,
                shuffle=True,
                num_workers=cfg.num_workers,
                pin_memory=(self.device.type == "cuda"),
                persistent_workers=False,
                collate_fn=make_collate(
                    cfg.max_agents,
                    cfg.n_train_max if cfg.n_sampler == "uniform" else n_active,
                    cfg.shuffle_slots,
                    min_agents=cfg.n_min if cfg.n_sampler == "uniform" else None,
                ),
            )
            running = {k: 0.0 for k in LOSS_KEYS}
            n_batches = 0
            for batch in loader:
                batch = type(batch)(*(x.to(self.device, non_blocking=True) for x in batch))
                if cfg.augment_d4:
                    batch = augment_batch(batch)
                stats = self._train_batch(batch)
                for k in running:
                    running[k] += stats[k]
                n_batches += 1

            self.sched.step()
            mean = {k: v / max(n_batches, 1) for k, v in running.items()}
            pbar.set_postfix(n=n_active, loss=f"{mean['total']:.4f}", eps=f"{mean['denoising']:.4f}",
                             sec=f"{time.time() - t_ep:.0f}")
            val = None
            if cfg.val_every and (epoch + 1) % cfg.val_every == 0:
                val = self.validate()
            if self.writer is not None:
                for k in mean:
                    self.writer.add_scalar(f"loss/{k}", mean[k], epoch)
                if val is not None:
                    for k in val:
                        self.writer.add_scalar(f"val/{k}", val[k], epoch)
                self.writer.add_scalar("curriculum/n_active", n_active, epoch)
                self.writer.add_scalar("optim/lr", self.opt.param_groups[0]["lr"], epoch)
            if val is not None:
                print(f"[val] epoch {epoch + 1}: total={val['total']:.4f} eps={val['denoising']:.4f} "
                      f"coll={val['collision']:.4f}")

            if (epoch + 1) % cfg.save_every == 0 or epoch == cfg.epochs - 1:
                self.save(epoch)
            elif (epoch + 1) % max(cfg.save_every // 4, 1) == 0:
                self.save(epoch, tag="last_only")  # cheap rolling checkpoint for resume

            if cfg.max_minutes and (time.time() - t_start) / 60.0 > cfg.max_minutes:
                path = self.save(epoch)
                print(f"[budget] {cfg.max_minutes} min reached after epoch {epoch + 1}. Saved {path}. "
                      f"Continue with: --resume {Path(cfg.out_dir) / (cfg.run_name + '_last.pth')}")
                break

        if self.writer is not None:
            self.writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MA-DBP")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint to resume from")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default=None, help="auto | cuda | mps | cpu")
    parser.add_argument("--max-minutes", type=float, default=None, help="wall-clock budget; saves and stops")
    args = parser.parse_args()
    cfg = TrainConfig.from_yaml(args.config)
    for key in ("resume", "epochs", "device"):
        v = getattr(args, key)
        if v is not None:
            setattr(cfg, key, v)
    if args.max_minutes is not None:
        cfg.max_minutes = args.max_minutes
    Trainer(cfg).fit()


if __name__ == "__main__":
    main()
