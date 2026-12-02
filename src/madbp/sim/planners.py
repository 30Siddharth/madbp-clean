"""Planners usable by the closed-loop executor.

Interface (all arrays in WORLD coordinates, slot-indexed, ``N = max_agents``)::

    plan(frame, pos[N,2], goals[N,2], active[N]) -> window[N,H,2]

``goals`` here are the *sub-goals* chosen by the executor. The window's first
point is the current position and its last point the sub-goal (pinned), as in
Algorithm 2.
"""

from __future__ import annotations

import numpy as np


class StraightLinePlanner:
    """Baseline: straight line to the sub-goal (no inter-agent / obstacle reasoning)."""

    name = "straight"

    def __init__(self, horizon: int = 8) -> None:
        self.horizon = horizon

    def plan(self, frame, pos, goals, active):
        f = np.linspace(0.0, 1.0, self.horizon)[None, :, None]
        return pos[:, None, :] * (1 - f) + goals[:, None, :] * f


class MADBPPlanner:
    """Wraps a trained :class:`MultiAgentDiffusionPlanner` (torch imported lazily)."""

    name = "madbp"

    def __init__(self, checkpoint: str, device: str = "cpu", steps: int = 50,
                 init: str = "gaussian", max_step_size: float | None = None,
                 guidance_scale: float = 1.0, seed: int = 0, use_ema: bool = True,
                 pin_goal: bool | None = None, best_of_k: int = 1,
                 collision_guidance: float = 0.0, clearance_margin: float = 0.02) -> None:
        import torch

        from madbp.models.diffusion import MultiAgentDiffusionPlanner

        self.torch = torch
        self.device = torch.device(device)
        ck = torch.load(checkpoint, map_location=self.device, weights_only=False)
        mc = ck.get("model_config")
        if mc is None:
            raise ValueError(
                "checkpoint has no 'model_config'; it was not produced by the paper-aligned "
                "trainer and cannot be loaded (old v2_2 weights are incompatible)."
            )
        self.model = MultiAgentDiffusionPlanner(**mc).to(self.device)
        use_ema = use_ema and ck.get("ema") is not None
        self.model.load_state_dict(ck["ema"] if use_ema else ck["model"])
        self.used_ema = use_ema
        self.model.eval()
        # checkpoints trained with condition_on="final" expect a free window end point
        cfg_ck = ck.get("cfg", {}) or {}
        self.pin_goal = (cfg_ck.get("condition_on", "subgoal") != "final") if pin_goal is None else pin_goal
        self.xy_mean = ck["xy_mean"].float().to(self.device)
        self.xy_std = ck["xy_std"].float().to(self.device)
        self.horizon = self.model.horizon
        self.max_agents = self.model.max_agents
        self.steps, self.init = steps, init
        self.max_step_size, self.guidance_scale = max_step_size, guidance_scale
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        # mean window displacement (world units) seen in training; used to cap sub-goals
        self.window_disp_world = float(ck.get("window_displacement", 0.0)) * float(
            (3 * self.xy_std).mean()
        )
        self.last_plan_time = 0.0
        # test-time add-ons (off by default): best-of-K selection and analytic collision guidance
        self.best_of_k, self.collision_guidance = int(best_of_k), float(collision_guidance)
        self.clearance_margin = clearance_margin
        self._scale = float((3 * self.xy_std).mean())
        self._obs = None
        self._d_pair = None
        self._d_obs = None

    def set_scene(self, obstacles, obstacle_radius, agent_radius, bound: float = 1.0):
        """Give the planner the static scene (world units) for guidance / best-of-K scoring."""
        torch = self.torch
        self._d_pair = (2 * agent_radius + self.clearance_margin) / self._scale
        self._d_obs = (agent_radius + obstacle_radius + self.clearance_margin) / self._scale
        obs = torch.as_tensor(obstacles, dtype=torch.float32, device=self.device).reshape(-1, 2)
        self._obs = self._norm(obs)[None] if len(obs) else None

    def _norm(self, xy):
        return ((xy - self.xy_mean) / (3 * self.xy_std)).clamp(-1, 1)

    def _denorm(self, xy):
        return xy * (3 * self.xy_std) + self.xy_mean

    def plan(self, frame, pos, goals, active):
        import time

        torch = self.torch
        from madbp.data.frames import frame_to_tensor

        t0 = time.perf_counter()
        d = self.device
        f = frame_to_tensor(frame, d)
        s = self._norm(torch.as_tensor(pos, dtype=torch.float32, device=d))[None]
        g = self._norm(torch.as_tensor(goals, dtype=torch.float32, device=d))[None]
        a = torch.as_tensor(active, dtype=torch.bool, device=d)[None]
        kw = dict(active=a, steps=self.steps, init=self.init, max_step_size=self.max_step_size,
                  guidance_scale=self.guidance_scale, pin_goal=self.pin_goal, generator=self.gen)
        if self._d_pair is not None:
            kw.update(d_pair=self._d_pair, d_obs=self._d_obs, obstacles=self._obs)
        if self.collision_guidance > 0:
            kw["collision_guidance"] = self.collision_guidance
        if self.best_of_k > 1:
            out = self.model.sample_best_of_k(f, s, g, k=self.best_of_k, **kw)
        else:
            out = self.model.sample(f, s, g, **kw)
        w = self._denorm(out[0]).cpu().numpy()
        self.last_plan_time = time.perf_counter() - t0
        return w
