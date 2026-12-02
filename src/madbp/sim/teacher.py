"""Reactive teacher for dataset generation (numpy only): go-to-goal + CBF-style velocity filter.

A count-agnostic, MAPPO-free demonstrator. Each agent heads for its goal; the
:class:`~madbp.sim.safety.VelocityCBFFilter` keeps it clear of other agents, obstacles and walls.
Only collision-free episodes in which every agent reaches its goal are returned, and the trajectory is
resampled to ``T`` uniformly spaced time points so it has the same layout as the MAPPO dataset
(``T`` = 40 by default). The scenario image is rendered with :func:`madbp.sim.render.render_scenario`
(world half-extent ``bound`` fills the image, i.e. ``img_world_bound = bound`` in the training config).

Limits: the teacher has no memory or global planning, so it deadlocks in barrier / narrow-corridor scenes
(it simply yields no episode there). Use it for open and scattered-obstacle scenes, and for ablations on the
teacher; keep MAPPO data for the hard scenes.
"""

from __future__ import annotations

import numpy as np

from madbp.sim.arena import PointMassArena
from madbp.sim.render import render_scenario
from madbp.sim.safety import VelocityCBFFilter
from madbp.sim.scenario import make_scenario


def teacher_episode(kind: str, n_agents: int, rng: np.random.Generator, T: int = 40, max_steps: int = 500,
                    goal_tol: float = 0.05, img_size: int = 64):
    """Return a dict with ``traj [T,N,2]``, ``start``, ``goal``, ``obstacles``, ``frame [1,H,W,3] uint8``, or ``None``."""
    sc = make_scenario(kind, n_agents, rng)
    arena = PointMassArena(sc, max_agents=n_agents)
    filt = VelocityCBFFilter(arena.radius, arena.obs_r, arena.bound, arena.v_max)
    pos = [arena.pos[:n_agents].copy()]
    reached = np.zeros(n_agents, dtype=bool)
    for _ in range(max_steps):
        target = filt.filter(arena.pos, arena.vel, arena.goals, arena.active, arena.obstacles)
        arena.step(arena.track(target, 12.0, 5.0))
        pos.append(arena.pos[:n_agents].copy())
        reached |= np.linalg.norm(arena.pos[:n_agents] - arena.goals[:n_agents], axis=1) < goal_tol
        if reached.all():
            break
    if not reached.all() or arena.agent_agent_collisions or arena.agent_obstacle_collisions:
        return None
    path = np.stack(pos)  # [S, N, 2]
    idx = np.linspace(0, len(path) - 1, T)
    lo, hi = np.floor(idx).astype(int), np.ceil(idx).astype(int)
    w = (idx - lo)[:, None, None]
    traj = path[lo] * (1 - w) + path[hi] * w
    traj[0], traj[-1] = sc.starts, sc.goals
    frame = render_scenario(sc.starts, sc.goals, sc.obstacles, sc.obstacle_radius, sc.agent_radius, sc.bound, img_size)
    return dict(traj=traj.astype(np.float32), start=sc.starts.astype(np.float32), goal=sc.goals.astype(np.float32),
                obstacles=sc.obstacles.astype(np.float32), frame=(frame * 255).astype(np.uint8)[None])
