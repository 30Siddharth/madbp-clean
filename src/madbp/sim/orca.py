"""ORCA-style reactive baseline (numpy): count-agnostic, decentralised, no learning.

Each agent picks the velocity closest to its preferred (go-to-goal) velocity that satisfies the Optimal
Reciprocal Collision Avoidance half-planes of its neighbours (van den Berg et al.: velocity-obstacle geometry,
each agent takes half of the avoidance), full-responsibility half-planes for static obstacles, and wall limits.
The half-planes are solved with Dykstra's projection instead of RVO2's 2-D linear program, so in crowded
situations where the feasible set is empty it returns a compromise rather than RVO2's min-max-penetration
fallback. Call it "ORCA-style", not RVO2.

Planner interface: ``plan(frame, pos, goals, active) -> window[N,H,2]``. The executor feeds measured velocities via
``observe`` and the static scene via ``set_scene``; ``replan_every = 1`` makes it replan every waypoint.
"""

from __future__ import annotations

import numpy as np

from madbp.sim.safety import project_halfplanes


def orca_u(p: np.ndarray, v_rel: np.ndarray, R: float, tau: float, dt: float):
    """Return ``(u, n)``: the smallest change ``u`` of the relative velocity that reaches the boundary of the
    velocity obstacle, and the boundary's OUTWARD unit normal ``n`` (the feasible side is ``n . v >= ...``).

    ``p = pos_j - pos_i``, ``v_rel = vel_i - vel_j``, ``R`` = combined radius. ``u`` points out of the obstacle
    when ``v_rel`` is inside it and into it when ``v_rel`` is outside, so the normal must be oriented separately.
    """
    dist2 = float(p @ p)
    if dist2 > R * R:  # not colliding yet: truncated cone with apex at the origin, cut off at p / tau
        w = v_rel - p / tau
        w2 = float(w @ w)
        dot = float(w @ p)
        if dot < 0.0 and dot * dot > R * R * w2:  # closest point is on the cut-off circle
            wl = np.sqrt(w2)
            unit = w / max(wl, 1e-12)
            return (R / tau - wl) * unit, unit  # unit points away from the circle's centre = outward
        leg = np.sqrt(dist2 - R * R)
        if p[0] * w[1] - p[1] * w[0] > 0.0:  # left leg
            d = np.array([p[0] * leg - p[1] * R, p[0] * R + p[1] * leg]) / dist2
        else:  # right leg
            d = -np.array([p[0] * leg + p[1] * R, -p[0] * R + p[1] * leg]) / dist2
        u = float(v_rel @ d) * d - v_rel
        un = np.linalg.norm(u)
        if un < 1e-12:
            return u, np.array([-d[1], d[0]])
        q = v_rel + u  # closest boundary point
        n = u / un
        interior = 2.0 * p / tau  # a point inside the obstacle (collision at t = tau / 2)
        if n @ (interior - q) > 0.0:  # n points into the obstacle -> flip
            n = -n
        return u, n
    w = v_rel - p / dt  # already overlapping: avoid the disc of radius R/dt around p/dt within one step
    wl = np.linalg.norm(w)
    unit = w / max(wl, 1e-12)
    return (R / dt - wl) * unit, unit


class ORCAPlanner:
    name = "orca"
    replan_every = 1

    def __init__(self, horizon: int = 8, v_max: float = 0.6, dt: float = 0.2, tau: float = 2.0,
                 tau_obs: float = 1.0, margin: float = 0.01, pref_time: float = 0.5, iters: int = 30,
                 jitter: float = 0.02, seed: int = 0) -> None:
        self.horizon, self.v_max, self.dt, self.tau, self.tau_obs = horizon, v_max, dt, tau, tau_obs
        self.margin, self.pref_time, self.iters = margin, pref_time, iters
        self.jitter, self.rng = jitter, np.random.default_rng(seed)  # symmetry breaking, as in RVO2's examples
        self.vel = None
        self.obstacles = np.zeros((0, 2))
        self.obs_r, self.r, self.bound = 0.08, 0.05, 1.0

    def set_scene(self, obstacles, obstacle_radius, agent_radius, bound: float = 1.0) -> None:
        self.obstacles = np.asarray(obstacles, float).reshape(-1, 2)
        self.obs_r, self.r, self.bound = float(obstacle_radius), float(agent_radius), float(bound)

    def observe(self, vel) -> None:
        self.vel = np.asarray(vel, float).copy()

    def _velocity(self, i, pos, vel, goals, active):
        pref = (goals[i] - pos[i]) / self.pref_time
        if self.jitter > 0:
            ang = self.rng.uniform(0, 2 * np.pi)
            pref = pref + self.jitter * self.rng.uniform() * np.array([np.cos(ang), np.sin(ang)])
        sp = np.linalg.norm(pref)
        if sp > self.v_max:
            pref = pref * (self.v_max / sp)
        R = 2 * self.r + self.margin
        reach = R + self.tau * 2 * self.v_max
        cons = []
        for j in np.flatnonzero(active):
            if j == i:
                continue
            p = pos[j] - pos[i]
            if np.linalg.norm(p) > reach:
                continue
            u, n = orca_u(p, vel[i] - vel[j], R, self.tau, self.dt)
            cons.append((n, float(n @ (vel[i] + 0.5 * u))))
        Ro = self.r + self.obs_r + self.margin
        for o in self.obstacles:
            p = o - pos[i]
            if np.linalg.norm(p) > Ro + self.tau_obs * self.v_max:
                continue
            u, n = orca_u(p, vel[i], Ro, self.tau_obs, self.dt)
            cons.append((n, float(n @ (vel[i] + u))))
        L = self.bound - self.r - self.margin
        for ax in (0, 1):
            e = np.zeros(2)
            e[ax] = 1.0
            cons.append((-e, -(L - pos[i, ax]) / self.dt))
            cons.append((e, -(pos[i, ax] + L) / self.dt))
        v = project_halfplanes(pref, cons, self.iters)
        sp = np.linalg.norm(v)
        return v * (self.v_max / sp) if sp > self.v_max else v

    def plan(self, frame, pos, goals, active):
        pos = np.asarray(pos, float)
        vel = np.zeros_like(pos) if self.vel is None else self.vel
        N, H = pos.shape[0], self.horizon
        v = np.zeros_like(pos)
        for i in np.flatnonzero(active):
            v[i] = self._velocity(i, pos, vel, goals, active)
        k = np.arange(H, dtype=float)[None, :, None]
        return pos[:, None, :] + v[:, None, :] * self.dt * k
