"""Execution-time safety layer: a reciprocal, CBF-style velocity filter (numpy).

Sits between the planner's waypoint and the tracker. For every active agent it takes the velocity the
tracker would like, ``u = (target - pos) / tau`` (speed-limited), and returns the closest velocity ``v`` that
satisfies linear barrier constraints  ``a . v >= b``  derived from  ``h_dot >= -alpha * h``:

* **agent pair** (``h = |p_i - p_j| - D``, ``D = 2r + margin``): ``n . (v_i - vel_j) >= -alpha*(|e| - D)/2``,
  i.e. each agent takes half of the avoidance effort against the *measured* velocity of the other (reciprocal);
* **obstacle** (``h = |p - o| - (r + r_o + margin)``): ``n . v >= -alpha*h`` (static, full effort);
* **walls**: same form with the arena bound.

The constraints of one agent are projected onto with Dykstra's algorithm (exact Euclidean projection onto
their intersection when it is non-empty), then the speed limit is re-applied.

This is a *heuristic* safety filter, not a formal guarantee: pairs share effort against measured (not
committed) velocities, the intersection can be empty in crowded spots, and the downstream tracker and
actuator limits are not modelled. It exists so that results can report how much the *planner* needs
the safety layer: ``n_interventions`` counts agent-steps on which the filter changed the command.
"""

from __future__ import annotations

import numpy as np


def project_halfplanes(u, cons, iters: int = 20):
    """Dykstra projection of ``u`` onto ``{v : a . v >= b}`` for every ``(a, b)`` in ``cons``.

    Exact Euclidean projection onto the intersection when it is non-empty; a compromise point otherwise.
    """
    if not cons:
        return u
    x = np.asarray(u, float).copy()
    inc = [np.zeros(2) for _ in cons]
    for _ in range(iters):
        moved = 0.0
        for c, (a, b) in enumerate(cons):
            y = x + inc[c]
            viol = b - float(a @ y)
            x_new = y + a * viol / float(a @ a) if viol > 0 else y
            inc[c] = y - x_new
            moved += float(np.abs(x_new - x).sum())
            x = x_new
        if moved < 1e-9:
            break
    return x


class VelocityCBFFilter:
    def __init__(self, radius: float, obstacle_radius: float, bound: float, v_max: float,
                 alpha: float = 4.0, margin: float = 0.01, tau: float = 0.2, iters: int = 20,
                 horizon: float = 4.0) -> None:
        self.r, self.ro, self.bound, self.v_max = radius, obstacle_radius, bound, v_max
        self.alpha, self.margin, self.tau, self.iters = alpha, margin, tau, iters
        self.horizon = horizon  # constraints are only built for neighbours within D + horizon*v_max*tau
        self.n_interventions = 0
        self.n_agent_steps = 0

    def reset_stats(self) -> None:
        self.n_interventions = 0
        self.n_agent_steps = 0

    def _constraints(self, i, pos, vel, active, obstacles):
        cons = []
        D = 2 * self.r + self.margin
        reach = D + self.horizon * self.v_max * self.tau
        for j in np.flatnonzero(active):
            if j == i:
                continue
            e = pos[i] - pos[j]
            d = float(np.linalg.norm(e))
            if d < reach:
                n = e / max(d, 1e-9) if d > 1e-9 else np.array([1.0, 0.0])
                cons.append((n, float(n @ vel[j]) - self.alpha * (d - D) / 2.0))
        Do = self.r + self.ro + self.margin
        if len(obstacles):
            dv = pos[i] - obstacles
            dist = np.linalg.norm(dv, axis=1)
            for k in np.flatnonzero(dist < Do + self.horizon * self.v_max * self.tau):
                n = dv[k] / max(dist[k], 1e-9)
                cons.append((n, -self.alpha * (dist[k] - Do)))
        L = self.bound - self.r - self.margin
        for ax in (0, 1):
            e = np.zeros(2)
            e[ax] = 1.0
            cons.append((-e, -self.alpha * (L - pos[i, ax])))  # upper wall: -v_ax >= -alpha*(L - x)
            cons.append((e, -self.alpha * (pos[i, ax] + L)))  # lower wall
        return cons

    def _project(self, u, cons):
        return project_halfplanes(u, cons, self.iters)

    def filter(self, pos, vel, target, active, obstacles):
        """Return a filtered waypoint ``pos + v * tau`` (same shape as ``target``)."""
        out = target.copy()
        obstacles = np.asarray(obstacles, float).reshape(-1, 2)
        for i in np.flatnonzero(active):
            u = (target[i] - pos[i]) / self.tau
            sp = np.linalg.norm(u)
            if sp > self.v_max:
                u = u * (self.v_max / sp)
            v = self._project(u, self._constraints(i, pos, vel, active, obstacles))
            sp = np.linalg.norm(v)
            if sp > self.v_max:
                v = v * (self.v_max / sp)
            self.n_agent_steps += 1
            if np.linalg.norm(v - u) > 1e-3:
                self.n_interventions += 1
            out[i] = pos[i] + v * self.tau
        return out
