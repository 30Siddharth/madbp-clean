"""CBF-style velocity filter (numpy only)."""

import numpy as np

from madbp.sim.arena import PointMassArena
from madbp.sim.executor import ExecConfig, run_episode
from madbp.sim.planners import StraightLinePlanner
from madbp.sim.safety import VelocityCBFFilter
from madbp.sim.scenario import make_scenario


def _f():
    return VelocityCBFFilter(0.05, 0.08, 1.0, 0.6)


def test_free_agent_unchanged():
    f = _f()
    pos = np.array([[0.0, 0.0]])
    out = f.filter(pos, np.zeros((1, 2)), np.array([[0.1, 0.0]]), np.array([True]), np.zeros((0, 2)))
    assert np.allclose(out, [[0.1, 0.0]]) and f.n_interventions == 0


def test_wall_and_obstacle_constraints():
    f = _f()
    out = f.filter(np.array([[0.93, 0.0]]), np.zeros((1, 2)), np.array([[1.5, 0.0]]), np.array([True]), np.zeros((0, 2)))
    assert out[0, 0] <= 0.94  # cannot be told to leave the arena
    # an agent touching an obstacle may not move deeper into it
    pos = np.array([[-0.14, 0.0]])  # exactly r + r_o + margin... slightly inside the margin
    out = f.filter(pos, np.zeros((1, 2)), np.array([[0.3, 0.0]]), np.array([True]), np.array([[0.0, 0.0]]))
    assert out[0, 0] <= pos[0, 0] + 1e-6


def test_head_on_pair_is_slowed_and_counted():
    f = _f()
    pos = np.array([[-0.07, 0.0], [0.07, 0.0]])  # 0.14 apart, D = 0.11
    tgt = np.array([[0.3, 0.0], [-0.3, 0.0]])
    out = f.filter(pos, np.zeros((2, 2)), tgt, np.array([True, True]), np.zeros((0, 2)))
    gap_after = np.linalg.norm(out[0] - out[1])
    assert gap_after >= 0.11 - 1e-6
    assert f.n_interventions == 2


def test_inactive_slots_ignored():
    f = _f()
    pos = np.array([[0.0, 0.0], [0.01, 0.0]])
    out = f.filter(pos, np.zeros((2, 2)), np.array([[0.1, 0.0], [0.0, 0.0]]), np.array([True, False]), np.zeros((0, 2)))
    assert np.allclose(out[0], [0.1, 0.0])


def test_filter_removes_contacts_end_to_end():
    """With the straight-line planner the filter must not increase contacts and, in open scenes, removes them."""
    cols_off, cols_on = 0, 0
    for seed in range(6):
        sc = make_scenario("open", 6, np.random.default_rng(seed))
        r0 = run_episode(PointMassArena(sc, max_agents=10), StraightLinePlanner(8), ExecConfig(subgoal_cap=0.3), seed)
        sc = make_scenario("open", 6, np.random.default_rng(seed))
        r1 = run_episode(PointMassArena(sc, max_agents=10), StraightLinePlanner(8), ExecConfig(subgoal_cap=0.3, safety=True), seed)
        cols_off += r0.agent_agent_collisions
        cols_on += r1.agent_agent_collisions
        assert r1.extras["cbf_agent_steps"] > 0
    assert cols_on <= cols_off
    assert cols_on == 0


def test_teacher_episode_is_clean_and_resampled():
    from madbp.sim.teacher import teacher_episode

    rng = np.random.default_rng(1)
    ep = None
    for _ in range(10):
        ep = teacher_episode("open", 4, rng, T=40)
        if ep is not None:
            break
    assert ep is not None
    assert ep["traj"].shape == (40, 4, 2) and ep["frame"].shape == (1, 64, 64, 3)
    assert np.allclose(ep["traj"][0], ep["start"]) and np.allclose(ep["traj"][-1], ep["goal"])
    d = np.linalg.norm(ep["traj"][:, :, None] - ep["traj"][:, None], axis=-1)
    d[:, np.arange(4), np.arange(4)] = np.inf
    assert d.min() > 0.09  # collision-free demonstrations (agent radius 0.05)


def test_orca_swaps_head_on_without_contact():
    from madbp.sim.orca import ORCAPlanner
    from madbp.sim.scenario import Scenario

    sc = Scenario("swap", np.array([[-0.6, 0.0], [0.6, 0.0]]), np.array([[0.6, 0.0], [-0.6, 0.0]]))
    r = run_episode(PointMassArena(sc, max_agents=4), ORCAPlanner(8), ExecConfig(replan_every=1, max_steps=300), 0)
    assert r.success and r.agent_agent_collisions == 0


def test_orca_u_normal_points_away_from_the_obstacle():
    from madbp.sim.orca import orca_u

    p = np.array([0.3, 0.0])
    # closing head-on at 0.5 m/s: inside the velocity obstacle -> the constraint must demand slowing / swerving
    u, n = orca_u(p, np.array([0.5, 0.0]), 0.11, 2.0, 0.2)
    assert n @ np.array([0.5, 0.0]) < n @ (np.array([0.5, 0.0]) + u) + 1e-9  # n . (v + u) is the boundary value
    assert n @ (2 * p / 2.0) < n @ (np.array([0.5, 0.0]) + u) + 1e-9  # the obstacle's interior is on the infeasible side
    # at rest, far away: v_rel = 0 is outside the obstacle and already feasible
    u, n = orca_u(p * 4, np.zeros(2), 0.11, 2.0, 0.2)
    assert n @ np.zeros(2) >= n @ (np.zeros(2) + u) - 1e-9
