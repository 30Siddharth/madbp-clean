"""Cross-simulator parity check: same scenarios + same planner in the kinematic (VMAS-convention) arena
and in the MuJoCo arena. The point is to show the MuJoCo environment is a faithful *translation* of the
VMAS-style environment, so results in one carry to the other.

    python scripts/verify_sim_parity.py                         # straight-line planner, torch-free
    python scripts/verify_sim_parity.py --planner madbp --checkpoint checkpoints/madbp_mac_last.pth
    python scripts/verify_sim_parity.py --robot diffdrive --cbf

Per (scenario kind, n_agents) cell it prints success, agent-agent / agent-obstacle contacts, makespan and
the minimum pair distance in both arenas, plus the median per-episode makespan ratio. It exits non-zero if
a cell differs by more than the tolerances. If MuJoCo is not installed it runs the kinematic side only and says so.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from madbp.sim.executor import ExecConfig, run_episode
from madbp.sim.planners import MADBPPlanner, StraightLinePlanner
from madbp.sim.scenario import make_scenario


def build(kind: str, sc, max_agents: int, robot: str):
    from madbp.sim.arena import DiffDriveArena, PointMassArena

    if kind == "kinematic":
        return (DiffDriveArena if robot == "diffdrive" else PointMassArena)(sc, max_agents=max_agents)
    from madbp.sim.mujoco_arena import MuJoCoArena, MuJoCoDiffDriveArena

    return (MuJoCoDiffDriveArena if robot == "diffdrive" else MuJoCoArena)(sc, max_agents=max_agents)


def run_cell(arena_kind, kind, n, seeds, planner, cfg, max_agents, robot):
    res = []
    for seed in range(seeds):
        rng = np.random.default_rng(10_000 * seed + n)
        try:
            sc = make_scenario(kind, n, rng)
        except RuntimeError:
            continue
        res.append(run_episode(build(arena_kind, sc, max_agents, robot), planner, cfg, seed))
    return res


def summarize(rs):
    return dict(
        n=len(rs),
        success=float(np.mean([r.success for r in rs])) if rs else np.nan,
        aa=float(np.mean([r.agent_agent_collisions for r in rs])) if rs else np.nan,
        ao=float(np.mean([r.agent_obstacle_collisions for r in rs])) if rs else np.nan,
        makespan=float(np.mean([r.makespan_steps for r in rs])) if rs else np.nan,
        min_d=float(np.mean([r.min_pair_distance for r in rs if np.isfinite(r.min_pair_distance)] or [np.nan])),
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--planner", choices=["straight", "madbp"], default="straight")
    p.add_argument("--checkpoint")
    p.add_argument("--device", default="cpu")
    p.add_argument("--kinds", nargs="+", default=["open", "obstacles", "barrier"])
    p.add_argument("--n-agents", nargs="+", type=int, default=[2, 4, 8])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--max-agents", type=int, default=10)
    p.add_argument("--robot", choices=["point", "diffdrive"], default="point")
    p.add_argument("--cbf", action="store_true")
    p.add_argument("--tol-success", type=float, default=0.25, help="max |success diff| per cell")
    p.add_argument("--tol-makespan", type=float, default=0.30, help="max |median makespan ratio - 1| per cell")
    a = p.parse_args()

    if a.planner == "madbp":
        planner = MADBPPlanner(a.checkpoint, a.device)
        cap, horizon = planner.window_disp_world or None, planner.horizon
    else:
        planner, cap, horizon = StraightLinePlanner(8), 0.3, 8
    cfg = ExecConfig(replan_every=horizon - 1, subgoal_cap=cap, safety=a.cbf)

    try:
        import mujoco  # noqa: F401

        have_mj = True
    except Exception:
        have_mj = False
        print("[parity] MuJoCo not installed: running the kinematic arena only (pip install mujoco).")

    bad = 0
    hdr = f"{'cell':18s} {'arena':10s} {'succ':>5s} {'a-a':>5s} {'a-o':>5s} {'steps':>6s} {'min_d':>6s}"
    print(hdr)
    for kind in a.kinds:
        for n in a.n_agents:
            rk = run_cell("kinematic", kind, n, a.seeds, planner, cfg, a.max_agents, a.robot)
            sk = summarize(rk)
            print(f"{kind + ' n=' + str(n):18s} {'kinematic':10s} {sk['success']:5.2f} {sk['aa']:5.2f} "
                  f"{sk['ao']:5.2f} {sk['makespan']:6.0f} {sk['min_d']:6.3f}")
            if not have_mj:
                continue
            rm = run_cell("mujoco", kind, n, a.seeds, planner, cfg, a.max_agents, a.robot)
            sm = summarize(rm)
            print(f"{'':18s} {'mujoco':10s} {sm['success']:5.2f} {sm['aa']:5.2f} {sm['ao']:5.2f} "
                  f"{sm['makespan']:6.0f} {sm['min_d']:6.3f}")
            ratios = [m.makespan_steps / max(k.makespan_steps, 1) for k, m in zip(rk, rm)]
            med = float(np.median(ratios)) if ratios else np.nan
            ok = abs(sk["success"] - sm["success"]) <= a.tol_success and abs(med - 1.0) <= a.tol_makespan
            print(f"{'':18s} {'parity':10s} d_succ={sm['success'] - sk['success']:+.2f} "
                  f"median makespan ratio={med:.2f}  {'OK' if ok else 'MISMATCH'}")
            bad += 0 if ok else 1
    if have_mj:
        print("PARITY:", "OK" if bad == 0 else f"{bad} cell(s) outside tolerance")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
