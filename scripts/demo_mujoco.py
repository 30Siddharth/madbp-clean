"""Load the MuJoCo arena and run ONE episode - no training, no checkpoint, no torch.

Uses the straight-line planner (a trivial baseline), so you can check the physics,
robots, obstacles, contacts and renderers before you have a trained model.

    # video of the physics (matplotlib top-down plot, no OpenGL)
    python scripts/demo_mujoco.py --robot diffdrive --kind corridor --n-agents 4 --out results/demo.mp4

    # MuJoCo's own 3-D render
    python scripts/demo_mujoco.py --robot diffdrive --kind obstacles --native --out results/demo_native.mp4

    # interactive window (macOS: must be launched with `mjpython`, not `python`)
    mjpython scripts/demo_mujoco.py --robot diffdrive --kind barrier --viewer

    # no MuJoCo installed? same demo on the numpy arena
    python scripts/demo_mujoco.py --arena kinematic --out results/demo.gif
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from madbp.sim.arena import DiffDriveArena, PointMassArena
from madbp.sim.executor import ExecConfig, run_episode
from madbp.sim.planners import StraightLinePlanner
from madbp.sim.record import Recorder
from madbp.sim.scenario import Event, make_scenario
from madbp.sim.video import save_pixels_video, save_video


class LiveViewer:
    """Duck-types Recorder: syncs the interactive MuJoCo viewer after every control step."""

    def __init__(self, handle, dt: float, speed: float = 1.0) -> None:
        self.handle, self.dt, self.speed = handle, dt, speed

    def capture(self, arena, window=None, wp_k=0) -> None:
        self.handle.sync()
        time.sleep(self.dt / self.speed)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arena", choices=["mujoco", "kinematic"], default="mujoco")
    p.add_argument("--robot", choices=["point", "diffdrive"], default="diffdrive")
    p.add_argument("--kind", choices=["open", "obstacles", "barrier", "corridor"], default="obstacles")
    p.add_argument("--n-agents", type=int, default=4)
    p.add_argument("--max-agents", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dynamic", action="store_true", help="add one agent at step 60 and remove one at step 120")
    p.add_argument("--out", default="results/demo.mp4", help=".mp4 or .gif")
    p.add_argument("--native", action="store_true", help="MuJoCo's own renderer instead of the top-down plot")
    p.add_argument("--viewer", action="store_true", help="interactive window (mjpython on macOS)")
    p.add_argument("--fps", type=int, default=20)
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    sc = make_scenario(a.kind, a.n_agents, rng)
    if a.dynamic:
        sc.events = [Event(60, "add", start=(0.9, 0.9), goal=(-0.9, 0.0)), Event(120, "remove", slot=0)]

    if a.arena == "mujoco":
        from madbp.sim.mujoco_arena import MuJoCoArena, MuJoCoDiffDriveArena

        arena = (MuJoCoDiffDriveArena if a.robot == "diffdrive" else MuJoCoArena)(sc, max_agents=a.max_agents)
    else:
        arena = (DiffDriveArena if a.robot == "diffdrive" else PointMassArena)(sc, max_agents=a.max_agents)

    cfg = ExecConfig(subgoal_cap=0.3)
    planner = StraightLinePlanner(8)

    if a.viewer:
        if a.arena != "mujoco":
            raise SystemExit("--viewer needs --arena mujoco")
        import mujoco.viewer

        with mujoco.viewer.launch_passive(arena.model, arena.data) as handle:
            r = run_episode(arena, planner, cfg, a.seed, recorder=LiveViewer(handle, arena.dt))
            time.sleep(1.0)
    else:
        mjr = None
        if a.native:
            if a.arena != "mujoco":
                raise SystemExit("--native needs --arena mujoco")
            mjr = arena.make_renderer()
        rec = Recorder(every=2, mj_renderer=mjr)
        r = run_episode(arena, planner, cfg, a.seed, recorder=rec)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        if a.native:
            save_pixels_video(rec.pixels, a.out, a.fps)
        else:
            save_video(rec, sc, a.out, a.fps, title=f"{a.arena}/{a.robot}/{a.kind}")
        print("wrote", a.out)

    print(f"success={r.success} goals={r.n_goals_reached}/{r.n_goals_total} "
          f"agent-agent collisions={r.agent_agent_collisions} agent-obstacle={r.agent_obstacle_collisions} "
          f"steps={r.makespan_steps} tracking_err={r.tracking_error_mean:.3f}")


if __name__ == "__main__":
    main()
