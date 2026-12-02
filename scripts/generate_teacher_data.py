"""Generate an HDF5 dataset (same layout as the MAPPO one) from the reactive CBF teacher.

    python scripts/generate_teacher_data.py --out data/teacher_Na4_T40.h5 --episodes 2000 --agents 4 \
        --kinds open obstacles

Unlike the MAPPO data this stores obstacle coordinates (needed for the obstacle term of the collision loss)
and renders frames whose field of view is exactly the arena, so train with ``img_world_bound: 1.0``.
Only collision-free, all-goals-reached episodes are kept (the teacher cannot solve barrier scenes).
"""

import argparse
from pathlib import Path

import numpy as np

from madbp.sim.teacher import teacher_episode


def main() -> None:
    import h5py

    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/teacher_Na4_T40.h5")
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--agents", type=int, default=4)
    p.add_argument("--steps", type=int, default=40, help="resampled trajectory length T (multiple of the horizon)")
    p.add_argument("--kinds", nargs="+", default=["open", "obstacles"])
    p.add_argument("--img", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-tries", type=int, default=20, help="attempts per kept episode, on average")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    kept = tries = 0
    with h5py.File(a.out, "w") as f:
        for g in ("frames", "trajectories", "start_poses", "goal_poses", "obstacles"):
            f.create_group(g)
        while kept < a.episodes and tries < a.episodes * a.max_tries:
            tries += 1
            kind = a.kinds[tries % len(a.kinds)]
            try:
                ep = teacher_episode(kind, a.agents, rng, a.steps, img_size=a.img)
            except RuntimeError:
                continue
            if ep is None:
                continue
            name = f"ep_{kept:05d}"
            f["frames"][name] = ep["frame"]
            f["trajectories"][name] = ep["traj"]
            f["start_poses"][name] = ep["start"]
            f["goal_poses"][name] = ep["goal"]
            f["obstacles"][name] = ep["obstacles"]
            kept += 1
            if kept % 100 == 0:
                print(f"kept {kept}/{tries} attempts")
    print(f"wrote {a.out}: {kept} episodes from {tries} attempts (success rate {kept / max(tries, 1):.0%})")


if __name__ == "__main__":
    main()
