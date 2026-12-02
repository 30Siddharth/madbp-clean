# Work plan for Claude Code (branch `scalable-local`)

Paste this file (or point Claude Code at it) from the repo root on the Mac that will do the training.
Tick boxes as you go, commit after each phase, and put results under `results/` (CSV) and notes in `docs/results_log.md`.

## Context (read first)
* Project: MA-DBP, one shared diffusion planner for multi-robot navigation, train small / deploy large.
  Paper: arXiv 2604.06598. Review of weaknesses: `docs/weaknesses_and_plan.md`. New ideas: `docs/new_ideas.md`.
* Branch `scalable-local` adds, all opt-in: `arch: local` (kNN relative attention + per-agent ego context), variable-n
  training, D4 augmentation, collision guidance + best-of-K, a CBF-style safety filter, a reactive teacher-data
  generator, a kinematic-vs-MuJoCo parity script. `arch: paper` must keep reproducing `paper-aligned`.
* **Everything torch/MuJoCo/VMAS on this branch was written without being able to run it.** Phase 1 exists to find
  the bugs. Fix them minimally, add a regression test, and say what you changed.
* Target: a paper whose claim is "a joint diffusion planner trained on few robots plans well for more robots",
  so the evidence that matters is the train-size x deploy-size grid against count-agnostic baselines.

## Ground rules
* Do not change default behaviour; new behaviour goes behind config flags.
* Seeds: train >= 3 seeds per setting for any number that goes in the paper; eval >= 100 episodes per cell.
* Report success, agent-agent contacts, agent-obstacle contacts, min pair distance, makespan, jerk, planning time.
* Add-ons (`--best-of-k`, `--collision-guidance`, `--cbf`) are reported separately from the learned model.
* Ask before launching any run that will take more than ~2 hours; use `--max-minutes` and `--resume`.
* Never claim a result you did not produce; log failures too.

---

## Phase 0 - Setup
- [ ] `git checkout scalable-local && python3.12 -m venv .venv && source .venv/bin/activate`
- [ ] `pip install -e ".[dev,mujoco]"` (add `pip install vmas` only if doing the VMAS layout step in Phase 7)
- [ ] Confirm torch sees the GPU: `python -c "import torch;print(torch.backends.mps.is_available())"`
- [ ] Put the real data at `data/` (HDF5 with `frames/ trajectories/ start_poses/ goal_poses/`, optional `obstacles/`)

## Phase 1 - Make the branch run (gate: all green)
- [ ] `python -m pytest -x -q tests` (torch tests in `tests/test_local.py` have never run)
- [ ] `bash scripts/smoke_mac.sh` end to end
- [ ] Likely trouble spots if something fails: `models/local_attention.py` (einsum shapes, `neighbour_mask`),
      `models/ego_context.py` (`grid_sample` on MPS; PYTORCH_ENABLE_MPS_FALLBACK=1 is set), `models/diffusion.py`
      (`_cond` / `_null_like` for per-agent context), `training/trainer.py` (new config keys), `sim/planners.py`
- [ ] Add a regression test for every bug fixed; commit "fix: ..." per bug
- [ ] Run `python scripts/verify_sim_parity.py` (needs mujoco). Gate: no MISMATCH for point robot, `--robot diffdrive`,
      and with `--cbf`. If it mismatches, investigate the MuJoCo arena (`sim/mujoco_arena.py`), not the tolerances.

## Phase 2 - Data
- [ ] Inspect one frame of the real dataset next to `sim/render.py` output; decide how images map to the normalised
      square and set `img_world_bound` (None if the frame spans the normalised square). Document the finding.
- [ ] Check failed episodes in the MAPPO data (success rate, filter if needed); record count per agent number.
- [ ] Generate teacher data: `python scripts/generate_teacher_data.py --out data/teacher_Na4_T40.h5 --episodes 2000 --kinds open obstacles`
      (use `img_world_bound: 1.0` with it). Report keep-rate per scenario kind.
- [ ] If barrier/corridor teacher data is needed, extend `sim/teacher.py` (e.g. waypoints from a grid/A* planner), do not
      loosen the "collision-free, all goals reached" filter.

## Phase 3 - Cost check and pilot (gate: loss decreases, no NaN, samples sane)
- [ ] `python scripts/benchmark_train.py --config configs/madbp_mac.yaml --episodes <N>` and the same for
      `configs/madbp_local_mac.yaml`; record hours per run in `docs/results_log.md`
- [ ] Pilot 40 epochs of each (`--epochs 40 --max-minutes 90`); check train/val loss, `[warn]` terminal-signal line absent
- [ ] Sample 3 plans per model with `scripts/run_sim.py --video-dir results/pilot` and look at them

## Phase 4 - Training runs (run names are `<arch>_<variant>_s<seed>`)
Main comparison, `n_train_max: 4`, 3 seeds each:
- [ ] `paper` arch baseline (`configs/madbp_mac.yaml`)
- [ ] `local` arch (`configs/madbp_local_mac.yaml`)
Scaling-claim runs (local arch, 3 seeds if time allows): `n_train_max` in {2, 3, 4} (set `knn_k = n_train_max - 1`).
Ablations (1 seed first, 3 seeds for the ones that matter):
- [ ] `agent_pos: none` vs `learned` (paper arch); `knn_k` in {1, 2, 3}; `neighbor_source: noisy` with `k_noise_extra` {0, 1, 2}
- [ ] `scene_encoder` in {none, global, patch, both}; `n_sampler: curriculum` vs `uniform`; `augment_d4` on/off
- [ ] `condition_on: final` + `--no-pinning-cap` and pin_goal false (free endpoint); loss terms removed one at a time
- [ ] teacher data vs MAPPO data
- [ ] schedule: `linear` vs `cosine` (the terminal-noise fix)

## Phase 5 - Evaluation (all via `scripts/run_sim.py`, append to one CSV per method)
- [ ] Train x deploy grid: every checkpoint above on n in {2,3,4,5,6,8,10,12}, kinds open / obstacles / barrier, 100 seeds
- [ ] Fixed-density variant (arena grows with sqrt(n)); needs a `make_scenario` option: implement and test
- [ ] Dynamic team episodes (`--dynamic`) for the headline model
- [ ] Add-ons: best-of-K in {1,4,8}, collision guidance {0, 0.5, 1}, `--cbf`; planning time vs n
- [ ] Aggregate with `scripts/aggregate.py`, bootstrap confidence intervals; make the figures

## Phase 6 - Baselines still missing (the claim depends on these)
- [ ] **Single-agent diffusion + test-time collision guidance** (DIFF-MA / MMD-style): same data, shared single-agent
      model trained with n=1, joint guidance at sampling. Highest priority: it answers "why train jointly?"
- [ ] **Fair MADiff adaptation**: same data, windows, goal conditioning, all-to-all attention, pinned start/goal
- [ ] **ORCA/RVO** and a **CBF-QP** go-to-goal baseline (the filter in `sim/safety.py` is a starting point)
- [ ] **Attention-MAPPO** (permutation-invariant policy) trained at n=4, run zero-shot at larger n
- [ ] Put each behind the `planner` interface in `sim/planners.py` so `run_sim.py` can evaluate it

## Phase 7 - Simulators
- [ ] MuJoCo: videos with `--arena mujoco --video-backend mujoco` for point and diffdrive robots
- [ ] VMAS layouts: `pip install vmas`, run `scripts/check_vmas_layout.py` if present, then `--layout vmas`; verify the frame
      matches the dataset frames (invert/resize), otherwise do not report results with it
- [ ] Optional: a VMAS force-dynamics arena. Only if a reviewer-facing claim needs it; otherwise MuJoCo is the physics env

## Phase 8 - Paper
- [ ] Literature check before writing novelty claims: MADiff, MMD (ICLR 2025), DIFF-MA, DiffLNS (sparse social attention),
      diffusion + MARL guidance; write a related-work table of what each does about team-size generalization
- [ ] Fix text/code mismatches listed in `docs/weaknesses_and_plan.md` (U-Net description, "latent", Alg. 2, equations)
- [ ] Tables: train x deploy grid, ablations, baselines, planning time; limitations (centralized, no formal safety)
- [ ] Draft the claim only after Phase 5 and 6 results exist

## Deliverables per phase
Commit message names the phase; `docs/results_log.md` gets: command, config file, seed, wall time, headline numbers,
anything surprising. Stop and report if a gate fails twice.

---

## December critical path (hard deadline: end of December)

Cut hard. Days are calendar days; keep 3 days of buffer. If a gate slips by more than a day, drop from the CUT list, never from MUST.

| Days | Do | Gate |
|---|---|---|
| Dec 2-4 | Phase 0-1 (smoke test, fix bugs), Phase 2 (frame mapping, teacher data), benchmark. **Decide by Dec 3 whether to rent a CUDA GPU**: if one run takes > 12 h on the Mac, rent one | smoke test green; hours/run known |
| Dec 5-8 | Pilot, then launch: paper arch and local arch, 3 seeds each (`n_train_max: 4`); `configs/single_agent_guided.yaml`, 1 seed first | loss decreasing, samples sane |
| Dec 9-16 | `n_train_max` 2 and 3 runs; ablations (1 seed): `knn_k`, schedule, `scene_encoder`; eval grid on n = 2..12 (CPU, parallel); guidance/best-of-K sweeps | grid CSVs exist for every method |
| Dec 17-22 | Aggregate + CIs, figures, dynamic add/remove, MuJoCo videos (point + diffdrive), parity script | all figures/tables generated by script |
| Dec 9-28 | Write in parallel (related work + method first) | full draft by Dec 26 |
| Dec 28-31 | Polish, reference check, submit | submitted by Dec 30 |

MUST: train x deploy grid (3 seeds, >= 100 episodes/cell); baselines: single-agent+guidance, ORCA-style, straight(+CBF), all-to-all joint;
metrics beyond success; local-vs-all-to-all ablation; dynamic team experiment; MuJoCo validation; honest limitations.
CUT (say so in the paper): attention-MAPPO, faithful MADiff, real VMAS dynamics arena, hardware, D4 augmentation, full ablation grid.
Confirm with the special-issue editors: deadline, page/format limits, whether an extended arXiv version is acceptable.
