# `scalable-local`: what changed and how to test each idea

Everything here is **off by default** (`arch: paper` reproduces `paper-aligned`). Nothing torch-related was
executed where this was written (no torch in that environment): numpy parts are tested, torch parts have
tests (`tests/test_local.py`) and `scripts/smoke_mac.sh` step 5b. Treat every model result as unverified until
those pass on your Mac.

## 1. Model: local relative attention + ego-centric context (`arch: local`)

| Piece | File | What it does | Why |
|---|---|---|---|
| kNN agent attention | `models/local_attention.py` | each agent attends to its `knn_k` nearest neighbours only | softmax over the same number of keys at deploy as in training |
| relative geometry | same | neighbour offset/distance -> per-head bias and message term | interaction depends on who is near, not where |
| ego tokens | same | tokens are `x - start` and `goal - x`; no slot embedding | translation/slot independence |
| per-agent context | `models/ego_context.py` | goal offset (+ optional local image patch, + optional global image); **no agent count** | removes the global channel that grows with n |
| noisy / noise-dependent neighbours | `neighbor_source: noisy`, `k_noise_extra` | rank neighbours from the current noisy plan, wider at high noise (cf. sparse-social-attention planners) | ablation |

Rule of thumb: `knn_k <= n_train_max - 1`. The U-Net is unchanged (it only gains support for a per-agent
context). Interaction happens only in the pre-processor and context path.

## 2. Training

* `n_sampler: uniform`, `n_min: 1`: random team size per episode, n=1 included (replaces the +1 curriculum).
* `augment_d4: true`: random rotation/reflection of the whole scene (`data/d4.py`; the image/coordinate
  conventions are verified numerically in `tests/test_d4.py`). Requires square images, a centred isotropic arena.
* `img_world_bound`: world half-extent the frames show, so the local patch crops the right pixels.
* `agent_pos: none` (paper arch): drop the learned slot embedding.
* Mac: `configs/madbp_local_mac.yaml` (hid 64, EMA, `--max-minutes` / `--resume`); benchmark with
  `python scripts/benchmark_train.py --config configs/madbp_local_mac.yaml --episodes N`.

## 3. Better teacher data

`scripts/generate_teacher_data.py` writes the same HDF5 layout from a reactive go-to-goal + CBF teacher
(`sim/teacher.py`): count-agnostic, MAPPO-free, **stores obstacle coordinates**, and renders frames whose field
of view is the arena (use `img_world_bound: 1.0`). Only collision-free all-goals-reached episodes are kept
(about 100% of open scenes, about 80% with scattered obstacles, about 25% of barrier scenes in a quick check).
It is a teacher for ablations, not a replacement for MAPPO in the hard scenes.

## 4. Inference-time add-ons (report separately from the learned model)

* **Collision guidance** (`--collision-guidance 0.5`): analytic separation push on the predicted clean plan at
  low-noise steps (`models/guidance.py`).
* **Best-of-K** (`--best-of-k 4`): K candidate plans, keep the lowest cost (collision, obstacle contact, jerk, length).
* **CBF-style safety filter** (`--cbf`, `sim/safety.py`): reciprocal velocity filter between planner and tracker;
  logs `cbf_interventions` / `cbf_agent_steps`. It is a heuristic, not a formal guarantee.
  Quick check with the *straight-line* planner (6 seeds): agent-agent contacts 0.83 -> 0 (open, n=4), 3.0 -> 0
  (n=8), 5.2 -> 0 (obstacles, n=8), at the price of success in crowded scenes (open n=8 1.00 -> 0.83,
  obstacles n=8 0.83 -> 0.33): a safety filter without negotiation deadlocks.

## 5. Two simulation environments

1. **VMAS-convention kinematic arena + matplotlib** (`--arena kinematic`, default): numpy double-integrator or
   differential-drive robots. Layouts follow VMAS conventions; `--layout vmas` draws layouts and context frames from the
   real VMAS scenario (`sim/vmas_layout.py`, needs `pip install vmas`, **never run here**).
2. **MuJoCo** (`--arena mujoco`): the same scenarios and trackers on MuJoCo physics (`pip install mujoco`).

`python scripts/verify_sim_parity.py` runs identical scenarios and planner in both and reports success, contacts,
makespan and the median makespan ratio per cell (exit code 1 outside tolerance). The kinematic side ran here; the
MuJoCo side must be run on your machine. A full VMAS *dynamics* wrapper (force-controlled agents) was not written:
it could not be tested here, so MuJoCo is the physics-based environment and VMAS supplies layouts/frames only.

## 6. Ablation grid (one config line each)

| Question | Setting |
|---|---|
| local vs all-to-all | `arch: local` vs `paper` |
| slot embedding | `agent_pos: none` vs `learned` (paper arch) |
| neighbour source | `neighbor_source: start` vs `noisy`, `k_noise_extra: 0/1/2` |
| k | `knn_k: 1, 2, 3` (train n=4) |
| scene input | `scene_encoder: none/global/patch/both` |
| team-size sampling | `n_sampler: curriculum` vs `uniform` (n_min 1 vs 2) |
| augmentation | `augment_d4: true/false` |
| test-time add-ons | `--best-of-k {1,4,8}`, `--collision-guidance {0,0.5,1}`, `--cbf` |
| teacher | MAPPO HDF5 vs `generate_teacher_data.py` |
| train x deploy | train `n_train_max` in {2,3,4}; deploy n in {2..12} with `scripts/run_sim.py` |

## 7. Not done (decisions pending)

* The **single-agent diffusion + test-time guidance** baseline (DIFF-MA / MMD style): needed to show what joint
  training buys. Not implemented yet.
* A **fair MADiff adaptation** (same data, windows, goal conditioning).
* ORCA/RVO and attention-MAPPO baselines.
* A real VMAS dynamics arena.

## 8. Baselines added

| Baseline | How to run | What it isolates |
|---|---|---|
| Straight line (+ `--cbf`) | `run_sim.py --planner straight [--cbf]` | no reasoning / filter only |
| ORCA-style | `run_sim.py --planner orca` (`sim/orca.py`) | count-agnostic decentralised classical method (Dykstra solve, not RVO2's LP) |
| Single-agent diffusion + guidance | train `configs/single_agent_guided.yaml`, then `--collision-guidance g --best-of-k k` | what *joint* training buys over a model with zero inter-agent coupling |
| All-to-all joint diffusion (MADiff-style) | `configs/madbp_mac.yaml` with `agent_pos: none` | what local attention buys; **not** a faithful MADiff (MADiff puts attention before every decoder block) |
| Local joint diffusion (ours) | `configs/madbp_local_mac.yaml` | the proposed model |

Not implemented: attention-MAPPO, a faithful MADiff.

Quick check of the reactive baselines (kinematic arena, point robots, 10 seeds, untuned, numbers are noisy):

| planner | open n=4 / 8 | obstacles n=4 / 8 | barrier n=4 / 8 | agent-agent contacts |
|---|---|---|---|---|
| straight | 1.00 / 1.00 | 0.80 / 0.80 | 0 / 0 | 0.8-10 per episode |
| straight + `--cbf` | 1.00 / 0.83* | 0.67 / 0.33* | 0 / 0 | 0 |
| ORCA-style | 1.00 / 0.70 | 0.90 / 0.20 | 0 / 0 | 0 |

(*6 seeds.) Neither reactive baseline solves barrier scenes (no global planning), and both stall in crowds. That is a fair
description of these baselines, but it also means they are weak there: report it, and do not tune them to look worse.
ORCA needs its preferred-velocity jitter (RVO2 does the same): without it, perfectly symmetric head-ons stall.
