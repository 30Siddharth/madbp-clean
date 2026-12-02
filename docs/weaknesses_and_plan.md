# MA-DBP: weaknesses (paper + code) and a plan to train on a Mac

Sources: arXiv 2604.06598v1, the earlier anonymised draft, and a line-by-line review of
`paper-aligned` (which now also contains `exp/mps-eval-improvements`: `get_device`, the eval fixes
and the MMD stub). `cbf-roadmap` (distributed CBF stubs) and `feat/ros-validation` (merged into
`main` already) were not touched.

Status legend: **FIXED** in `paper-aligned`, **OPT** available as a flag/config, **OPEN** needs
an experiment or a decision from you. Nothing torch-related could be executed where this was
written, so every FIXED/OPT item is "implemented, not yet run"; run `scripts/smoke_mac.sh`.

---

## A. Weaknesses in the paper

### Evidence vs. claims
1. **Table I does not test the headline claim.** All methods are "trained and evaluated with the
   same number of agents". Train-small/deploy-large is only visible in Table II (an ablation, 3 train
   sizes × 2 deploy sizes) and Fig. 5. There is no zero-shot scaling comparison for the baselines
   (MAPPO trained at *n*, run at *m > n*; CLF-QP is count-agnostic and is the natural scaling baseline).
   → Add a table: train size × deploy size for MA-DBP, MAPPO, MADiff, CLF-QP/ORCA.
2. **"Large" is n ≤ 7–8** in a fixed arena. Density rises with n, so success mixes "scaling" with
   "crowding". The remark that higher goal density "makes it easier" is unsupported. → Go to 10–20
   agents and report at fixed density as well (grow the arena with √n).
3. **Success rate only.** No collision rate, minimum inter-agent distance, obstacle contacts, path
   length/makespan, jerk, or tracking error, although the method adds collision and smoothness
   losses. A planner can have 95% success and many collisions. → Report all (the new simulator
   logs them).
4. **No loss/component ablations.** Collision loss, temporal loss, boundary loss, agent-count
   embedding, masking, curriculum and the horizon sweep ("we sweep across different horizon
   lengths") are claimed but not shown. The code you originally had trained with collision weight 0,
   so a collision-loss ablation is the first thing a reviewer will ask for.
5. **Statistics.** 20 episodes per cell gives a resolution of 0.05. At p≈0.5 the per-episode standard
   error is ≈0.11, so entries like 0.47 ± 0.011 cannot be per-episode standard errors; state what
   "±" is (seeds? training runs?). One training run per setting does not capture training variance.
   → ≥100 episodes per cell, ≥3 training seeds, bootstrap CIs.
6. **Baselines are weak or unfair.** (a) MADiff is described as unable to take the goal, 0.12–0.55
   success suggests a handicapped adaptation; give it the same moving window, data and goal
   conditioning, or say it is "MADiff-style". (b) CLF-QP is a bespoke heuristic; standard decentralised
   baselines (ORCA/RVO, DWA, a CBF-QP safety filter, MPC) and a learned permutation-invariant MARL
   policy (attention/GNN MAPPO) are missing. (c) MAPPO, the *teacher*, beats MA-DBP in the harder
   scenes (barrier n=4: 0.84 vs 0.65), and MA-DBP degrades with n, so "good performance" is too strong.
7. **Training-time claim (Fig. 3).** "≈4× faster" compares MAPPO(n) with MA-DBP(n/2) where the
   MA-DBP time includes MAPPO(n/2) pre-training. It is one scenario, one hardware setup, no variance,
   and depends on how well MAPPO's training time was tuned. Report wall-clock with spread, and the
   data-collection cost separately.
8. **Dynamic team claim has no experiment.** The abstract/intro promise agents joining and leaving,
   but every table uses a fixed n. → Run add/remove episodes (the new `Event` API does this).
9. **Centralised planner.** One network sees all agents' states; MAPPO and CLF-QP are decentralised.
   State the communication assumption and the O(n²) attention cost; show planning time for large n.
10. **Real-time claim** ("0.04 s average sampling") needs the number of denoising steps, device,
    agent count and batch size next to it.
11. **No safety guarantee**, although the text says the low-level controller "ensures safety". The
    controller is never specified; success in VMAS depends on it. → Specify it (the repo now has a PD
    and a unicycle tracker) and consider a CBF filter (your `cbf-roadmap` branch).

### Method description
12. **Noise schedule vs. Algorithm 2.** Sampling starts from X^K ~ N(0, I) but training only ever sees
    noise up to the schedule's terminal level. The linear schedule used (β from 1e-5 to 2e-3, 150 steps)
    ends at ᾱ_T = 0.86: the noisiest training input is still 93% signal. Sampling from pure noise is
    far outside the training distribution (the pinned start/goal hide this for the endpoints, not the
    middle of the window). → Use a schedule that ends near zero SNR (cosine with ᾱ_T≈1e-3, now the
    default in the configs), or sample from the true terminal distribution. This is the single most
    likely reason the "from scratch" samples looked poor.
13. **Pinned straight-line sub-goals.** Algorithm 2 pins the window end to a "moving horizon goal",
    which the paper never defines. With a straight-line sub-goal behind a barrier the pinned end is
    inside or behind the obstacle and the model is forced through it; reaching the goal is then partly
    by construction, and obstacle/barrier results depend on how sub-goals are produced, not only on the
    diffusion model. → Define the rule; compare (i) pinned sub-goal, (ii) free end with the final goal
    as conditioning only (`condition_on: final` + `pin_goal: false`), (iii) planner-provided waypoints.
14. **"Latent diffusion" is a misnomer.** There is no autoencoder; diffusion runs in trajectory space and
    the axial module is an encoder in front of the denoiser (applied to the *noisy* input).
15. **Permutation/size generalisation vs. learned embeddings.** Learned agent-slot positional embeddings
    and a learned `Embed(n_a)` table have rows that are never trained for n > n_train_max, which
    contradicts "all embeddings have the same dimension so it works for any n". Pure self-attention is
    permutation-equivariant; the learned slot embedding breaks that. → Drop the slot PE (`agent_pos: none`)
    or randomise slots in training (now done), and feed n as a number, not a table lookup (now done).
16. **Architecture text ≠ implementation.** Paper: BatchNorm + ReLU + max-pool U-Net. Code: GroupNorm,
    SiLU, strided conv, FiLM residual blocks, bottleneck self-attention. Describe what you run.
17. **Equation typos.** P E_temp(X^K) vs X^k in Eq. 1; Eq. 5 is called L_dir in the text and L_acc in the
    arXiv version; Eq. 7 index sets are undefined; Algorithm 2 line 3 is garbled ("UNet(, t, c)") and
    the loop runs T−1…1 (never reaches step 0); x̂0 should divide by √ᾱ_t; state that sampling is DDIM
    (η=0) with a stride, and how many steps.
18. **Curriculum text** ("increases linearly every 1000·n_train_max epochs") cannot be literal for the
    run lengths used. Give E, stage length and n_curr(e) explicitly.
19. **Data.** The dataset is MAPPO rollouts (~94% success): are failed episodes filtered? Obstacle
    coordinates are needed for Eq. 7 but are not in the stored data (only the frame). Train/test split is
    random layouts from one distribution; unseen obstacle layouts are not tested. The "n-agent" training
    data in the Na=4 file is the first k agents of 4-agent episodes, whose paths already avoid the
    missing agents — say so.
20. **Dynamics.** Agents are holonomic point masses; "dynamic settings" means a changing *number* of
    agents, not dynamic obstacles. Reword, and note the planner is position-only (no velocities).

## B. Weaknesses in the code you had / the first clean rewrite

| # | Issue | Status |
|---|---|---|
| 1 | Axial pre-processor bypassed in training (`input_proj`) but used at sampling | FIXED |
| 2 | Collision loss weight 0 (paper: 0.1) | FIXED |
| 3 | U-Net `.view` scrambled the time/feature axes; later `.view` failed on non-contiguous (MPS) tensors | FIXED (`permute+reshape`, all `.view`→`.reshape`) |
| 4 | Frames /255 at inference but not in training (BatchNorm statistics mismatch) | FIXED (`to_unit_range`) |
| 5 | Agent-count embedding indexed with the batch max; fixed-slot pose MLP | FIXED |
| 6 | `TrainConfig` mutable dataclass default crashes on Python ≥ 3.11 | FIXED |
| 7 | `DataLoader` workers can't pickle the collate closure / HDF5 handle on macOS | FIXED |
| 8 | Robots sinking into obstacles in the arena (stale push-out directions) | FIXED |
| 9 | Linear schedule ends at 86% signal; sampling from N(0, I) | OPT: `schedule: cosine`, `max_noise_ratio: 30` (now default). The trainer warns when ᾱ_T is large |
| 10 | x̂0 = (x−√(1−ᾱ)ε)/√ᾱ explodes at the noisiest steps with a near-zero-SNR schedule, so geometric losses there are noise | FIXED: aux losses only where ᾱ_t ≥ `aux_alpha_min` (0.1) and x̂0 clamped to ±2 |
| 11 | No EMA of weights (standard for diffusion sampling quality) | OPT: `ema_decay: 0.999`; planner loads EMA |
| 12 | No validation loss, no resume, no wall-clock budget | FIXED: `val_every`, `--resume`, `--max-minutes`, rolling `*_last.pth` |
| 13 | Pinned end-point goal conditioning | OPT: `condition_on: final`, `pin_goal: false` |
| 14 | Training sub-goal = expert window end; evaluation sub-goal = straight line capped at the mean window displacement (train/test mismatch) | OPEN: ablate (item A13) |
| 15 | Context image is frame 0 only (stale at later windows; agents' initial positions drawn in it) | OPEN: ablate with/without image; re-render the current frame |
| 16 | Normalisation is per-axis (`3σ`) while collision distances use the mean scale | minor; use one isotropic scale if your arena is not square |
| 17 | Every optimiser step sees correlated windows from the same episodes | OPT: `windows_per_batch` samples a subset |
| 18 | MuJoCo arena, VMAS layout provider, all torch code never executed by me | OPEN: `scripts/smoke_mac.sh` |

---

## C. Plan: train on a Mac

**Why not the paper config as is.** The paper used an RTX 3090 for 2000 epochs. At `hid=128` the
U-Net alone is ≈39 M parameters (≈10 M at `hid=64`, ≈2.5 M at `hid=32`), and the trainer takes one
optimiser step per window (T=40, H=8 → 5 per batch). Apple's MPS backend is typically several times
slower than a 3090 for this kind of model, and `num_workers` > 0 is fragile with HDF5 on macOS. A
faithful 2000-epoch run is therefore probably impractical on a laptop; the plan below scales the
*cost*, not the method, and keeps the curriculum and loss weights.

Time = `s/iter × windows/batch × (episodes / batch) × epochs`. Do not guess; measure it (step 2).

### Step 0 — set up (10 min)
```bash
git clone https://github.com/30Siddharth/madbp-clean.git && cd madbp-clean
git checkout paper-aligned
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,mujoco]"
```
### Step 1 — smoke test (≈10 min). Gate: all steps pass.
```bash
bash scripts/smoke_mac.sh          # tests, toy data, benchmark, train+resume, sim eval, MuJoCo demo
```
If it fails, paste the last 30 lines. This also tells you whether MPS works for every op
(`PYTORCH_ENABLE_MPS_FALLBACK=1` is set for you; slow fallbacks are printed as warnings).

### Step 2 — benchmark your machine on your dataset size
```bash
python scripts/benchmark_train.py --device auto --hid 64 128 --batch-size 8 16 \
       --agents 4 --img 64 --episodes <N_train_episodes> --epochs 300
```
Pick the largest `hid`/`batch_size` whose "hours for run" fits (≤ ~12 h is comfortable overnight).
Set `--img` to your dataset's frame size.

### Step 3 — pilot (≤ 1–2 h). Gate: the loss behaves and samples look sane.
Edit `h5_path` in `configs/madbp_mac.yaml`, then:
```bash
madbp-train --config configs/madbp_mac.yaml --epochs 40 --max-minutes 90
tensorboard --logdir runs
```
Check: `eps` (noise MSE) decreases, validation loss tracks training loss, the `[warn]` terminal-signal
line is absent (cosine schedule), collision loss > 0 early and decreasing. Then sample with
`python scripts/run_sim.py --planner madbp --checkpoint checkpoints/madbp_mac_last.pth --arena kinematic
--kinds open --n-agents 2 --seeds 5 --steps 50 --video-dir results/pilot --n-videos 3` and watch the videos.

### Step 4 — the real run (overnight, resumable)
```bash
madbp-train --config configs/madbp_mac.yaml --max-minutes 480     # stops cleanly and prints the resume command
madbp-train --config configs/madbp_mac.yaml --resume checkpoints/madbp_mac_last.pth
```
Defaults: 300 epochs, +1 agent every 40 epochs up to 4, EMA, 2 random windows per batch.
If you have access to any CUDA box (even a rented GPU for a few hours), run the *same* config there
with `hid: 128`, `epochs: 2000`; the checkpoint loads on the Mac for evaluation and videos.

### Step 5 — evaluate (cheap, runs fine on the Mac)
```bash
python scripts/run_sim.py --planner madbp --checkpoint checkpoints/madbp_mac_last.pth --arena mujoco \
   --robot point --kinds open obstacles barrier --n-agents 2 4 6 8 10 --seeds 50 --out results/madbp.csv
python scripts/run_sim.py --planner straight --arena mujoco --robot point --kinds open obstacles barrier \
   --n-agents 2 4 6 8 10 --seeds 50 --out results/straight.csv        # baseline: straight line + tracker
```
Then `--robot diffdrive` and `--dynamic` for the feasibility and dynamic-team results, and
`--video-dir` for figures.

### Step 6 — the ablations that make the paper defensible (each is one config/flag)
| Question | Run |
|---|---|
| Does the schedule fix matter? | `schedule: linear` vs `cosine` (same seed) |
| Is the pinned sub-goal doing the work? | `condition_on: final` + `--no-pinning-cap` and `pin_goal: false` |
| Are the losses needed? | set `collision`/`temporal`/`boundary` weights to 0 one at a time |
| Axial attention / agent PE / count table | `agent_pos: none`, `count_encoder: table`, remove preprocessor (needs a flag) |
| Window size | `horizon: 6, 8, 10, 12` (paper claims a sweep) |
| Zero-shot scaling | train n_train_max ∈ {2, 3, 4}; evaluate n ∈ {2…10}; straight-line, CLF-QP, MAPPO as references |
| Seeds | ≥3 training seeds per cell, ≥100 eval episodes |

### Suggested order if time is short
1. Step 1 → 3 (schedule + smoke + pilot).
2. One 4-agent run (step 4) and the scaling sweep n = 2…10 (step 5) — this alone tests the paper's thesis.
3. The sub-goal ablation (A13) and the collision-loss ablation (A4) — the two most likely reviewer attacks.
4. Everything else.

## D. Edits I'd make to the paper (all consistent with what the code now does)
* Describe the U-Net you actually use; drop "latent".
* State the noise schedule, ᾱ_T, DDIM steps, EMA, and fix Algorithm 2 (loop bounds, x̂0 formula).
* Define the sub-goal rule and the low-level controller; list the sim parameters (dt, speed/acceleration
  limits, radius 0.05, d_min 0.1).
* Replace Table I with train-size × deploy-size tables; add collisions/min-distance/jerk columns and CIs.
* Add the dynamic add/remove experiment and the zero-shot-scaling baselines.
* Say "centralised planner" and give planning time vs. n.
