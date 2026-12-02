#!/usr/bin/env bash
# End-to-end smoke test (no real data, ~5-10 min on a laptop). Stops at the first failure.
#   bash scripts/smoke_mac.sh            # then paste the output if something fails
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_ENABLE_MPS_FALLBACK=1
OUT=results/smoke; mkdir -p "$OUT" data

echo "== 1. unit tests =="
python -m pytest -x -q tests

echo "== 2. toy dataset =="
python scripts/make_toy_dataset.py --out data/toy.h5 --episodes 48 --agents 4 --steps 40

echo "== 3. benchmark (this machine) =="
python scripts/benchmark_train.py --device auto --hid 64 --batch-size 8 --iters 5 --episodes 48 --epochs 3

echo "== 4. train 4 epochs, then resume 2 more (exercises EMA / validation / checkpoint / resume) =="
python - <<'PY'
import yaml
c = yaml.safe_load(open("configs/madbp_mac.yaml"))
c.update(h5_path="data/toy.h5", run_name="smoke", out_dir="results/smoke/ckpt", epochs=4, batch_size=8,
         save_every=2, stage_epochs=1, val_every=2, val_batches=2, hid=32, num_workers=0)
yaml.safe_dump(c, open("results/smoke/toy.yaml", "w"))
PY
madbp-train --config results/smoke/toy.yaml
madbp-train --config results/smoke/toy.yaml --resume results/smoke/ckpt/smoke_last.pth --epochs 6

echo "== 5. closed-loop evaluation with the freshly trained (garbage) model =="
python scripts/run_sim.py --planner madbp --checkpoint results/smoke/ckpt/smoke_last.pth --device cpu \
    --arena kinematic --robot diffdrive --kinds obstacles --n-agents 4 --seeds 2 --steps 10 \
    --video-dir results/smoke/videos --n-videos 1 --out results/smoke/sim.csv

echo "== 5b. scalable-local: train the local-attention / ego-context variant, deploy with CBF + best-of-K =="
python - <<'PY'
import yaml
c = yaml.safe_load(open("configs/madbp_local_mac.yaml"))
c.update(h5_path="data/toy.h5", run_name="smoke_local", out_dir="results/smoke/ckpt", epochs=3, batch_size=8,
         save_every=1, val_every=1, val_batches=2, hid=32, num_workers=0, knn_k=2, scene_encoder="both")
yaml.safe_dump(c, open("results/smoke/toy_local.yaml", "w"))
PY
madbp-train --config results/smoke/toy_local.yaml
python scripts/run_sim.py --planner madbp --checkpoint results/smoke/ckpt/smoke_local_last.pth --device cpu \
    --arena kinematic --kinds obstacles --n-agents 6 --seeds 2 --steps 10 --cbf --best-of-k 3 \
    --collision-guidance 0.5 --out results/smoke/sim_local.csv

echo "== 5c. simulator parity (kinematic vs MuJoCo; kinematic only if mujoco is missing) =="
python scripts/verify_sim_parity.py --seeds 3 --n-agents 2 4

echo "== 6. MuJoCo demo (skipped if mujoco is missing) =="
python -c "import mujoco" 2>/dev/null && python scripts/demo_mujoco.py --robot diffdrive --kind obstacles --out results/smoke/mujoco_demo.mp4 \
    || echo "mujoco not installed - skipped"

echo "ALL SMOKE STEPS PASSED"
