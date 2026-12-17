#!/usr/bin/env bash
# LIBERO gap runs after queue_libero_speed.sh (run from the lerobot root):
#   1. two new SmolVLA-BSP variants (action expert only):
#      smolvla_bsp_40k  - 40k steps, targets e0.025 (longer training)
#      smolvla_bsp_e005 - 20k steps, targets e0.05  (smoother fit)
#   2. seed 1000 speed test (1x / 1.5x / 2x) of both variants
#   3. choose the best B-spline variant. Rule fixed before the results:
#      highest mean success over the 3 speeds (seed 1000, no latency),
#      ties: fewer invalid segments. All variants stay in the report.
#   4. planning-delay test (--latency 0.2: the robot SmolVLA-BSP plan
#      time) of smolvla and the chosen variant, seed 1000
#   5. seeds 2000 and 3000 of smolvla and the chosen variant
# A step that is done is skipped, so a second start continues.
# Start:
#   systemd-inhibit --what=sleep:idle:handle-lid-switch --why="LIBERO" \
#     nohup bash outputs/portfolio/parcel_vla/evaluation/queue_libero_gaps.sh \
#     > outputs/libero/gaps.out 2>&1 &
set -uo pipefail

PY=${PY:-$HOME/miniforge3/envs/lerobot/bin/python}
PY_SIM=${PY_SIM:-$HOME/miniforge3/envs/lerobot-libero/bin/python}
BSP=outputs/portfolio/parcel_vla/bsp
RENAME='{"observation.images.image": "observation.images.camera1",
 "observation.images.image2": "observation.images.camera2"}'
OUT=outputs/libero/speed_eval
LOG=outputs/libero/gaps.log
export MUJOCO_GL=egl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

note() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
fail() { note "$*"; exit 1; }

note "gaps queue start"
while pgrep -f "bin/lerobot-eval|train_bsp|libero_speed_eval" \
    >/dev/null; do sleep 60; done

[ -e "$BSP/targets_lerobot_libero_e0.05.npz" ] || \
  "$PY" -m parcel_vla.bsp.make_targets --dataset lerobot/libero \
    --max-error 0.05 >> "$LOG" 2>&1 || fail "targets e0.05 failed"

# train <run folder> <steps> <targets>
train() {
  local run=$1 steps=$2 targets=$3
  [ -e "$run/checkpoints/0$steps" ] && return 0
  note "train $run ($steps steps, $(basename "$targets"))"
  "$PY" -m parcel_vla.bsp.train_bsp --policy smolvla \
    --dataset lerobot/libero --init lerobot/smolvla_libero \
    --targets "$targets" --rename "$RENAME" --batch 12 --workers 8 \
    --warmup 500 --decay "$steps" --expert-only --steps "$steps" \
    --save-freq 10000 --out "$run" > "$run.log" 2>&1
  [ -e "$run/checkpoints/0$steps" ] || fail "training failed ($run.log)"
}

LAST=checkpoints/last/pretrained_model
declare -A CKPT=(
  [smolvla]=lerobot/smolvla_libero
  [smolvla_bsp]=outputs/train/smolvla_bsp_libero_20k/$LAST
  [smolvla_bsp_40k]=outputs/train/smolvla_bsp_libero_40k/$LAST
  [smolvla_bsp_e005]=outputs/train/smolvla_bsp_libero_e005_20k/$LAST
)

# evaluate <name> <seed> <latency>
evaluate() {
  local name=$1 seed=$2 lat=$3
  note "eval $name seed $seed latency $lat"
  "$PY_SIM" -m parcel_vla.evaluation.libero_speed_eval \
    --policy "${CKPT[$name]}" --name "$name" --speeds 1 1.5 2 \
    --seed "$seed" --latency "$lat" --out "$OUT" \
    > "outputs/libero/eval_${name}_s${seed}_l${lat}.log" 2>&1 \
    || note "eval $name seed $seed latency $lat failed"
}

train outputs/train/smolvla_bsp_libero_40k 40000 \
  "$BSP/targets_lerobot_libero_e0.025.npz"
train outputs/train/smolvla_bsp_libero_e005_20k 20000 \
  "$BSP/targets_lerobot_libero_e0.05.npz"

evaluate smolvla_bsp_40k 1000 0.0
evaluate smolvla_bsp_e005 1000 0.0

BEST=$("$PY" - "$OUT/episodes.csv" <<'EOF'
import sys
import pandas as pd
d = pd.read_csv(sys.argv[1])
bsp = d.model.str.startswith("smolvla_bsp")
d = d[(d.latency == 0) & (d.seed < 2000) & bsp]
s = d.groupby("model").agg(rate=("success", "mean"),
                           bad=("bad_plans", "sum"), n=("success", "size"))
s = s[s.n == 1200].sort_values(["rate", "bad"], ascending=[False, True])
print(s.index[0])
EOF
)
[ -n "$BEST" ] || fail "no complete B-spline variant to choose"
note "best B-spline variant (seed 1000, mean over speeds): $BEST"
echo "$BEST" > "$OUT/best_bsp.txt"

for name in smolvla "$BEST"; do evaluate "$name" 1000 0.2; done
for seed in 2000 3000; do
  for name in smolvla "$BEST"; do evaluate "$name" "$seed" 0.0; done
done
note "gaps queue end: $OUT/summary.csv"
