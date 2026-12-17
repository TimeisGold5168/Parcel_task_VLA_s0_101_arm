#!/usr/bin/env bash
# LIBERO add-on: SmolVLA-BSP with the paper's fit tolerance (0.002), the
# same recipe as smolvla_bsp (20k steps, action expert only), 1x speed
# test with seed 1000 (paired with the earlier runs). Waits for the other
# LIBERO queues. Run from the lerobot root:
#   systemd-inhibit --what=sleep:idle:handle-lid-switch --why="LIBERO" \
#     nohup bash outputs/portfolio/parcel_vla/evaluation/queue_libero_e0002.sh \
#     > outputs/libero/e0002.out 2>&1 &
set -uo pipefail

PY=${PY:-$HOME/miniforge3/envs/lerobot/bin/python}
PY_SIM=${PY_SIM:-$HOME/miniforge3/envs/lerobot-libero/bin/python}
BSP=outputs/portfolio/parcel_vla/bsp
RUN=outputs/train/smolvla_bsp_libero_e0002_20k
RENAME='{"observation.images.image": "observation.images.camera1",
 "observation.images.image2": "observation.images.camera2"}'
LOG=outputs/libero/e0002.log
export MUJOCO_GL=egl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

note() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
fail() { note "$*"; exit 1; }

note "e0002 queue start"
while pgrep -f "queue_libero_gaps|train_bsp|libero_speed_eval" \
    >/dev/null; do sleep 60; done

if [ ! -e "$RUN/checkpoints/020000" ]; then
  note "train $RUN"
  "$PY" -m parcel_vla.bsp.train_bsp --policy smolvla \
    --dataset lerobot/libero --init lerobot/smolvla_libero \
    --targets "$BSP/targets_lerobot_libero_e0.002.npz" \
    --rename "$RENAME" --batch 12 --workers 8 --warmup 500 \
    --decay 20000 --expert-only --steps 20000 --save-freq 10000 \
    --out "$RUN" > "$RUN.log" 2>&1
  [ -e "$RUN/checkpoints/020000" ] || fail "training failed ($RUN.log)"
fi

note "eval smolvla_bsp_e0002 1x seed 1000"
"$PY_SIM" -m parcel_vla.evaluation.libero_speed_eval \
  --policy "$RUN/checkpoints/last/pretrained_model" \
  --name smolvla_bsp_e0002 --speeds 1 --seed 1000 \
  --out outputs/libero/speed_eval \
  > outputs/libero/eval_smolvla_bsp_e0002.log 2>&1 || note "eval failed"
note "e0002 queue end"
