#!/usr/bin/env bash
# LIBERO speed test, unattended (run from the lerobot root):
#   1. wait until the running lerobot-eval baseline ends
#   2. train SmolVLA-BSP from lerobot/smolvla_libero (smoke test first;
#      action expert only: the full-VLM recipe does not fit in 6 GB)
#   3. libero_speed_eval.py: smolvla at 1x / 1.5x / 2x
#   4. libero_speed_eval.py: smolvla_bsp at 1x / 1.5x / 2x
# A step that is done is skipped, so a second start continues.
# Start (blocks sleep and the lid switch while it runs):
#   systemd-inhibit --what=sleep:idle:handle-lid-switch --why="LIBERO" \
#     nohup bash outputs/portfolio/parcel_vla/evaluation/queue_libero_speed.sh \
#     > outputs/libero/queue.out 2>&1 &
set -uo pipefail

PY=${PY:-$HOME/miniforge3/envs/lerobot/bin/python}
PY_SIM=${PY_SIM:-$HOME/miniforge3/envs/lerobot-libero/bin/python}
STEPS=${STEPS:-20000}
RUN=outputs/train/smolvla_bsp_libero_$((STEPS / 1000))k
TARGETS=outputs/portfolio/parcel_vla/bsp/targets_lerobot_libero_e0.025.npz
RENAME='{"observation.images.image": "observation.images.camera1",
 "observation.images.image2": "observation.images.camera2"}'
OUT=outputs/libero/speed_eval
LOG=outputs/libero/queue.log
export MUJOCO_GL=egl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

note() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
fail() { note "$*"; exit 1; }

note "queue start"
while pgrep -f "bin/lerobot-eval" >/dev/null; do sleep 60; done
note "GPU free"

train() {
  "$PY" -m parcel_vla.bsp.train_bsp --policy smolvla \
    --dataset lerobot/libero --init lerobot/smolvla_libero \
    --targets "$TARGETS" --rename "$RENAME" --batch 12 --workers 8 \
    --warmup 500 --decay "$STEPS" --expert-only "$@"
}

if [ ! -e "$RUN/checkpoints/0$STEPS" ]; then
  note "smoke test"
  train --smoke --out /tmp/bsp_libero_smoke > outputs/libero/smoke.log 2>&1 \
    || fail "smoke test failed (outputs/libero/smoke.log)"
  note "train $RUN ($STEPS steps)"
  train --steps "$STEPS" --save-freq 5000 --out "$RUN" > "$RUN.log" 2>&1
  [ -e "$RUN/checkpoints/0$STEPS" ] || fail "training failed ($RUN.log)"
fi

note "speed eval: smolvla"
"$PY_SIM" -m parcel_vla.evaluation.libero_speed_eval \
  --policy lerobot/smolvla_libero --name smolvla --speeds 1 1.5 2 \
  --out "$OUT" > outputs/libero/speed_smolvla.log 2>&1 \
  || note "smolvla eval failed"

note "speed eval: smolvla_bsp"
"$PY_SIM" -m parcel_vla.evaluation.libero_speed_eval \
  --policy "$RUN/checkpoints/last/pretrained_model" --name smolvla_bsp \
  --speeds 1 1.5 2 --out "$OUT" > outputs/libero/speed_smolvla_bsp.log 2>&1 \
  || note "smolvla_bsp eval failed"

note "queue end: $OUT/summary.csv"
