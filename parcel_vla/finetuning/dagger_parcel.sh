#!/usr/bin/env bash
# DAgger (human in the loop) corrections for a dataset B policy.
#
#   bash parcel_vla/finetuning/dagger_parcel.sh <model> <n> [tag]
#
#   model  smolvla_b (RTC flags below) | diffusion_b |
#          smolvla_b_fb (box + far edge, CKPT_STEP default 010000)
#   REPO=Low101/... records to another dataset
#   n      correction episodes to record in this session
#   tag    failure type, log only: far_edge, on_table, black_box,
#          box_stack (one box on another box: take the top box first)
#
# The policy drives the follower. Only the corrections are recorded:
# each correction (Tab to Tab) is one episode of
#   ~/.cache/huggingface/lerobot/Low101/rollout_dagger_parcel_b
# with intervention=True. Later sessions add episodes (resume).
# Keys (global, X11; the terminal or any window can have the focus):
#   Space = pause the policy. The leader arm moves to the follower pose.
#   Tab   = start the correction: the leader is free, the follower
#           copies it, frames are recorded. Tab again = stop and save.
#   Space = give control back to the policy (from pause).
#   Esc   = end the session.
# Correction rule: start from the bad state, finish the parcel (grasp,
# flip if the label is up, release label down, exit push), go back to
# the ready pose, then Tab. The demos end at the ready pose, and in
# the pause the follower does not copy the leader.
# Reset: there is no timed reset. After the save, the robot holds its
# pose and the policy is stopped; place the next parcel, then Space.
# To reset after a policy success, Space (pause) first.
# SESSION_TIME (s, default 3600, includes the resets) limits the session.
set -euo pipefail

MODEL=${1:?model: smolvla_b or diffusion_b}
N=${2:?number of corrections}
TAG=${3:-}
TASK="sort the parcel so the label faces down and push it off the table"
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../env.sh"

EXTRA=()
case "$MODEL" in
  smolvla_b|smolvla_b_fb)
    POLICY=$TRAIN/smolvla_parcel_b_80k/checkpoints/last/pretrained_model
    [ "$MODEL" = smolvla_b_fb ] && POLICY=$TRAIN/smolvla_parcel_b_fb_15k/\
checkpoints/${CKPT_STEP:-010000}/pretrained_model
    MAP='{"observation.images.top": "observation.images.camera1",'
    MAP+=' "observation.images.wrist": "observation.images.camera2",'
    MAP+=' "observation.images.side": "observation.images.camera3"}'
    EXTRA=(--rename_map="$MAP"
           --inference.type=rtc --inference.rtc.execution_horizon=10
           --inference.queue_threshold=30)
    export SMOOTH=${SMOOTH:-7} FREEZE=${FREEZE:-1}
    export RTC_EXACT_DELAY=${RTC_EXACT_DELAY:-1} COMPILE=${COMPILE:-default}
    ;;
  diffusion_b)
    POLICY=$TRAIN/diffusion_parcel_b_80k/checkpoints/last/pretrained_model
    EXTRA=(--policy.noise_scheduler_type=DDIM
           --policy.num_inference_steps="${STEPS:-10}")
    ;;
  *) echo "unknown model $MODEL"; exit 1 ;;
esac
POLICY=${POLICY_PATH:-$POLICY}
export PREVIEW_LABEL="DAgger $MODEL ${TAG}"

need_devices "$(top_cam)" "$WRIST_CAM" "$SIDE_CAM" "$FOLLOWER_PORT" \
  "$LEADER_PORT"
CAMERAS=$(parcel_cameras 848)

REPO=${REPO:-$HF_USER/rollout_dagger_parcel_b}
ROOT=$LEROBOT_HOME/$REPO
RESUME=false
BEFORE=0
[ -f "$ROOT/meta/info.json" ] && BEFORE=$("$PY" -c "import json, sys; \
print(json.load(open(sys.argv[1]))['total_episodes'])" "$ROOT/meta/info.json")
# resume only a dataset with saved episodes; a folder without them is
# a stopped first session that recording cannot continue
if [ "$BEFORE" -gt 0 ]; then
  RESUME=true
elif [ -e "$ROOT" ]; then
  echo "$ROOT has no saved episodes (stopped first session?)."
  echo "Move it away, then start again."
  exit 1
fi

echo "DAgger $MODEL: $N corrections, tag=${TAG:-none}, resume=$RESUME"
echo "dataset: $ROOT ($BEFORE episodes now)"
echo "Space = pause, Tab = correct (Tab again = save), Esc = end"
read -rp "Robot at home, heap built? Press Enter to start. "

STATUS=0
"$PY" -m parcel_vla.robot.rollout_mixed \
  --strategy.type=dagger \
  --strategy.num_episodes="$N" \
  --strategy.record_autonomous=false \
  --policy.path="$POLICY" \
  "${EXTRA[@]}" \
  --robot.type=so101_follower \
  --robot.port="$FOLLOWER_PORT" \
  --robot.id=my_follower_arm \
  --robot.num_read_retries=10 \
  --robot.cameras="$CAMERAS" \
  --teleop.type=so101_leader \
  --teleop.port="$LEADER_PORT" \
  --teleop.id=my_leader_arm \
  --teleop.num_read_retries=10 \
  --task="$TASK" \
  --duration="${SESSION_TIME:-3600}" \
  --dataset.repo_id="$REPO" \
  --dataset.root="$ROOT" \
  --dataset.single_task="$TASK" \
  --dataset.num_episodes="$N" \
  --dataset.push_to_hub=false \
  --dataset.streaming_encoding=true \
  --dataset.encoder_queue_maxsize=150 \
  --display_data=false \
  --resume="$RESUME" || STATUS=$?

AFTER=$BEFORE
[ -f "$ROOT/meta/info.json" ] && AFTER=$("$PY" -c "import json, sys; \
print(json.load(open(sys.argv[1]))['total_episodes'])" "$ROOT/meta/info.json")
LOG=$ROOT/dagger_log.csv
if [ "$AFTER" -gt "$BEFORE" ]; then
  [ -f "$LOG" ] || echo "time,model,checkpoint,episodes,tag" > "$LOG"
  echo "$(date +%F_%T),$MODEL,${POLICY#"$TRAIN"/},$BEFORE-$((AFTER - 1)),\
$TAG" >> "$LOG"
fi
echo "saved $((AFTER - BEFORE)) corrections (exit $STATUS) to $ROOT"
[ -f "$LOG" ] && column -s, -t < "$LOG"
