# evaluation (benchmark)

This folder holds the LIBERO benchmark tools and some helper scripts.
The model comparison of the parcel task uses robot runs (phase 03).

| File | Purpose |
|---|---|
| `libero_speed_eval.py` | LIBERO speed test: action chunks against B-spline, with the `lerobot-eval` protocol |
| `watch_libero.py` | Watch one LIBERO episode in a window (both cameras) |
| `queue_libero_speed.sh`, `queue_libero_gaps.sh`, `queue_libero_e0002.sh` | The LIBERO runs of the write-up, with no operator |
| `inspect_heap.py` | One recorded heap: videos, marks, schedule and demo quality |
| `home_scan.py` | Episodes that start or end away from the home pose |
| `offline_eval.py`, `offline_eval_b.py`, `box_fit_test.py` | Model loaders and grasp finders that other scripts use (`finetuning/`) |

## LIBERO

1. Make the environment: a copy of the `lerobot` env with LIBERO (see
   the README, "Standard Benchmark: LIBERO").
2. Set the rendering backend:

   ```bash
   export MUJOCO_GL=egl
   ```

3. Run the speed test (4 suites x 10 tasks x 10 episodes for each
   speed):

   ```bash
   python -m parcel_vla.evaluation.libero_speed_eval \
     --policy lerobot/smolvla_libero --name smolvla --speeds 1 1.5 2
   ```

4. For the planning-delay test, add `--latency 0.2`. For another seed,
   add `--seed 2000`.
5. Watch one episode:

   ```bash
   python -m parcel_vla.evaluation.watch_libero --suite libero_spatial \
     --task-id 0
   ```

The runner writes one row for each episode to
`outputs/libero/speed_eval/episodes.csv`, and a summary with 95 %
Wilson intervals to `summary.csv`. A second start skips the episodes
that are done. The results are in
[`docs/writeup.md`](../../docs/writeup.md#standard-benchmark-libero).

## Helpers

```bash
python -m parcel_vla.evaluation.home_scan ~/.cache/huggingface/lerobot/Low101/parcel-sort-b
```
