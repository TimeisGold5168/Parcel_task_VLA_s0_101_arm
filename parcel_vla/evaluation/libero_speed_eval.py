"""LIBERO speed test: SmolVLA (action chunk) against SmolVLA-BSP.

Closed-loop success rate on the four standard suites, with the protocol
of lerobot-eval (same env, processors, seeds = --seed + episode, fixed
initial states, success from the env). Only the action execution is
new, and the same rule applies to both policies:

  demo time u (in dataset actions) advances by --speed per env step;
  action = f(u), where f is the linear interpolation of the predicted
  chunk (SmolVLA) or the predicted B-spline (SmolVLA-BSP);
  dims 0-5 (end-effector movement per step) are scaled by the speed,
  dim 6 (gripper) is not; the env clips the action to [-1, 1];
  a new plan after every 10 demo actions (n_action_steps of
  lerobot/smolvla_libero), or at the end of a B-spline segment;
  an invalid B-spline (knots too close) holds one step and plans again
  (counted in bad_plans).
--latency S: the env does not wait for a plan. For round(S * env fps)
steps the old plan goes on (no movement after its end); then the new
plan starts at the point of those steps. --seed sets the first episode
seed (lerobot-eval protocol); runs with other seeds or latencies are
new rows.

At speed 1 the chunk policy runs exactly as in lerobot-eval. The
simulator pauses while the policy plans, so this tests the motion only,
not the planning time. One CSV row per episode; a second start skips
the episodes that are done.

  MUJOCO_GL=egl python -m parcel_vla.evaluation.libero_speed_eval \
    --policy lerobot/smolvla_libero --name smolvla --speeds 1 1.5 2
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import NEW_ROLLOUT_OPTION, preprocess_observation
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.constants import ACTION

from parcel_vla.bsp.bspline import make_spline, segment_range
from parcel_vla.bsp.segment import predict_segment

RENAME = {"observation.images.image": "observation.images.camera1",
          "observation.images.image2": "observation.images.camera2"}
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
REPLAN = 10
MOVE = 6


def resolve(path):
    if Path(path).exists():
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(path))


def load_policy(path, device):
    d = resolve(path)
    cfg = PreTrainedConfig.from_pretrained(d)
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(d, config=cfg)
    policy.to(device).eval()
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=str(d),
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": RENAME}})
    meta = d / "bsp.json"
    bsp = json.loads(meta.read_text()) if meta.exists() else None
    return policy, pre, post, bsp


class Chunk:
    """Linear interpolation of an action chunk, u in actions."""

    def __init__(self, a):
        self.a, self.start, self.end = a, 0.0, float(len(a) - 1)

    def __call__(self, u):
        u = min(max(u, 0.0), self.end)
        i = int(np.floor(u))
        j = min(i + 1, len(self.a) - 1)
        f = u - i
        return (1 - f) * self.a[i] + f * self.a[j]


class Curve:
    """One predicted B-spline segment, u in actions from now."""

    def __init__(self, params, degree):
        self.spl = make_spline(params, degree)
        t0, t1 = segment_range(params, degree)
        self.end = t1 - 1e-6
        self.start = min(max(0.0, t0), self.end)
        self.t0 = t0

    def __call__(self, u):
        return self.spl(min(max(u, self.t0), self.end))


class Hold:
    """Stand-in for an invalid B-spline segment (knots too close to
    build a curve): no movement, gripper unchanged, plan again next
    step."""

    start = end = 0.0

    def __init__(self, gripper):
        self.gripper = gripper

    def __call__(self, u):
        a = np.zeros(MOVE + 1)
        a[MOVE] = self.gripper
        return a


def plan(policy, post, bsp, obs, gripper):
    with torch.inference_mode():
        if bsp is not None:
            p = post(predict_segment(policy, obs))[0]
            try:
                return Curve(p.float().cpu().numpy(), bsp["degree"])
            except ValueError:
                return Hold(gripper)
        a = post(policy.predict_action_chunk(obs))[0]
        return Chunk(a.float().cpu().numpy())


def is_success(info):
    if "final_info" in info:
        fi = info["final_info"]
        if isinstance(fi, dict):
            return bool(np.asarray(fi.get("is_success", [False]))[0])
        return any(isinstance(x, dict) and x.get("is_success") for x in fi)
    if "is_success" in info:
        return bool(np.asarray(info["is_success"])[0])
    return False


def episode(env, policy, pre, post, env_pre, env_post, bsp, speed, seed,
            delay=0):
    """delay: env steps that a plan takes. The env keeps running: the old
    plan goes on (no movement after its end) and the new plan starts at
    the point of the steps that passed. delay 0 = the env waits."""
    policy.reset()
    obs, info = env.reset(seed=[seed], options={NEW_ROLLOUT_OPTION: True})
    max_steps = env.call("_max_episode_steps")[0]
    traj, u, used, plans, step, success = None, 0.0, 0.0, 0, 0, False
    gripper, bad, pending = -1.0, 0, None
    while step < max_steps:
        need = traj is None or used >= REPLAN or u > traj.end
        if need and pending is None:
            o = preprocess_observation(obs)
            o["task"] = list(env.call("task_description"))
            new = plan(policy, post, bsp, pre(env_pre(o)), gripper)
            plans += 1
            bad += isinstance(new, Hold)
            pending = [new, delay]
        if pending is not None and pending[1] <= 0:
            traj = pending[0]
            u = traj.start + delay * speed
            used, pending = delay * speed, None
        if traj is None or u > traj.end:
            a = np.zeros(MOVE + 1, dtype=np.float32)
            a[MOVE] = gripper
        else:
            a = np.array(traj(u), dtype=np.float32)
        gripper = float(a[MOVE])
        if pending is not None:
            pending[1] -= 1
        a[:MOVE] *= speed
        act = env_post({ACTION: torch.from_numpy(a[None])})[ACTION]
        obs, _, term, trunc, info = env.step(np.asarray(act.cpu()))
        u, used, step = u + speed, used + speed, step + 1
        success = success or is_success(info)
        if bool(np.asarray(term)[0]) or bool(np.asarray(trunc)[0]):
            break
    return success, step, plans, bad


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="Hub id or folder")
    ap.add_argument("--name", required=True)
    ap.add_argument("--speeds", type=float, nargs="+", default=[1.0])
    ap.add_argument("--suites", nargs="+", default=SUITES)
    ap.add_argument("--task-ids", type=int, nargs="+", default=None)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--latency", type=float, default=0.0,
                    help="planning time in s; the env keeps running for "
                    "round(latency * env fps) steps (0 = env waits)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="outputs/libero/speed_eval")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv = out / "episodes.csv"
    done = set()
    if csv.exists():
        d = pd.read_csv(csv)
        done = set(zip(d.model, d.speed, d.suite, d.task_id, d.seed,
                       d.latency))

    policy, pre, post, bsp = load_policy(args.policy, args.device)
    print(f"{args.name}: {'B-spline' if bsp else 'chunk'} policy "
          f"{args.policy}", flush=True)
    for suite in args.suites:
        env_cfg = LiberoEnv(task=suite, task_ids=args.task_ids)
        delay = int(round(args.latency * env_cfg.fps))
        envs = make_env(env_cfg, n_envs=1)[suite]
        env_pre, env_post = make_env_pre_post_processors(
            env_cfg=env_cfg, policy_cfg=policy.config)
        for task_id, env in envs.items():
            for speed in args.speeds:
                for ep in range(args.episodes):
                    key = (args.name, speed, suite, task_id,
                           args.seed + ep, args.latency)
                    if key in done:
                        continue
                    t = time.time()
                    ok, steps, plans, bad = episode(
                        env, policy, pre, post, env_pre, env_post, bsp,
                        speed, args.seed + ep, delay)
                    row = dict(model=args.name, speed=speed, suite=suite,
                               task_id=task_id, episode=ep,
                               seed=args.seed + ep, success=int(ok),
                               steps=steps, plans=plans,
                               seconds=round(time.time() - t, 1),
                               bad_plans=bad, latency=args.latency)
                    pd.DataFrame([row]).to_csv(
                        csv, mode="a", header=not csv.exists(),
                        index=False)
                    print(row, flush=True)
            env.close()

    d = pd.read_csv(csv)
    rows = []
    keys = ["model", "latency", "speed", "suite"]
    for (m, lat, s, suite), g in d.groupby(keys):
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append(dict(model=m, latency=lat, speed=s, suite=suite, n=n,
                         seeds=g.seed.sub(g.episode).nunique(),
                         success=round(100 * k / n, 1),
                         ci_lo=round(lo, 1), ci_hi=round(hi, 1),
                         steps=round(g.steps.mean(), 1),
                         bad_plans=int(g.bad_plans.sum())))
    s = pd.DataFrame(rows)
    s.to_csv(out / "summary.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
