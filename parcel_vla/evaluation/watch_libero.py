"""Watch a policy in LIBERO, live (ffplay window, both cameras).

Same policy loading, speed rule and processors as libero_speed_eval.py.
Left: the front camera (agentview). Right: the wrist camera.

  MUJOCO_GL=egl python -m parcel_vla.evaluation.watch_libero \
    --policy lerobot/smolvla_libero --suite libero_spatial --task-id 0
  --save run.mp4 also writes the video.
"""

import argparse
import subprocess

import numpy as np
import torch

from lerobot.envs.configs import LiberoEnv
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import NEW_ROLLOUT_OPTION, preprocess_observation
from lerobot.utils.constants import ACTION

from parcel_vla.evaluation.libero_speed_eval import (
    MOVE, REPLAN, is_success, load_policy, plan)


def images(obs):
    """The two camera images of a raw LIBERO observation, upright."""
    pix = obs["pixels"]
    cams = [np.asarray(pix[k])[0] for k in ("image", "image2") if k in pix]
    return np.concatenate([c[::-1, ::-1] for c in cams], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="lerobot/smolvla_libero")
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--save", default=None, help="also write this mp4")
    args = ap.parse_args()

    policy, pre, post, bsp = load_policy(args.policy, "cuda")
    env_cfg = LiberoEnv(task=args.suite, task_ids=[args.task_id])
    env = make_env(env_cfg, n_envs=1)[args.suite][args.task_id]
    env_pre, env_post = make_env_pre_post_processors(
        env_cfg=env_cfg, policy_cfg=policy.config)
    task = list(env.call("task_description"))[0]
    print(f"task: {task}", flush=True)

    obs, _ = env.reset(seed=[args.seed],
                       options={NEW_ROLLOUT_OPTION: True})
    h, w = images(obs).shape[:2]
    cmd = ["ffplay", "-loglevel", "error", "-autoexit", "-window_title",
           f"{args.suite} {args.task_id}: {task}", "-f", "rawvideo",
           "-pixel_format", "rgb24", "-video_size", f"{w}x{h}",
           "-framerate", "20", "-"]
    view = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    rec = None
    if args.save:
        rec = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
             "-pixel_format", "rgb24", "-video_size", f"{w}x{h}",
             "-framerate", "20", "-i", "-", "-pix_fmt", "yuv420p",
             args.save], stdin=subprocess.PIPE)

    for ep in range(args.episodes):
        if ep:
            obs, _ = env.reset(seed=[args.seed + ep],
                               options={NEW_ROLLOUT_OPTION: True})
        policy.reset()
        max_steps = env.call("_max_episode_steps")[0]
        traj, u, used, gripper, ok = None, 0.0, 0.0, -1.0, False
        for step in range(max_steps):
            frame = np.ascontiguousarray(images(obs)).tobytes()
            for p in (view, rec):
                if p is not None and p.poll() is None:
                    p.stdin.write(frame)
            if traj is None or used >= REPLAN or u > traj.end:
                o = preprocess_observation(obs)
                o["task"] = [task]
                traj = plan(policy, post, bsp, pre(env_pre(o)), gripper)
                u, used = traj.start, 0.0
            a = np.array(traj(u), dtype=np.float32)
            gripper = float(a[MOVE])
            a[:MOVE] *= args.speed
            act = env_post({ACTION: torch.from_numpy(a[None])})[ACTION]
            obs, _, term, trunc, info = env.step(np.asarray(act.cpu()))
            u, used = u + args.speed, used + args.speed
            ok = ok or is_success(info)
            if np.asarray(term)[0] or np.asarray(trunc)[0]:
                break
        print(f"episode {ep}: {'success' if ok else 'fail'} after "
              f"{step + 1} steps", flush=True)
    for p in (view, rec):
        if p is not None:
            p.stdin.close()
            p.wait()
    env.close()


if __name__ == "__main__":
    main()
