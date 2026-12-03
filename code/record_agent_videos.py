"""
Visual check (CLAUDE.md section 9, item 5): record agents acting, as animated GIFs.

For every (arm, env, dataset, seed) three moments are recorded, each as ONE greedy episode:
    end_of_offline   the pure-offline model (offline_final.pt); identical for all three arms, so it
                     is recorded once per (env, dataset, seed) under videos/end_of_offline/
    end_of_warmup    end_of_warmup.pt of the O2O run (OPT-style: after Q_on pre-training, κ = 0.1)
    final            final.pt of the O2O run (OPT-style: mixed Q with κ at the last online step)
The episode uses the run's evaluation seed (seed + 10000), so it is the same start state as the
first greedy evaluation episode of that run. Each frame carries a caption (moment, step, return).

GIFs are written with Pillow (no extra dependency). To keep files small, frames are downscaled
(SCALE) and only every FRAME_STRIDE-th frame is kept. Existing GIFs are skipped.

Output: code/runs/videos/end_of_offline/<env>/<dataset>/seed_<n>.gif
        code/runs/videos/<arm>/<env>/<dataset>/seed_<n>/{end_of_warmup,final}.gif

Run:
    python record_agent_videos.py                                   # everything that exists
    python record_agent_videos.py --envs Acrobot-v1 --datasets expert --seeds 0
    python record_agent_videos.py --moments final --arms opt_style
"""

import argparse
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

import ddqn_shared as shared
from o2o_opt_style import MixedQ, kappa_at


# ======================================================================================
# SECTION 1: PARAMETERS
# ======================================================================================

ENV_NAMES = ["LunarLander-v3", "Acrobot-v1"]
DATASET_NAMES = ["random", "medium", "expert", "medium-expert", "medium-replay"]
ARMS = ["std_warmup", "wsrl_style", "opt_style"]
MOMENTS = ["end_of_offline", "end_of_warmup", "final"]
SEEDS = [0, 1, 2, 3, 4]
SCALE = 0.5                       # frame size factor (LunarLander 600x400 -> 300x200)
FRAME_STRIDE = 2                  # keep every 2nd env step
FPS = 25                          # playback speed of the GIF (after striding)

ROOT = shared.ARTIFACT_ROOT
VIDEO_ROOT = os.path.join(ROOT, "videos")


# ======================================================================================
# SECTION 2: LOADING THE POLICY OF ONE MOMENT
# ======================================================================================

def policy_for(arm, env_name, dataset, seed, moment, observation_size, num_actions):
    """Return (q-like module used greedily, description) or (None, reason) if the file is missing."""
    if moment == "end_of_offline":
        path = os.path.join(ROOT, "pure_offline", env_name, dataset, f"seed_{seed}",
                            "offline_final.pt")
    else:
        path = os.path.join(ROOT, "o2o", arm, env_name, dataset, f"seed_{seed}", f"{moment}.pt")
    if not os.path.exists(path):
        return None, f"missing {os.path.relpath(path, ROOT)}"
    state = torch.load(path, map_location=shared.DEVICE)

    def build(weights):
        q = shared.QNetwork(observation_size, num_actions).to(shared.DEVICE)
        q.load_state_dict(weights)
        q.eval()
        return q

    if "q_network" in state:                              # offline model, Std, WSRL
        return build(state["q_network"]), "Q"
    q_off, q_on = build(state["q_off"]), build(state["q_on"])   # OPT-style
    step = shared.WARMUP_STEPS if moment == "end_of_warmup" else shared.O2O_ONLINE_BUDGET[env_name]
    kappa = kappa_at(step, env_name)
    return MixedQ(q_off, q_on, kappa), f"mixed Q, kappa {kappa:.2f}"


# ======================================================================================
# SECTION 3: RECORDING ONE EPISODE
# ======================================================================================

def record(q_network, env_name, seed, caption, path):
    env = shared.make_env(env_name, render_mode="rgb_array")
    observation, _ = env.reset(seed=seed + shared.EVAL_SEED_OFFSET)
    frames, episode_return, step, done = [], 0.0, 0, False
    while True:
        if step % FRAME_STRIDE == 0 or done:
            frame = Image.fromarray(env.render())
            frame = frame.resize((int(frame.width * SCALE), int(frame.height * SCALE)))
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, frame.width, 14), fill=(255, 255, 255))
            draw.text((3, 1), f"{caption} | t={step} | return={episode_return:.0f}",
                      fill=(40, 40, 40))
            frames.append(frame.convert("P", palette=Image.ADAPTIVE))
        if done:
            break
        action = shared.greedy_action(q_network, observation)
        observation, reward, terminated, truncated, _ = env.step(action)
        episode_return += reward
        step += 1
        done = terminated or truncated
    env.close()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=int(1000 / FPS), loop=0, optimize=True)
    return episode_return, step


# ======================================================================================
# SECTION 4: MAIN
# ======================================================================================

def main():
    parser = argparse.ArgumentParser(description="Record greedy episodes as GIFs.")
    parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    parser.add_argument("--envs", nargs="+", default=ENV_NAMES)
    parser.add_argument("--datasets", nargs="+", default=DATASET_NAMES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--moments", nargs="+", default=MOMENTS, choices=MOMENTS)
    args = parser.parse_args()
    torch.set_num_threads(1)

    written = skipped = missing = 0
    for env_name in args.envs:
        probe = shared.make_env(env_name)
        observation_size, num_actions = probe.observation_space.shape[0], probe.action_space.n
        probe.close()
        for dataset in args.datasets:
            for seed in args.seeds:
                jobs = []
                if "end_of_offline" in args.moments:
                    jobs.append((None, "end_of_offline", os.path.join(
                        VIDEO_ROOT, "end_of_offline", env_name, dataset, f"seed_{seed}.gif")))
                for arm in args.arms:
                    for moment in ("end_of_warmup", "final"):
                        if moment in args.moments:
                            jobs.append((arm, moment, os.path.join(
                                VIDEO_ROOT, arm, env_name, dataset, f"seed_{seed}", f"{moment}.gif")))
                for arm, moment, path in jobs:
                    if os.path.exists(path):
                        skipped += 1
                        continue
                    q_network, info = policy_for(arm or "std_warmup", env_name, dataset, seed,
                                                 moment, observation_size, num_actions)
                    if q_network is None:
                        missing += 1
                        continue
                    caption = f"{arm or 'offline'} {dataset} s{seed} {moment}"
                    ret, steps = record(q_network, env_name, seed, caption, path)
                    written += 1
                    print(f"{os.path.relpath(path, ROOT)}  return {ret:.1f}  steps {steps}  ({info})")
    print(f"\nwritten {written}, skipped (exist) {skipped}, not available yet {missing}")


if __name__ == "__main__":
    main()
