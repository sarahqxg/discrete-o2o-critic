"""
Pure online Double DQN from scratch (coursework configuration 2).

Trains until convergence, i.e. the mean return of the last 100 GREEDY evaluation episodes (the last
10 evaluations x 10 episodes, every 5k env steps; the step-0 evaluation is excluded) reaches the
Gymnasium threshold (LunarLander-v3: 200, Acrobot-v1: -100), with a hard cap of 500k env steps.
(Changed 2026-12-03 from a rule on epsilon-greedy training episodes, which LunarLander with
epsilon = 0.1 barely reaches even when the greedy policy has solved the task.)

Saved per (env, seed) under code/runs/pure_online/<env>/seed_<seed>/:
    config.json                 every parameter used
    checkpoints/q_step_*.pt     Q weights at step 0, every 5k env steps, and at the final step
                                (behaviour policies for the offline datasets; seed 0 is used)
    transitions/*.npz           EVERY transition, in 5k-step chunks (for the medium-replay dataset)
    train_episodes.csv          one row per training episode (epsilon-greedy)
    eval.csv                    greedy evaluation every 5k env steps (+ Q-estimation error)
    summary.json                converged or not, steps to converge, final numbers
A run whose summary.json exists is skipped, so an interrupted sweep can simply be restarted.

Hyperparameters come from ddqn_shared.py (RL Baselines3 Zoo tuned DQN).

Run:
    python train_pure_online.py                                  # both envs, seeds 0-4
    python train_pure_online.py --envs Acrobot-v1 --seeds 0
    python train_pure_online.py --max-steps 2000 --tag smoke     # quick smoke test
    python train_pure_online.py --envs LunarLander-v3 --wind-power 15 --tag pure_online_wind_15
"""

import argparse
import collections
import os
import time

import numpy as np
import torch

import ddqn_shared as shared


# ======================================================================================
# SECTION 1: PARAMETERS OF THIS SCRIPT (shared DDQN values live in ddqn_shared.py)
# ======================================================================================

ENV_NAMES = ["LunarLander-v3", "Acrobot-v1"]
SEEDS = [0, 1, 2, 3, 4]
MAX_ENV_STEPS = 500_000           # hard cap if the convergence rule is never met
LOG_PERIOD = 5_000                # console progress every this many env steps


# ======================================================================================
# SECTION 2: ONE RUN
# ======================================================================================

def train_one_seed(env_name, seed, max_env_steps, output_root, extra_checkpoint_period=None,
                   wind=None):
    """extra_checkpoint_period: also save Q weights every this many env steps (weights only, no
    eval, no RNG use), e.g. 1000 for the dataset seed so the medium checkpoint can be located."""
    folder = os.path.join(output_root, env_name, f"seed_{seed}")
    summary_path = os.path.join(folder, "summary.json")
    if os.path.exists(summary_path):
        print(f"[skip] {env_name} seed {seed}: {summary_path} exists")
        return
    os.makedirs(folder, exist_ok=True)
    checkpoint_folder = os.path.join(folder, "checkpoints")

    # --- Setup ---------------------------------------------------------------------------
    shared.seed_everything(seed)
    env = shared.make_env(env_name, wind=wind)
    eval_env = shared.make_env(env_name, wind=wind)
    observation_size = env.observation_space.shape[0]
    num_actions = env.action_space.n
    threshold = shared.ENV_THRESHOLDS[env_name]
    eval_seed = seed + shared.EVAL_SEED_OFFSET

    q_network, target_network, optimizer = shared.build_q_networks(
        observation_size, num_actions, layer_norm=shared.PURE_ONLINE_LAYER_NORM)
    replay_buffer = shared.ReplayBuffer(shared.REPLAY_BUFFER_SIZE, observation_size)
    transition_log = shared.TransitionLog(os.path.join(folder, "transitions"))
    episode_logger = shared.CsvLogger(os.path.join(folder, "train_episodes.csv"))
    eval_logger = shared.CsvLogger(os.path.join(folder, "eval.csv"))

    config = {
        "script": "train_pure_online.py",
        "env_name": env_name,
        "seed": seed,
        "eval_seed": eval_seed,
        "max_env_steps": max_env_steps,
        "convergence_threshold": threshold,
        "extra_checkpoint_period": extra_checkpoint_period,
        "wind": bool(wind),
        "wind_power": wind,
        "turbulence_power": wind * shared.TURBULENCE_PER_WIND if wind else None,
        "torch_version": torch.__version__,
        "shared": shared.shared_config(),
    }
    shared.save_json(config, os.path.join(folder, "config.json"))

    def evaluate_and_checkpoint(env_step):
        """Greedy evaluation + Q checkpoint + flush of the transition log."""
        result = shared.evaluate_greedy(q_network, eval_env, shared.EVAL_EPISODES, eval_seed)
        eval_logger.log({
            "env_step": env_step,
            "eval_return_mean": result["eval_return_mean"],
            "eval_return_std": result["eval_return_std"],
            "eval_length_mean": result["eval_length_mean"],
            "q_error_mean": result["q_error_mean"],
            "q_error_abs_mean": result["q_error_abs_mean"],
        })
        shared.save_q_checkpoint(q_network, checkpoint_folder, env_step)
        transition_log.flush()
        return result

    # --- Step 0: untrained network ---------------------------------------------------------
    last_eval = evaluate_and_checkpoint(0)

    recent_returns = collections.deque(maxlen=shared.TRAIN_AVERAGE_WINDOW)
    recent_evals = collections.deque(maxlen=shared.CONVERGENCE_EVALS)
    observation, _ = env.reset(seed=seed)
    episode_return, episode_length, episode_index = 0.0, 0, 0
    converged, steps_to_converge = False, None
    last_losses = {}
    start_time = time.time()
    env_step = 0

    # --- Training loop --------------------------------------------------------------------
    for env_step in range(1, max_env_steps + 1):
        epsilon = shared.linear_epsilon(
            env_step - 1,
            shared.PURE_ONLINE_EPSILON_START,
            shared.PURE_ONLINE_EPSILON_END,
            shared.PURE_ONLINE_EPSILON_DECAY_STEPS,
        )
        action = shared.epsilon_greedy_action(q_network, observation, epsilon, num_actions)
        next_observation, reward, terminated, truncated, _ = env.step(action)

        replay_buffer.add(observation, action, reward, next_observation, terminated)
        transition_log.add(observation, action, reward, next_observation, terminated, truncated,
                           env_step)
        episode_return += reward
        episode_length += 1
        observation = next_observation

        # Zoo: train every 4 env steps with 4 gradient steps (learning_starts = 0).
        if env_step % shared.TRAIN_FREQUENCY == 0:
            for _ in range(shared.GRADIENT_STEPS):
                batch = replay_buffer.sample(shared.BATCH_SIZE)
                last_losses = shared.double_dqn_update(q_network, target_network, optimizer, batch)

        # Zoo: hard target copy every 250 env steps.
        if env_step % shared.TARGET_UPDATE_INTERVAL == 0:
            shared.hard_update(target_network, q_network)

        # --- End of a training episode: log it (the training average is NOT the stop rule) --
        if terminated or truncated:
            episode_index += 1
            recent_returns.append(episode_return)
            moving_average = float(np.mean(recent_returns))
            episode_logger.log({
                "episode": episode_index,
                "env_step": env_step,
                "return": episode_return,
                "length": episode_length,
                "epsilon": epsilon,
                "moving_avg_100": moving_average,
            })
            observation, _ = env.reset()
            episode_return, episode_length = 0.0, 0

        # --- Every 5k steps: greedy eval + checkpoint, then test the convergence rule --------
        if (extra_checkpoint_period and env_step % extra_checkpoint_period == 0
                and env_step % shared.CHECKPOINT_PERIOD != 0):
            shared.save_q_checkpoint(q_network, checkpoint_folder, env_step)

        if env_step % shared.CHECKPOINT_PERIOD == 0:
            last_eval = evaluate_and_checkpoint(env_step)
            recent_evals.append(last_eval["eval_return_mean"])
            if (len(recent_evals) == shared.CONVERGENCE_EVALS
                    and np.mean(recent_evals) >= threshold):
                converged, steps_to_converge = True, env_step

        if env_step % LOG_PERIOD == 0:
            avg = np.mean(recent_returns) if recent_returns else float("nan")
            print(f"[{env_name} s{seed}] step {env_step:>7}  eps {epsilon:.3f}  "
                  f"episodes {episode_index}  avg100 {avg:8.1f}  "
                  f"td {last_losses.get('td_loss', float('nan')):.3f}  "
                  f"{time.time() - start_time:6.0f}s")

        if converged:
            break

    # --- Final step: checkpoint + evaluation (unless just done on a 5k boundary) ----------
    if env_step % shared.CHECKPOINT_PERIOD != 0:
        final_eval = evaluate_and_checkpoint(env_step)
    else:
        final_eval = last_eval   # this step was just evaluated and checkpointed

    summary = {
        "env_name": env_name,
        "seed": seed,
        "converged": converged,
        "steps_to_converge": steps_to_converge,
        "final_env_step": env_step,
        "episodes": episode_index,
        "convergence_rule": "mean of last 10 greedy evals (100 episodes) >= threshold",
        "final_greedy_avg_last_10_evals": float(np.mean(recent_evals)) if recent_evals else None,
        "final_train_moving_avg_100": float(np.mean(recent_returns)) if recent_returns else None,
        "final_eval_return_mean": final_eval["eval_return_mean"],
        "wall_clock_seconds": round(time.time() - start_time, 1),
    }
    shared.save_json(summary, summary_path)
    episode_logger.close()
    eval_logger.close()
    env.close()
    eval_env.close()

    status = f"CONVERGED at step {steps_to_converge}" if converged else \
        f"NOT converged within {max_env_steps} steps"
    print(f"[{env_name} s{seed}] {status}; final greedy eval {final_eval['eval_return_mean']:.1f}; "
          f"{summary['wall_clock_seconds']}s")


# ======================================================================================
# SECTION 3: MAIN (sweep over envs and seeds)
# ======================================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--envs", nargs="+", default=ENV_NAMES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--max-steps", type=int, default=MAX_ENV_STEPS)
    parser.add_argument("--extra-checkpoint-period", type=int, default=None,
                        help="also save Q weights every N env steps (e.g. 1000 for the dataset seed)")
    parser.add_argument("--tag", default="pure_online",
                        help="output folder name under code/runs/ (use e.g. 'smoke' for tests)")
    parser.add_argument("--wind-power", type=float, default=None,
                        help="LunarLander with wind of this power (turbulence = power x "
                             "ddqn_shared.TURBULENCE_PER_WIND)")
    args = parser.parse_args()

    # One thread per run: tiny MLPs gain nothing from more, and runs can go in parallel.
    torch.set_num_threads(1)
    output_root = shared.run_folder(args.tag)
    for env_name in args.envs:
        for seed in args.seeds:
            train_one_seed(env_name, seed, args.max_steps, output_root,
                           args.extra_checkpoint_period, wind=args.wind_power)


if __name__ == "__main__":
    main()
