"""
Pure offline Double DQN + CQL on each offline dataset (coursework configuration 1).

For every (env, dataset, seed): train on the fixed dataset only, with no environment interaction,
then evaluate the frozen greedy policy. Comparison candidate for the O2O arms.

    Loss      = Huber Double DQN TD loss + CQL_ALPHA * mean(logsumexp_a Q(s,a) - Q(s,a_data))
    CQL_ALPHA = 1.0 for every dataset and env (Kumar et al. 2020, discrete setting; d3rlpy default)
    Network   = MLP [256, 256] with LayerNorm (ddqn_shared.LAYER_NORM; without it the critic diverged
                on LunarLander medium / medium-replay, see CLAUDE.md section 2)
    Backbone  = shared Zoo settings (lr 6.3e-4, batch 128, clip 10); the target network is copied
                every 250 GRADIENT steps (there are no env steps offline).

The number of offline gradient steps is decided after the pure-online run (CLAUDE.md section 7),
so --offline-steps has NO default and must be given.

Input : code/runs/<dataset-tag>/<env>/<dataset>.npz
Output: code/runs/<tag>/<env>/<dataset>/seed_<seed>/
    config.json         every parameter used
    train_log.csv       TD loss, CQL penalty, mean Q every LOG_PERIOD gradient steps
    eval.csv            greedy evaluation (10 episodes + Q-estimation error) every 5k gradient steps
    offline_final.pt    final Q-network, target network and Adam state (the O2O arms can start
                        from this; WSRL keeps the optimizer state)
    summary.json        final numbers; a run with summary.json is skipped on restart

Run:
    python train_pure_offline.py --offline-steps 100000
    python train_pure_offline.py --offline-steps 100000 --envs Acrobot-v1 --datasets expert --seeds 0
"""

import argparse
import os
import time

import torch

import ddqn_shared as shared


# ======================================================================================
# SECTION 1: PARAMETERS OF THIS SCRIPT (shared DDQN values live in ddqn_shared.py)
# ======================================================================================

ENV_NAMES = ["LunarLander-v3", "Acrobot-v1"]
DATASET_NAMES = ["random", "medium", "expert", "medium-expert", "medium-replay"]
SEEDS = [0, 1, 2, 3, 4]
OFFLINE_EVAL_PERIOD = shared.EVAL_PERIOD   # greedy evaluation every 5k GRADIENT steps
LOG_PERIOD = 1_000                         # training-loss row every 1k gradient steps


# ======================================================================================
# SECTION 2: ONE RUN
# ======================================================================================

def train_one(env_name, dataset_name, seed, offline_steps, dataset_root, output_root):
    folder = os.path.join(output_root, env_name, dataset_name, f"seed_{seed}")
    summary_path = os.path.join(folder, "summary.json")
    if os.path.exists(summary_path):
        print(f"[skip] {env_name} {dataset_name} seed {seed}: summary exists")
        return
    dataset_path = os.path.join(dataset_root, env_name, f"{dataset_name}.npz")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"{dataset_path} missing: run generate_offline_datasets.py first.")
    os.makedirs(folder, exist_ok=True)

    # --- Setup ---------------------------------------------------------------------------
    shared.seed_everything(seed)
    eval_env = shared.make_env(env_name)
    observation_size = eval_env.observation_space.shape[0]
    num_actions = eval_env.action_space.n
    eval_seed = seed + shared.EVAL_SEED_OFFSET

    offline_buffer = shared.load_dataset_buffer(dataset_path)
    q_network, target_network, optimizer = shared.build_q_networks(observation_size, num_actions)
    train_logger = shared.CsvLogger(os.path.join(folder, "train_log.csv"))
    eval_logger = shared.CsvLogger(os.path.join(folder, "eval.csv"))

    shared.save_json({
        "script": "train_pure_offline.py",
        "env_name": env_name,
        "dataset": dataset_name,
        "dataset_path": os.path.relpath(dataset_path, shared.ARTIFACT_ROOT),
        "dataset_size": offline_buffer.size,
        "seed": seed,
        "eval_seed": eval_seed,
        "offline_gradient_steps": offline_steps,
        "offline_eval_period": OFFLINE_EVAL_PERIOD,
        "torch_version": torch.__version__,
        "shared": shared.shared_config(),
    }, os.path.join(folder, "config.json"))

    def evaluate(gradient_step):
        result = shared.evaluate_greedy(q_network, eval_env, shared.EVAL_EPISODES, eval_seed)
        eval_logger.log({
            "gradient_step": gradient_step,
            "eval_return_mean": result["eval_return_mean"],
            "eval_return_std": result["eval_return_std"],
            "eval_length_mean": result["eval_length_mean"],
            "q_error_mean": result["q_error_mean"],
            "q_error_abs_mean": result["q_error_abs_mean"],
        })
        return result

    evaluate(0)
    start_time = time.time()
    final_eval = None

    # --- Offline training loop: gradient steps on the fixed dataset only -------------------
    for gradient_step in range(1, offline_steps + 1):
        batch = offline_buffer.sample(shared.BATCH_SIZE)
        losses = shared.double_dqn_update(q_network, target_network, optimizer, batch,
                                          cql_alpha=shared.CQL_ALPHA)
        if gradient_step % shared.TARGET_UPDATE_INTERVAL == 0:
            shared.hard_update(target_network, q_network)

        if gradient_step % LOG_PERIOD == 0:
            train_logger.log({"gradient_step": gradient_step, **losses})

        if gradient_step % OFFLINE_EVAL_PERIOD == 0 or gradient_step == offline_steps:
            final_eval = evaluate(gradient_step)
            print(f"[{env_name} {dataset_name} s{seed}] step {gradient_step:>7}  "
                  f"eval {final_eval['eval_return_mean']:8.1f}  td {losses['td_loss']:.3f}  "
                  f"cql {losses['cql_penalty']:.3f}  q {losses['q_mean']:.1f}  "
                  f"{time.time() - start_time:5.0f}s")

    # --- Save the final offline model (Q, target, optimizer) --------------------------------
    torch.save({
        "q_network": q_network.state_dict(),
        "target_network": target_network.state_dict(),
        "optimizer": optimizer.state_dict(),
        "gradient_step": offline_steps,
    }, os.path.join(folder, "offline_final.pt"))

    shared.save_json({
        "env_name": env_name,
        "dataset": dataset_name,
        "seed": seed,
        "offline_gradient_steps": offline_steps,
        "final_eval_return_mean": final_eval["eval_return_mean"],
        "final_eval_return_std": final_eval["eval_return_std"],
        "final_q_error_mean": final_eval["q_error_mean"],
        "wall_clock_seconds": round(time.time() - start_time, 1),
    }, summary_path)
    train_logger.close()
    eval_logger.close()
    eval_env.close()


# ======================================================================================
# SECTION 3: MAIN (sweep over envs, datasets and seeds)
# ======================================================================================

def main():
    parser = argparse.ArgumentParser(description="Pure offline DDQN + CQL on each dataset.")
    parser.add_argument("--offline-steps", type=int, required=True,
                        help="offline gradient steps (decided after the pure-online run)")
    parser.add_argument("--envs", nargs="+", default=ENV_NAMES)
    parser.add_argument("--datasets", nargs="+", default=DATASET_NAMES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--dataset-tag", default="datasets")
    parser.add_argument("--tag", default="pure_offline")
    args = parser.parse_args()

    torch.set_num_threads(1)
    dataset_root = os.path.join(shared.ARTIFACT_ROOT, args.dataset_tag)
    output_root = shared.run_folder(args.tag)
    for env_name in args.envs:
        for dataset_name in args.datasets:
            for seed in args.seeds:
                train_one(env_name, dataset_name, seed, args.offline_steps, dataset_root,
                          output_root)


if __name__ == "__main__":
    main()
