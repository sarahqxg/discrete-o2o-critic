"""
Reference returns for the normalized score in the WIND experiment (LunarLander-v3 only).

The calm references (datasets/<env>/reference_returns.json) are not meaningful under wind, so the two ends
of the 0-100 scale are measured again in the windy env (owner decision 2026-12-07):

    J_random_wind  mean return of the complete episodes of a uniform-random policy, 300k env steps,
                   collection seed 20000 (exactly as the calm J_random: generate_offline_datasets.collect)
    J_expert_wind  greedy return of the SAME expert policy as the calm J_expert (pure-online seed 0,
                   converged checkpoint, no LayerNorm) evaluated in wind: 100 episodes, eval seed 10000
                   (the calm J_expert used that checkpoint's 10-episode eval; 100 episodes reduce noise)

Wind level = --wind-power P (turbulence = P x ddqn_shared.TURBULENCE_PER_WIND; Gymnasium default 15 / 1.5).

Output: code/runs/wind_reference_<P>/LunarLander-v3/reference_returns.json

Run:
    python compute_wind_reference_returns.py --wind-power 15
"""

import argparse
import json
import os

import numpy as np
import torch

import ddqn_shared as shared
from generate_offline_datasets import collect, COLLECTION_SEEDS


# ======================================================================================
# SECTION 1: PARAMETERS
# ======================================================================================

ENV_NAME = "LunarLander-v3"
RANDOM_STEPS = 300_000                      # same as the calm random dataset (= offline steps)
EXPERT_EPISODES = 100
EXPERT_EVAL_SEED = 0 + shared.EVAL_SEED_OFFSET   # seed 0's eval seed, as the calm J_expert


# ======================================================================================
# SECTION 2: MAIN
# ======================================================================================

def main():
    parser = argparse.ArgumentParser(description="Windy reference returns.")
    parser.add_argument("--wind-power", type=float, required=True)
    wind = parser.parse_args().wind_power
    output = os.path.join(shared.ARTIFACT_ROOT, f"wind_reference_{wind:g}", ENV_NAME,
                          "reference_returns.json")
    torch.set_num_threads(1)
    with open(os.path.join(shared.ARTIFACT_ROOT, "datasets", ENV_NAME, "reference_returns.json")) as f:
        calm = json.load(f)
    with open(os.path.join(shared.ARTIFACT_ROOT, "pure_online", ENV_NAME, "seed_0",
                           "summary.json")) as f:
        expert_step = json.load(f)["steps_to_converge"]
    checkpoint = os.path.join(shared.ARTIFACT_ROOT, "pure_online", ENV_NAME, "seed_0", "checkpoints",
                              f"q_step_{expert_step:07d}.pt")

    env = shared.make_env(ENV_NAME, wind=wind)
    num_actions = env.action_space.n

    # --- J_random_wind ------------------------------------------------------------------
    _, random_returns = collect(env, RANDOM_STEPS, COLLECTION_SEEDS["random"], num_actions)
    j_random = float(np.mean(random_returns))
    print(f"J_random_wind {j_random:.1f} ({len(random_returns)} complete episodes)  "
          f"[calm {calm['J_random']:.1f}]")

    # --- J_expert_wind ------------------------------------------------------------------
    q_network = shared.load_q_network(checkpoint, env.observation_space.shape[0], num_actions)
    result = shared.evaluate_greedy(q_network, env, EXPERT_EPISODES, EXPERT_EVAL_SEED)
    j_expert = float(result["eval_return_mean"])
    print(f"J_expert_wind {j_expert:.1f} (+- {result['eval_return_std']:.1f}, {EXPERT_EPISODES} episodes)  "
          f"[calm {calm['J_expert']:.1f}]")
    env.close()

    os.makedirs(os.path.dirname(output), exist_ok=True)
    shared.save_json({
        "env_name": ENV_NAME,
        "wind_power": wind,
        "turbulence_power": wind * shared.TURBULENCE_PER_WIND,
        "J_random": j_random,
        "J_random_source": f"mean return of {len(random_returns)} complete uniform-random episodes in "
                           f"wind ({RANDOM_STEPS} steps, seed {COLLECTION_SEEDS['random']})",
        "J_expert": j_expert,
        "J_expert_source": f"greedy return in wind of pure-online seed 0 checkpoint {expert_step} "
                           f"({EXPERT_EPISODES} episodes, seed {EXPERT_EVAL_SEED})",
        "calm_reference": calm,
    }, output)
    print(f"written {output}")


if __name__ == "__main__":
    main()
