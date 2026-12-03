"""
Build the five offline datasets per environment from the pure-online run of ONE seed (seed 0).

    random         uniform random actions
    medium         checkpoint whose NORMALIZED score is nearest 50 (halfway random<->expert), scored
                   with the epsilon-greedy (0.1) COLLECTION policy over 100 episodes, among the
                   checkpoints saved BEFORE the first greedy 10-episode eval that reached the env
                   threshold; acts epsilon-greedy (0.1). (Greedy scoring was rejected: partially
                   trained greedy Acrobot policies get stuck in loops that epsilon breaks.)
    expert         converged (final) checkpoint, acting epsilon-greedy (eps = 0.1)
    medium-expert  50/50 mix: first half of medium + first half of expert
    medium-replay  every logged transition of the pure-online run up to the medium checkpoint

Definitions follow D4RL (Fu et al. 2020) for medium-replay / medium-expert; the collection epsilon
follows Schweighofer et al. 2022 and Xiao et al. 2025 (PORL). See CLAUDE.md section 4.

Dataset size (random / medium / expert / medium-expert) = number of offline gradient steps, which is
decided after the pure-online run, so --size has NO default and must be given.
medium-replay has whatever size the logged run gives up to the medium checkpoint.

Input : code/runs/<source-tag>/<env>/seed_<source-seed>/  (summary.json, checkpoints/, transitions/)
Output: code/runs/<output-tag>/<env>/<dataset>.npz + <dataset>.json (metadata)
        code/runs/<output-tag>/<env>/reference_returns.json  (J_random, J_expert for normalized score)
Fields in every .npz: observations, actions, rewards, next_observations, terminals, timeouts.
`terminals` = 1 only for true termination; `timeouts` = 1 where an episode was cut (time limit, or
the dataset ended mid-episode). Existing datasets are skipped unless --overwrite.

Run:
    python generate_offline_datasets.py --size 100000
    python generate_offline_datasets.py --size 100000 --envs Acrobot-v1
"""

import argparse
import glob
import json
import os

import numpy as np
import torch

import ddqn_shared as shared


# ======================================================================================
# SECTION 1: PARAMETERS OF THIS SCRIPT
# ======================================================================================

ENV_NAMES = ["LunarLander-v3", "Acrobot-v1"]
SOURCE_SEED = 0                   # datasets come from this seed's pure-online run (D4RL style)
COLLECTION_EPSILON = shared.DATASET_EPSILON   # 0.1 for the checkpoint-based datasets
# Each dataset is collected with its own env seed, so they are reproducible and independent.
COLLECTION_SEEDS = {"random": 20_000, "medium": 20_001, "expert": 20_002}
DATASET_NAMES = ["random", "medium", "expert", "medium-expert", "medium-replay"]
MEDIUM_TARGET_SCORE = 50.0       # normalized score: 0 = random policy, 100 = expert (decided 2026-12-03)
MEDIUM_SELECTION_EPISODES = 100  # epsilon-greedy episodes per candidate checkpoint (10 is too noisy)
MEDIUM_SELECTION_SEED = 30_000   # env seed for the selection evaluations


# ======================================================================================
# SECTION 2: SOURCE RUN (summary, checkpoints, logged transitions)
# ======================================================================================

def load_source_run(source_folder):
    """Read summary.json and refuse to build datasets from a run that did not converge."""
    summary_path = os.path.join(source_folder, "summary.json")
    if not os.path.exists(summary_path):
        raise FileNotFoundError(f"No summary.json in {source_folder}: pure-online run not finished.")
    with open(summary_path) as f:
        summary = json.load(f)
    if not summary["converged"]:
        raise RuntimeError(
            f"{source_folder} did NOT converge (cap {summary['final_env_step']} steps). "
            "No expert/medium checkpoint can be defined: report to the owner, do not substitute.")
    return summary


def checkpoint_steps(checkpoint_folder):
    """All saved checkpoint env steps, sorted."""
    paths = glob.glob(os.path.join(checkpoint_folder, "q_step_*.pt"))
    return sorted(int(os.path.basename(p)[len("q_step_"):-len(".pt")]) for p in paths)


def load_logged_transitions(transition_folder, last_env_step):
    """Concatenate the logged transitions with env_step <= last_env_step."""
    chunks = [np.load(p) for p in sorted(glob.glob(os.path.join(transition_folder, "*.npz")))]
    data = {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0].files}
    keep = data["env_steps"] <= last_env_step
    data = {key: value[keep] for key, value in data.items()}
    if not np.all(np.diff(data["env_steps"]) == 1) or data["env_steps"][0] != 1:
        raise RuntimeError("Logged transitions are not contiguous from env step 1.")
    return data


# ======================================================================================
# SECTION 3: COLLECTION
# ======================================================================================

def collect(env, num_transitions, seed, num_actions, q_network=None, epsilon=0.0):
    """Collect exactly `num_transitions` transitions.

    q_network None -> uniform random actions; otherwise epsilon-greedy on q_network.
    The last transition is marked as a timeout if the episode was still running.
    Returns (dataset dict, list of returns of COMPLETE episodes).
    """
    obs_size = env.observation_space.shape[0]
    data = {
        "observations": np.zeros((num_transitions, obs_size), dtype=np.float32),
        "actions": np.zeros(num_transitions, dtype=np.int64),
        "rewards": np.zeros(num_transitions, dtype=np.float32),
        "next_observations": np.zeros((num_transitions, obs_size), dtype=np.float32),
        "terminals": np.zeros(num_transitions, dtype=np.float32),
        "timeouts": np.zeros(num_transitions, dtype=np.float32),
    }
    episode_returns = []
    observation, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    episode_return = 0.0
    for i in range(num_transitions):
        if q_network is None:
            action = int(env.action_space.sample())
        else:
            action = shared.epsilon_greedy_action(q_network, observation, epsilon, num_actions)
        next_observation, reward, terminated, truncated, _ = env.step(action)
        data["observations"][i] = observation
        data["actions"][i] = action
        data["rewards"][i] = reward
        data["next_observations"][i] = next_observation
        data["terminals"][i] = float(terminated)
        data["timeouts"][i] = float(truncated and not terminated)
        episode_return += reward
        observation = next_observation
        if terminated or truncated:
            episode_returns.append(episode_return)
            episode_return = 0.0
            observation, _ = env.reset()
    # The dataset ends mid-episode: that last transition is a cut, not a termination.
    if data["terminals"][-1] == 0.0:
        data["timeouts"][-1] = 1.0
    return data, episode_returns


def first_n(data, n):
    """First n transitions; the cut point becomes a timeout if it was mid-episode."""
    part = {key: value[:n].copy() for key, value in data.items()}
    if part["terminals"][-1] == 0.0:
        part["timeouts"][-1] = 1.0
    return part


def episode_returns_of(data):
    """Returns of the complete episodes in a dataset (episodes end at terminal or timeout)."""
    returns, running = [], 0.0
    for reward, terminal, timeout in zip(data["rewards"], data["terminals"], data["timeouts"]):
        running += reward
        if terminal or timeout:
            returns.append(running)
            running = 0.0
    return returns


def save_dataset(data, metadata, folder, name):
    np.savez_compressed(os.path.join(folder, f"{name}.npz"), **data)
    returns = metadata.pop("complete_episode_returns", None)
    if returns is None:
        returns = episode_returns_of(data)
    metadata.update({
        "num_transitions": int(len(data["actions"])),
        "num_terminals": int(data["terminals"].sum()),
        "num_timeouts": int(data["timeouts"].sum()),
        "num_episode_returns": len(returns),
        "episode_return_mean": float(np.mean(returns)) if returns else None,
        "episode_return_std": float(np.std(returns)) if returns else None,
    })
    shared.save_json(metadata, os.path.join(folder, f"{name}.json"))
    print(f"  {name:14s} {metadata['num_transitions']:>8} transitions  "
          f"return {metadata['episode_return_mean']:.1f} ± {metadata['episode_return_std']:.1f} "
          f"over {len(returns)} episodes")


# ======================================================================================
# SECTION 4: ONE ENVIRONMENT
# ======================================================================================

def select_medium_checkpoint(env, source_folder, steps, threshold, j_random, j_expert,
                             obs_size, num_actions, output_folder):
    """Pick the checkpoint whose 100-episode epsilon-greedy (collection policy) normalized score is
    nearest MEDIUM_TARGET_SCORE.

    Candidates: checkpoints saved before the first (10-episode) eval that reached the env threshold,
    so the medium policy is genuinely partially trained. The full table is saved as
    medium_selection.csv. Ties go to the earlier checkpoint.
    """
    eval_rows = np.genfromtxt(os.path.join(source_folder, "eval.csv"), delimiter=",", names=True)
    reached = eval_rows["env_step"][eval_rows["eval_return_mean"] >= threshold]
    first_expert_step = int(reached.min())
    candidates = [step for step in steps if step < first_expert_step]
    print(f"  medium selection: {len(candidates)} candidates before step {first_expert_step}, "
          f"{MEDIUM_SELECTION_EPISODES} epsilon-greedy episodes each")

    logger = shared.CsvLogger(os.path.join(output_folder, "medium_selection.csv"))
    best = None
    for step in candidates:
        q_network = shared.load_q_network(
            os.path.join(source_folder, "checkpoints", f"q_step_{step:07d}.pt"), obs_size, num_actions)
        result = shared.evaluate_epsilon_greedy(q_network, env, MEDIUM_SELECTION_EPISODES,
                                                MEDIUM_SELECTION_SEED, COLLECTION_EPSILON)
        score = 100.0 * (result["return_mean"] - j_random) / (j_expert - j_random)
        logger.log({"env_step": step, "eps_greedy_return_mean": result["return_mean"],
                    "eps_greedy_return_std": result["return_std"], "normalized_score": score})
        distance = abs(score - MEDIUM_TARGET_SCORE)
        if best is None or distance < best[0]:      # strict '<' keeps the earlier one on ties
            best = (distance, step, score, result["return_mean"])
    logger.close()
    _, step, score, ret = best
    print(f"  medium = checkpoint {step}: eps-greedy return {ret:.1f}, normalized {score:.1f}")
    return step, {"medium_selection_first_threshold_eval_step": first_expert_step,
                  "medium_selection_policy": f"epsilon-greedy, epsilon {COLLECTION_EPSILON}",
                  "medium_selection_eps_greedy_return": ret,
                  "medium_selection_normalized_score": score,
                  "medium_selection_episodes": MEDIUM_SELECTION_EPISODES,
                  "medium_selection_seed": MEDIUM_SELECTION_SEED,
                  "medium_target_score": MEDIUM_TARGET_SCORE}


def build_datasets(env_name, size, source_root, output_root, overwrite, only):
    """Build the datasets named in `only` (default: all five).

    Datasets not in `only` are left untouched on disk (pure-offline runs may be reading them);
    random's returns and expert's data are read back from disk when they are needed.
    """
    source_folder = os.path.join(source_root, env_name, f"seed_{SOURCE_SEED}")
    output_folder = os.path.join(output_root, env_name)
    os.makedirs(output_folder, exist_ok=True)
    if not overwrite and all(os.path.exists(os.path.join(output_folder, f"{n}.npz"))
                             for n in only):
        print(f"[skip] {env_name}: requested datasets exist in {output_folder}")
        return

    summary = load_source_run(source_folder)
    steps_to_converge = summary["steps_to_converge"]
    checkpoint_folder = os.path.join(source_folder, "checkpoints")
    steps = checkpoint_steps(checkpoint_folder)
    expert_step = summary["final_env_step"]
    if expert_step not in steps:
        raise RuntimeError(f"Missing final checkpoint q_step_{expert_step:07d}.pt")

    env = shared.make_env(env_name)
    obs_size, num_actions = env.observation_space.shape[0], env.action_space.n
    common = {
        "env_name": env_name,
        "source_run": os.path.relpath(source_folder, shared.ARTIFACT_ROOT),
        "source_seed": SOURCE_SEED,
        "steps_to_converge": steps_to_converge,
        "requested_size": size,
        "torch_version": torch.__version__,
    }

    # --- random (also gives J_random) ------------------------------------------------------
    if "random" in only:
        random_data, random_returns = collect(env, size, COLLECTION_SEEDS["random"], num_actions)
        save_dataset(random_data, {**common, "dataset": "random", "policy": "uniform random",
                                   "collection_seed": COLLECTION_SEEDS["random"],
                                   "complete_episode_returns": random_returns},
                     output_folder, "random")
        j_random = float(np.mean(random_returns))
    else:
        with open(os.path.join(output_folder, "random.json")) as f:
            j_random = json.load(f)["episode_return_mean"]

    eval_rows = np.genfromtxt(os.path.join(source_folder, "eval.csv"), delimiter=",", names=True)
    j_expert = float(eval_rows[eval_rows["env_step"] == expert_step]["eval_return_mean"][0])
    reference = {
        "env_name": env_name,
        "J_random": j_random,
        "J_random_source": "mean return of complete uniform-random episodes (random dataset)",
        "J_expert": j_expert,
        "J_expert_source": f"greedy eval of converged checkpoint {expert_step} (eval.csv)",
    }
    shared.save_json(reference, os.path.join(output_folder, "reference_returns.json"))
    print(f"[{env_name}] converged at {steps_to_converge}; expert checkpoint {expert_step}; "
          f"J_random {j_random:.1f}, J_expert {j_expert:.1f}")

    # --- medium checkpoint, chosen by performance ------------------------------------------
    medium_step, selection_info = select_medium_checkpoint(
        env, source_folder, steps, shared.ENV_THRESHOLDS[env_name], j_random, j_expert,
        obs_size, num_actions, output_folder)
    common_medium = {**common, **selection_info}

    # --- medium and expert ------------------------------------------------------------------
    collected = {}
    for name, step in (("medium", medium_step), ("expert", expert_step)):
        needed = name in only or "medium-expert" in only
        if not needed:
            continue
        if name not in only:          # only needed for the mix: read it back from disk
            collected[name] = dict(np.load(os.path.join(output_folder, f"{name}.npz")))
            continue
        q_network = shared.load_q_network(
            os.path.join(checkpoint_folder, f"q_step_{step:07d}.pt"), obs_size, num_actions)
        shared.seed_everything(COLLECTION_SEEDS[name])   # epsilon draws use Python's `random`
        data, returns = collect(env, size, COLLECTION_SEEDS[name], num_actions, q_network,
                                COLLECTION_EPSILON)
        collected[name] = data
        save_dataset(data, {**(common_medium if name == "medium" else common), "dataset": name,
                            "policy": "epsilon-greedy checkpoint", "checkpoint_env_step": step,
                            "epsilon": COLLECTION_EPSILON,
                            "collection_seed": COLLECTION_SEEDS[name],
                            "complete_episode_returns": returns},
                     output_folder, name)

    # --- medium-expert: first half of medium + first half of expert --------------------------
    if "medium-expert" in only:
        half = size // 2
        mixed = {key: np.concatenate([first_n(collected["medium"], half)[key],
                                      first_n(collected["expert"], size - half)[key]])
                 for key in ("observations", "actions", "rewards", "next_observations",
                             "terminals", "timeouts")}
        save_dataset(mixed, {**common_medium, "dataset": "medium-expert",
                             "policy": f"first {half} of medium + first {size - half} of expert"},
                     output_folder, "medium-expert")

    # --- medium-replay: every logged transition up to the medium checkpoint ----------------
    if "medium-replay" in only:
        logged = load_logged_transitions(os.path.join(source_folder, "transitions"), medium_step)
        replay = {key: logged[key] for key in ("observations", "actions", "rewards",
                                                "next_observations", "terminals", "timeouts")}
        if replay["terminals"][-1] == 0.0:
            replay["timeouts"][-1] = 1.0
        save_dataset(replay, {**common_medium, "dataset": "medium-replay",
                              "policy": f"pure-online replay, env steps 1..{medium_step}",
                              "checkpoint_env_step": medium_step},
                     output_folder, "medium-replay")
    env.close()


# ======================================================================================
# SECTION 5: MAIN
# ======================================================================================

def main():
    parser = argparse.ArgumentParser(description="Build the five offline datasets per env.")
    parser.add_argument("--size", type=int, required=True,
                        help="transitions per dataset (= number of offline gradient steps)")
    parser.add_argument("--envs", nargs="+", default=ENV_NAMES)
    parser.add_argument("--source-tag", default="pure_online")
    parser.add_argument("--output-tag", default="datasets")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--only", nargs="+", default=DATASET_NAMES, choices=DATASET_NAMES,
                        help="rebuild only these datasets; the others are left untouched")
    args = parser.parse_args()

    torch.set_num_threads(1)
    source_root = os.path.join(shared.ARTIFACT_ROOT, args.source_tag)
    output_root = shared.run_folder(args.output_tag)
    for env_name in args.envs:
        build_datasets(env_name, args.size, source_root, output_root, args.overwrite, args.only)


if __name__ == "__main__":
    main()
