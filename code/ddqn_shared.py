"""
Shared Double DQN code used by every script in this project.

Every script (pure online, dataset generation, pure offline, the O2O arms and the OPT variants) imports the
pieces below, so all conditions share ONE backbone and differ only in their mechanism.
This module has no main(); it is never run directly.

Hyperparameters: RL Baselines3 Zoo tuned DQN settings for LunarLander-v3 and Acrobot-v1
(identical for both envs), https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/dqn.yml
Gradient clipping (max norm 10) and the Huber loss follow the Stable-Baselines3 DQN defaults.
The Double DQN target follows van Hasselt et al. (2016); the CQL penalty follows Kumar et al. (2020).
"""

import csv
import json
import os
import random
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================================
# SECTION 1: SHARED PARAMETERS (one source for every script, so all arms stay identical)
# ======================================================================================

# --- Double DQN backbone: RL Baselines3 Zoo tuned values --------------------------------
LEARNING_RATE = 6.3e-4            # Adam learning rate
BATCH_SIZE = 128                  # transitions per gradient update
REPLAY_BUFFER_SIZE = 50_000       # training replay buffer capacity
GAMMA = 0.99                      # discount factor
TARGET_UPDATE_INTERVAL = 250      # env steps (online) / gradient steps (offline) between hard copies
TRAIN_FREQUENCY = 4               # train every 4 env steps ...
GRADIENT_STEPS = 4                # ... with 4 gradient steps (Zoo gradient_steps=-1 -> UTD 1)
HIDDEN_UNITS = (256, 256)         # MLP hidden layers
MAX_GRAD_NORM = 10.0              # gradient clipping (SB3 DQN default)
HUBER_DELTA = 1.0                 # Huber / smooth L1 threshold (SB3 DQN default)
# LayerNorm after each hidden Linear (before ReLU) in pure offline and all O2O arms (decided
# 2026-12-06): without it the offline CQL critic diverged on LunarLander medium (20/20 seeds) and
# medium-replay; a LayerNorm-only ablation kept Q in range on all 5 LL datasets (diary 2026-12-06).
# WSRL's critic also uses layer norm. Pure online (the dataset behaviour policies) stays WITHOUT it,
# so the existing checkpoints and datasets are unchanged.
LAYER_NORM = True                 # pure offline + O2O
PURE_ONLINE_LAYER_NORM = False    # pure online and its checkpoints (dataset behaviour policies)

# --- Wind experiment (LunarLander only, opt-in with --wind-power; decided 2026-12-07) -------
# Gymnasium (gymnasium/envs/box2d/lunar_lander.py): lateral force wind_power * tanh(sin(0.02 t')
# + sin(0.01 pi t')) and a torque of the same form scaled by turbulence_power, applied only while
# no leg touches the ground; random phase on every reset. One "wind level" = wind_power, with
# turbulence_power = wind_power * TURBULENCE_PER_WIND (Gymnasium default pair 15 / 1.5).
# Levels run: 5, 10, 15 (default), 20 (top of Gymnasium's recommended range). Calm = None.
WIND_POWER = 15.0                 # Gymnasium default level
TURBULENCE_PER_WIND = 0.1         # 15 -> 1.5 (default), 5 -> 0.5, 10 -> 1.0, 20 -> 2.0
WIND_LEVELS = (5.0, 10.0, 15.0, 20.0)

# --- Exploration ------------------------------------------------------------------------
PURE_ONLINE_EPSILON_START = 1.0   # pure online: linear decay ...
PURE_ONLINE_EPSILON_END = 0.1     # ... down to this value ...
PURE_ONLINE_EPSILON_DECAY_STEPS = 12_000  # ... over the first 12k env steps (Zoo: 12% of 100k)
O2O_EPSILON = 0.1                 # warm-up and O2O fine-tuning: constant, all arms
DATASET_EPSILON = 0.1             # checkpoint-based offline datasets

# --- Offline phase ----------------------------------------------------------------------
CQL_ALPHA = 1.0                   # CQL penalty weight, fixed for every dataset and env

# --- O2O phase lengths (decided 2026-12-03 from the pure-online run; CLAUDE.md section 7) -----
O2O_ONLINE_BUDGET = {"LunarLander-v3": 300_000, "Acrobot-v1": 100_000}  # env steps, warm-up included
OFFLINE_GRADIENT_STEPS = {"LunarLander-v3": 300_000, "Acrobot-v1": 100_000}  # = dataset size
WARMUP_STEPS = 5_000              # K: frozen offline policy fills the online buffer, no updates
RETAINED_OFFLINE_FRACTION = 0.5   # share of each batch from offline data when data is kept
O2O_EPSILON_DURING_WARMUP = O2O_EPSILON  # same constant 0.1 in warm-up and fine-tuning

# --- OPT-style only ---------------------------------------------------------------------------
OPT_PRETRAIN_STEPS = 2 * WARMUP_STEPS   # online pre-training gradient steps for Q_on (2 x K)
OPT_INNER_LR = 3e-4               # virtual SGD step of the meta-adaptation (OPT's Hot_Plug value)
KAPPA_START = 0.1                 # weight of Q_on in the mixed Q at the start of fine-tuning ...
KAPPA_END = 0.9                   # ... rising linearly to this value ...
KAPPA_DECAY_END = {"LunarLander-v3": 150_000, "Acrobot-v1": 50_000}  # ... at this online step

# --- Evaluation and checkpoints ---------------------------------------------------------
EVAL_PERIOD = 5_000               # greedy evaluation every 5k env steps
EVAL_EPISODES = 10                # greedy episodes per evaluation
EVAL_SEED_OFFSET = 10_000         # evaluation env seed = run seed + this (separate from training)
CHECKPOINT_PERIOD = 5_000         # save Q weights every 5k env steps

# --- Environments -----------------------------------------------------------------------
# Gymnasium default arguments and time limits. Thresholds = Gymnasium "solved" reward_threshold,
# used for the convergence rule: mean of the last 100 GREEDY evaluation episodes (= the last 10
# evaluations of 10 episodes, step-0 evaluation excluded) >= threshold. Decided 2026-12-03.
ENV_THRESHOLDS = {
    "LunarLander-v3": 200.0,
    "Acrobot-v1": -100.0,
}
CONVERGENCE_EVALS = 10            # evaluations in the convergence window (10 x 10 = 100 episodes)
TRAIN_AVERAGE_WINDOW = 100        # training-episode moving average (logged only, not a stop rule)

DEVICE = "cpu"                    # small MLPs are not faster on a GPU
ARTIFACT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")


# ======================================================================================
# SECTION 2: ENVIRONMENT AND SEEDING
# ======================================================================================

def seed_everything(seed):
    """Seed Python, NumPy and PyTorch. Environments are seeded through reset(seed=...)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def wind_tag(wind_power):
    """Folder suffix of a wind level, e.g. 15.0 -> 'wind_15'."""
    return f"wind_{wind_power:g}"


def make_env(env_name, render_mode=None, wind=None):
    """Create a supported environment with Gymnasium defaults (discrete actions).
    wind = None (calm) or a wind power (LunarLander only): Gymnasium wind with that power and
    turbulence_power = wind * TURBULENCE_PER_WIND."""
    if env_name not in ENV_THRESHOLDS:
        raise ValueError(f"Unknown environment: {env_name}. Use one of {list(ENV_THRESHOLDS)}")
    if wind and env_name != "LunarLander-v3":
        raise ValueError("wind is only available for LunarLander-v3")
    if env_name == "LunarLander-v3":
        # continuous=False gives the 4 discrete actions Double DQN needs (also the default).
        if wind:
            return gym.make("LunarLander-v3", continuous=False, render_mode=render_mode,
                            enable_wind=True, wind_power=float(wind),
                            turbulence_power=float(wind) * TURBULENCE_PER_WIND)
        return gym.make("LunarLander-v3", continuous=False, render_mode=render_mode)
    return gym.make(env_name, render_mode=render_mode)


# ======================================================================================
# SECTION 3: Q-FUNCTION AND POLICIES (no actor network: the policy is derived from Q)
# ======================================================================================

class QNetwork(nn.Module):
    """Q(s, .): maps a batch of states to one Q-value per discrete action.

    LunarLander: 8 -> 256 -> 256 -> 4      Acrobot: 6 -> 256 -> 256 -> 3
    With layer_norm=True each hidden layer is Linear -> LayerNorm -> ReLU.
    """

    def __init__(self, observation_size, num_actions, hidden_units=HIDDEN_UNITS,
                 layer_norm=LAYER_NORM):
        super().__init__()
        layers = []
        input_size = observation_size
        for hidden_size in hidden_units:
            layers.append(nn.Linear(input_size, hidden_size))
            if layer_norm:
                layers.append(nn.LayerNorm(hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size
        # Output layer has no activation: Q-values can be any real number.
        layers.append(nn.Linear(input_size, num_actions))
        self.layers = nn.Sequential(*layers)

    def forward(self, observations):
        return self.layers(observations)


def build_q_networks(observation_size, num_actions, layer_norm=LAYER_NORM):
    """Return (Q-network, target network, Adam optimizer); the target starts as an exact copy."""
    q_network = QNetwork(observation_size, num_actions, layer_norm=layer_norm).to(DEVICE)
    target_network = QNetwork(observation_size, num_actions, layer_norm=layer_norm).to(DEVICE)
    target_network.load_state_dict(q_network.state_dict())
    optimizer = torch.optim.Adam(q_network.parameters(), lr=LEARNING_RATE)
    return q_network, target_network, optimizer


def greedy_action(q_network, observation):
    """argmax_a Q(s, a) for a single observation."""
    with torch.no_grad():
        obs = torch.as_tensor(observation, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        return int(q_network(obs).argmax(dim=1).item())


def epsilon_greedy_action(q_network, observation, epsilon, num_actions):
    """Random action with probability epsilon, otherwise the greedy action."""
    if random.random() < epsilon:
        return random.randrange(num_actions)
    return greedy_action(q_network, observation)


def linear_epsilon(step, start, end, decay_steps):
    """Linear decay from `start` to `end` over `decay_steps`, then constant `end`."""
    progress = min(step / decay_steps, 1.0)
    return start + progress * (end - start)


# ======================================================================================
# SECTION 4: REPLAY BUFFER AND TRANSITION LOG
# ======================================================================================

class ReplayBuffer:
    """Fixed-capacity circular store of (s, a, r, s', terminated); uniform sampling."""

    def __init__(self, capacity, observation_size):
        self.capacity = capacity
        self.size = 0
        self.next_index = 0
        self.observations = np.zeros((capacity, observation_size), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_observations = np.zeros((capacity, observation_size), dtype=np.float32)
        self.terminals = np.zeros(capacity, dtype=np.float32)

    def add(self, observation, action, reward, next_observation, terminated):
        """Store one transition. `terminated` only: a time-limit truncation is NOT terminal."""
        i = self.next_index
        self.observations[i] = observation
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_observations[i] = next_observation
        self.terminals[i] = float(terminated)
        self.next_index = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        """Uniform sample with replacement (as SB3 does), as NumPy arrays."""
        indices = np.random.randint(0, self.size, size=batch_size)
        return (
            self.observations[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_observations[indices],
            self.terminals[indices],
        )


def load_dataset_buffer(path):
    """Load an offline dataset (.npz from generate_offline_datasets.py) into a full ReplayBuffer.

    Only `terminals` (true termination) enters the TD target; `timeouts` are kept in the file
    but not needed here, since a cut episode bootstraps like any non-terminal transition.
    """
    data = np.load(path)
    num_transitions, observation_size = data["observations"].shape
    buffer = ReplayBuffer(num_transitions, observation_size)
    buffer.observations[:] = data["observations"]
    buffer.actions[:] = data["actions"]
    buffer.rewards[:] = data["rewards"]
    buffer.next_observations[:] = data["next_observations"]
    buffer.terminals[:] = data["terminals"]
    buffer.size = num_transitions
    buffer.next_index = 0
    return buffer


class TransitionLog:
    """Keeps EVERY transition of a run and writes them to disk in chunks.

    Needed for the medium-replay dataset (all samples up to the medium checkpoint), which the
    50k training buffer cannot hold. Each chunk is an .npz with the dataset fields plus
    `timeouts` (time-limit truncation) and `env_steps` (1-based env step of each transition).
    """

    FIELDS = ("observations", "actions", "rewards", "next_observations", "terminals",
              "timeouts", "env_steps")

    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self._clear()

    def _clear(self):
        self.buffer = {name: [] for name in self.FIELDS}

    def add(self, observation, action, reward, next_observation, terminated, truncated, env_step):
        self.buffer["observations"].append(np.asarray(observation, dtype=np.float32))
        self.buffer["actions"].append(action)
        self.buffer["rewards"].append(reward)
        self.buffer["next_observations"].append(np.asarray(next_observation, dtype=np.float32))
        self.buffer["terminals"].append(float(terminated))
        self.buffer["timeouts"].append(float(truncated and not terminated))
        self.buffer["env_steps"].append(env_step)

    def flush(self):
        """Write the transitions collected since the last flush to one chunk file."""
        if not self.buffer["env_steps"]:
            return
        first, last = self.buffer["env_steps"][0], self.buffer["env_steps"][-1]
        path = os.path.join(self.folder, f"transitions_{first:07d}_{last:07d}.npz")
        np.savez_compressed(
            path,
            observations=np.stack(self.buffer["observations"]),
            actions=np.asarray(self.buffer["actions"], dtype=np.int64),
            rewards=np.asarray(self.buffer["rewards"], dtype=np.float32),
            next_observations=np.stack(self.buffer["next_observations"]),
            terminals=np.asarray(self.buffer["terminals"], dtype=np.float32),
            timeouts=np.asarray(self.buffer["timeouts"], dtype=np.float32),
            env_steps=np.asarray(self.buffer["env_steps"], dtype=np.int64),
        )
        self._clear()


# ======================================================================================
# SECTION 5: DOUBLE DQN UPDATE (+ optional CQL penalty for the offline phase)
# ======================================================================================

def double_dqn_update(q_network, target_network, optimizer, batch, cql_alpha=0.0,
                      next_actions=None, sample_weights=None):
    """One gradient step of Double DQN, with an optional CQL penalty.

    Double DQN target:  a' = argmax_a Q(s', a) (online net),  y = r + γ (1 - done) Q_target(s', a')
    `next_actions` lets a caller choose a' itself (OPT-style: argmax of the mixed Q).
    `sample_weights` (optional, one per transition): TD loss = mean_i w_i * Huber_i (dynamics-weighted
    arm); None = the plain mean, unchanged for every other arm.
    CQL penalty (offline only): mean( logsumexp_a Q(s, a) - Q(s, a_data) ), weight `cql_alpha`.
    Loss = Huber TD loss + cql_alpha * penalty; gradients clipped to MAX_GRAD_NORM.

    Returns a dict of floats for logging.
    """
    observations, actions, rewards, next_observations, terminals = [
        torch.as_tensor(field, device=DEVICE) for field in batch
    ]

    all_q = q_network(observations)
    q_taken = all_q.gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        if next_actions is None:
            next_actions = q_network(next_observations).argmax(dim=1)
        next_actions = torch.as_tensor(next_actions, device=DEVICE).long().unsqueeze(1)
        next_q = target_network(next_observations).gather(1, next_actions).squeeze(1)
        targets = rewards + GAMMA * (1.0 - terminals) * next_q

    if sample_weights is None:
        td_loss = F.huber_loss(q_taken, targets, delta=HUBER_DELTA)
    else:
        weights = torch.as_tensor(sample_weights, dtype=torch.float32, device=DEVICE)
        td_loss = (weights * F.huber_loss(q_taken, targets, delta=HUBER_DELTA, reduction="none")).mean()
    cql_penalty = (torch.logsumexp(all_q, dim=1) - q_taken).mean()
    loss = td_loss + cql_alpha * cql_penalty if cql_alpha > 0 else td_loss

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_network.parameters(), MAX_GRAD_NORM)
    optimizer.step()

    return {"td_loss": td_loss.item(), "cql_penalty": cql_penalty.item(),
            "q_mean": q_taken.mean().item()}


def hard_update(target_network, q_network):
    """Copy the online weights into the target network."""
    target_network.load_state_dict(q_network.state_dict())


# ======================================================================================
# SECTION 6: GREEDY EVALUATION (+ Q-estimation-error diagnostic)
# ======================================================================================

def evaluate_greedy(q_network, eval_env, num_episodes, seed):
    """Run `num_episodes` greedy episodes; return returns and the Q-estimation error.

    Q-estimation error: for every visited (s_t, a_t), predicted Q(s_t, a_t) minus the actual
    discounted return G_t = sum_k γ^k r_{t+k} observed in the same episode. Note: in a truncated
    episode the tail beyond the time limit is unobserved, so G_t is cut off there.
    The first episode is reset with `seed`, later ones continue the env's RNG stream.
    """
    episode_returns, episode_lengths, q_errors = [], [], []
    for episode in range(num_episodes):
        observation, _ = eval_env.reset(seed=seed if episode == 0 else None)
        predicted_q, rewards = [], []
        done = False
        while not done:
            with torch.no_grad():
                obs = torch.as_tensor(observation, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                q_values = q_network(obs)[0]
            action = int(q_values.argmax().item())
            predicted_q.append(float(q_values[action].item()))
            observation, reward, terminated, truncated, _ = eval_env.step(action)
            rewards.append(float(reward))
            done = terminated or truncated

        # Discounted return-to-go, computed backwards.
        returns_to_go = np.zeros(len(rewards))
        running = 0.0
        for t in reversed(range(len(rewards))):
            running = rewards[t] + GAMMA * running
            returns_to_go[t] = running
        q_errors.extend(np.asarray(predicted_q) - returns_to_go)
        episode_returns.append(sum(rewards))
        episode_lengths.append(len(rewards))

    q_errors = np.asarray(q_errors)
    return {
        "eval_return_mean": float(np.mean(episode_returns)),
        "eval_return_std": float(np.std(episode_returns)),
        "eval_length_mean": float(np.mean(episode_lengths)),
        "q_error_mean": float(q_errors.mean()),          # >0 overestimation, <0 underestimation
        "q_error_abs_mean": float(np.abs(q_errors).mean()),
        "eval_returns": [float(r) for r in episode_returns],
    }


def evaluate_epsilon_greedy(q_network, eval_env, num_episodes, seed, epsilon):
    """Mean return of the epsilon-greedy policy over `num_episodes` (no Q diagnostic).

    Used to score a behaviour policy exactly as it will collect data. Python's `random` (which
    draws the epsilon actions) and the env are both seeded with `seed`, so it is reproducible.
    """
    random.seed(seed)
    num_actions = eval_env.action_space.n
    episode_returns = []
    for episode in range(num_episodes):
        observation, _ = eval_env.reset(seed=seed if episode == 0 else None)
        episode_return, done = 0.0, False
        while not done:
            action = epsilon_greedy_action(q_network, observation, epsilon, num_actions)
            observation, reward, terminated, truncated, _ = eval_env.step(action)
            episode_return += reward
            done = terminated or truncated
        episode_returns.append(episode_return)
    return {"return_mean": float(np.mean(episode_returns)),
            "return_std": float(np.std(episode_returns))}


# ======================================================================================
# SECTION 7: FILES (checkpoints, CSV logs, config)
# ======================================================================================

def run_folder(*parts):
    """Folder under code/runs/ for one run, created if missing."""
    folder = os.path.join(ARTIFACT_ROOT, *parts)
    os.makedirs(folder, exist_ok=True)
    return folder


def save_q_checkpoint(q_network, folder, env_step):
    """Save the Q-network weights only (enough to reload a behaviour policy)."""
    os.makedirs(folder, exist_ok=True)
    torch.save(q_network.state_dict(), os.path.join(folder, f"q_step_{env_step:07d}.pt"))


def load_q_network(path, observation_size, num_actions, layer_norm=PURE_ONLINE_LAYER_NORM):
    """Rebuild a QNetwork from saved weights (default: a pure-online checkpoint, no LayerNorm)."""
    q_network = QNetwork(observation_size, num_actions, layer_norm=layer_norm).to(DEVICE)
    q_network.load_state_dict(torch.load(path, map_location=DEVICE))
    q_network.eval()
    return q_network


class CsvLogger:
    """Append rows (dicts) to a CSV file; the header comes from the first row."""

    def __init__(self, path):
        self.path = path
        self.file = None          # created on the first row, so unused logs leave no empty file
        self.writer = None

    def log(self, row):
        if self.writer is None:
            self.file = open(self.path, "w", newline="")
            self.writer = csv.DictWriter(self.file, fieldnames=list(row.keys()))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        if self.file is not None:
            self.file.close()


def shared_config():
    """All shared parameters, for saving next to every run's results."""
    return {
        name: value for name, value in globals().items()
        if name.isupper() and isinstance(value, (int, float, str, tuple, dict))
    }


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=list)


# ======================================================================================
# SECTION 8: O2O COMMON PARTS (identical for all three arms)
# ======================================================================================

def load_offline_model(path, observation_size, num_actions):
    """Load Q, target network and Adam state saved by train_pure_offline.py (offline_final.pt).

    Every arm keeps this Adam state for the offline Q (decided 2026-12-03).
    """
    checkpoint = torch.load(path, map_location=DEVICE)
    q_network, target_network, optimizer = build_q_networks(observation_size, num_actions)
    q_network.load_state_dict(checkpoint["q_network"])
    target_network.load_state_dict(checkpoint["target_network"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return q_network, target_network, optimizer


def sample_mixed_batch(offline_buffer, online_buffer, batch_size, offline_fraction):
    """Batch with `offline_fraction` of the samples from offline data, the rest from online data."""
    num_offline = int(round(batch_size * offline_fraction))
    num_online = batch_size - num_offline
    parts = []
    if num_offline > 0:
        parts.append(offline_buffer.sample(num_offline))
    if num_online > 0:
        parts.append(online_buffer.sample(num_online))
    if len(parts) == 1:
        return parts[0]
    return tuple(np.concatenate(fields) for fields in zip(*parts))


class SingleQArm:
    """Std O2O + warm-up and WSRL-style: ONE Q-function, kept from offline training and trained
    online with plain Double DQN (no CQL). The two arms differ only in `offline_fraction`:
    0.5 keeps offline data (Std O2O; same as the RLPD setting in the WSRL repo), 0.0 discards it
    (WSRL: `offline_data_ratio = 0.0`, see source code/wsrl/finetune.py)."""

    def __init__(self, name, offline_fraction):
        self.name = name
        self.offline_fraction = offline_fraction

    def setup(self, offline_path, offline_buffer, observation_size, num_actions):
        self.q, self.target, self.optimizer = load_offline_model(
            offline_path, observation_size, num_actions)
        self.offline_buffer = offline_buffer

    def acting_q(self, online_step):
        return self.q

    def end_of_warmup(self, online_buffer, log):
        pass                                     # nothing to pre-train

    def gradient_step(self, online_buffer, online_step):
        batch = sample_mixed_batch(self.offline_buffer, online_buffer, BATCH_SIZE,
                                   self.offline_fraction)
        return double_dqn_update(self.q, self.target, self.optimizer, batch)

    def update_targets(self):
        hard_update(self.target, self.q)

    def extra_eval_fields(self, online_step):
        return {}

    def state(self):
        return {"q_network": self.q.state_dict(), "target_network": self.target.state_dict(),
                "optimizer": self.optimizer.state_dict()}


def run_o2o(arm, env_name, dataset_name, seed, output_root, offline_root, dataset_root,
            wind=None):
    """The ONE online loop used by every arm (warm-up, then fine-tuning).

    online steps 1..K       warm-up: the frozen offline policy acts epsilon-greedy (0.1) and fills
                            the online buffer; no gradient steps, no target copies
    end of step K           arm.end_of_warmup() (OPT: online pre-training of Q_on)
    online steps K+1..T     fine-tuning: every 4 env steps 4 gradient steps (arm.gradient_step),
                            target copy every 250 env steps, epsilon 0.1
    every 5k steps (and 0)  greedy evaluation of the acting policy (+ Q-estimation error)
    T = O2O_ONLINE_BUDGET[env]; the warm-up counts inside T.
    wind = a wind power: the online training env AND the eval env have wind (offline model and data
    stay calm); None = calm.
    Online buffer: REPLAY_BUFFER_SIZE (50k, the shared Zoo value), empty at the start.
    """
    folder = os.path.join(output_root, env_name, dataset_name, f"seed_{seed}")
    summary_path = os.path.join(folder, "summary.json")
    if os.path.exists(summary_path):
        print(f"[skip] {arm.name} {env_name} {dataset_name} seed {seed}: summary exists")
        return
    offline_path = os.path.join(offline_root, env_name, dataset_name, f"seed_{seed}",
                                "offline_final.pt")
    dataset_path = os.path.join(dataset_root, env_name, f"{dataset_name}.npz")
    for path in (offline_path, dataset_path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} missing (run the pure-offline sweep first).")
    os.makedirs(folder, exist_ok=True)

    # --- Setup ---------------------------------------------------------------------------
    seed_everything(seed)
    env, eval_env = make_env(env_name, wind=wind), make_env(env_name, wind=wind)
    if hasattr(arm, "wrap_env"):            # optional hook (history arm): augment the observation
        env, eval_env = arm.wrap_env(env), arm.wrap_env(eval_env)
    observation_size, num_actions = env.observation_space.shape[0], env.action_space.n
    eval_seed = seed + EVAL_SEED_OFFSET
    budget = O2O_ONLINE_BUDGET[env_name]

    offline_buffer = load_dataset_buffer(dataset_path)
    if hasattr(arm, "transform_dataset"):   # optional hook (history arm): same augmentation offline
        offline_buffer = arm.transform_dataset(offline_buffer)
    online_buffer = ReplayBuffer(REPLAY_BUFFER_SIZE, observation_size)
    arm.env_name = env_name
    arm.setup(offline_path, offline_buffer, observation_size, num_actions)

    episode_logger = CsvLogger(os.path.join(folder, "train_episodes.csv"))
    eval_logger = CsvLogger(os.path.join(folder, "eval.csv"))
    loss_logger = CsvLogger(os.path.join(folder, "train_log.csv"))
    pretrain_logger = CsvLogger(os.path.join(folder, "pretrain_log.csv"))   # OPT only
    save_json({
        "script": arm.name, "env_name": env_name, "dataset": dataset_name, "seed": seed,
        "eval_seed": eval_seed, "online_budget": budget, "warmup_steps": WARMUP_STEPS,
        "wind": bool(wind), "wind_power": wind,
        "turbulence_power": wind * TURBULENCE_PER_WIND if wind else None,
        "offline_model": os.path.relpath(offline_path, ARTIFACT_ROOT),
        "dataset_path": os.path.relpath(dataset_path, ARTIFACT_ROOT),
        "arm_settings": {k: v for k, v in vars(arm).items()
                         if isinstance(v, (int, float, str, bool))},
        "torch_version": torch.__version__, "shared": shared_config(),
    }, os.path.join(folder, "config.json"))

    def evaluate(online_step):
        result = evaluate_greedy(arm.acting_q(online_step), eval_env, EVAL_EPISODES, eval_seed)
        eval_logger.log({
            "online_step": online_step,
            "phase": "warmup" if online_step <= WARMUP_STEPS else "finetune",
            "eval_return_mean": result["eval_return_mean"],
            "eval_return_std": result["eval_return_std"],
            "eval_length_mean": result["eval_length_mean"],
            "q_error_mean": result["q_error_mean"],
            "q_error_abs_mean": result["q_error_abs_mean"],
            **arm.extra_eval_fields(online_step),
        })
        return result

    evaluate(0)   # online step 0 = end of offline training
    observation, _ = env.reset(seed=seed)
    episode_return, episode_length, episode_index = 0.0, 0, 0
    start_time = time.time()
    last_eval = None

    # --- Online loop ------------------------------------------------------------------------
    for online_step in range(1, budget + 1):
        in_warmup = online_step <= WARMUP_STEPS
        action = epsilon_greedy_action(arm.acting_q(online_step - 1), observation, O2O_EPSILON,
                                       num_actions)
        next_observation, reward, terminated, truncated, _ = env.step(action)
        online_buffer.add(observation, action, reward, next_observation, terminated)
        if hasattr(arm, "observe_step"):        # optional hook (adaptive-kappa arm): sees every env step
            arm.observe_step(observation, action, reward, terminated, truncated, online_step)
        episode_return += reward
        episode_length += 1
        observation = next_observation
        if terminated or truncated:
            episode_index += 1
            episode_logger.log({"episode": episode_index, "online_step": online_step,
                                "phase": "warmup" if in_warmup else "finetune",
                                "return": episode_return, "length": episode_length})
            observation, _ = env.reset()
            episode_return, episode_length = 0.0, 0

        if online_step == WARMUP_STEPS:
            arm.end_of_warmup(online_buffer, pretrain_logger)
            torch.save(arm.state(), os.path.join(folder, "end_of_warmup.pt"))

        if not in_warmup:
            if online_step % TRAIN_FREQUENCY == 0:
                for _ in range(GRADIENT_STEPS):
                    losses = arm.gradient_step(online_buffer, online_step)
                if online_step % 1_000 == 0:
                    loss_logger.log({"online_step": online_step, **losses})
            if online_step % TARGET_UPDATE_INTERVAL == 0:
                arm.update_targets()

        if online_step % EVAL_PERIOD == 0 or online_step == budget:
            last_eval = evaluate(online_step)
            if online_step % 25_000 == 0 or online_step == budget:
                print(f"[{arm.name} {env_name} {dataset_name} s{seed}] step {online_step:>7}  "
                      f"eval {last_eval['eval_return_mean']:8.1f}  "
                      f"{time.time() - start_time:5.0f}s", flush=True)

    torch.save(arm.state(), os.path.join(folder, "final.pt"))
    save_json({
        "arm": arm.name, "env_name": env_name, "dataset": dataset_name, "seed": seed,
        "online_budget": budget, "episodes": episode_index,
        "final_eval_return_mean": last_eval["eval_return_mean"],
        "final_eval_return_std": last_eval["eval_return_std"],
        "wall_clock_seconds": round(time.time() - start_time, 1),
    }, summary_path)
    for logger in (episode_logger, eval_logger, loss_logger, pretrain_logger):
        logger.close()
    env.close()
    eval_env.close()


def o2o_main(make_arm, default_tag, description):
    """Command line shared by the three arm scripts (sweep over envs, datasets, seeds)."""
    import argparse
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--envs", nargs="+", default=list(ENV_THRESHOLDS))
    parser.add_argument("--datasets", nargs="+",
                        default=["random", "medium", "expert", "medium-expert", "medium-replay"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--offline-tag", default="pure_offline")
    parser.add_argument("--dataset-tag", default="datasets")
    parser.add_argument("--tag", default=default_tag)
    parser.add_argument("--wind-power", type=float, default=None,
                        help="LunarLander online phase with this wind power (turbulence = power x "
                             f"{TURBULENCE_PER_WIND}); outputs go to runs/o2o_wind_<power>/<tag>/")
    args = parser.parse_args()

    torch.set_num_threads(1)
    output_root = run_folder(f"o2o_{wind_tag(args.wind_power)}" if args.wind_power else "o2o",
                             args.tag)
    for env_name in args.envs:
        for dataset_name in args.datasets:
            for seed in args.seeds:
                run_o2o(make_arm(), env_name, dataset_name, seed, output_root,
                        os.path.join(ARTIFACT_ROOT, args.offline_tag),
                        os.path.join(ARTIFACT_ROOT, args.dataset_tag), wind=args.wind_power)
