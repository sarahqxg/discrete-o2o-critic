"""
OWN METHOD (experimental, owner request 2026-12-07): OPT-style + HISTORY input for the new Q-function.

Motivation: under wind (LunarLander enable_wind) the force on the lander is NOT in the observation, so a
Q-function of the current state alone cannot tell how hard it is being pushed. The last few transitions
reveal it (the state change that followed each action). Idea from ReLCE (Nakhaei, Scannell & Pajarinen,
L4DC 2024, arXiv 2406.08238): a frozen offline policy plus an online learner that also sees a context
built from the last H = 10 transitions ("We train the residual agent to compensate for the offline policy
and output corrective actions", Sec. 4). ReLCE uses SAC + a learned context encoder; here the context is
simply the raw history, fed to OPT's new Q_on (discrete actions, Double DQN backbone).

Everything is OPT-style (o2o_opt_style.py: warm-up, meta-adaptation pre-training of Q_on, κ schedule,
50/50 offline/online batches, mixed-Q policy) except:

    observation  x_t = [s_t, (s_{t-1}, onehot a_{t-1}), ..., (s_{t-H}, onehot a_{t-H})]
                 most recent first; entries before the episode start are zeros
                 (LunarLander: 8 + 10 x (8 + 4) = 128 inputs)
    Q_off        the calm pure-offline Q, unchanged: it sees ONLY s_t (the first block of x_t)
    Q_on         new Q-network ([256, 256] + LayerNorm, as the backbone) on the full x_t
    offline data the same augmentation, rebuilt from the dataset's episode order (datasets are stored
                 episode by episode; an episode boundary = next_observations[i] != observations[i+1],
                 checked: the breaks coincide exactly with terminal/time-out flags)

Output: code/runs/o2o/opt_history/... (calm) or code/runs/o2o_wind_<P>/opt_history/... (--wind-power P)

Run:
    python o2o_opt_history.py --envs LunarLander-v3 --datasets expert --seeds 0 --wind-power 15
    python o2o_opt_history.py --context delta --envs LunarLander-v3 --datasets expert --seeds 0 --wind-power 15
"""

import gymnasium as gym
import numpy as np
import torch.nn as nn

import ddqn_shared as shared
from o2o_opt_style import OPTArm


# ======================================================================================
# SECTION 1: PARAMETERS
# ======================================================================================

HISTORY_LENGTH = 10       # H: past (state, action) pairs in Q_on's input (ReLCE: last 10 transitions)
# Version a (owner 2026-12-07, after the H = 10 diagnosis): compact context = [s_t, s_t - s_{t-1}, onehot a_{t-1}]
# (LunarLander 20 inputs), zeros at the episode start. Run with --context delta (output tag opt_delta).


# ======================================================================================
# SECTION 2: HISTORY OBSERVATION (online env and offline data use the same layout)
# ======================================================================================

class HistoryWrapper(gym.Wrapper):
    """Observation -> [s_t, (s_{t-1}, onehot a_{t-1}), ..., (s_{t-H}, onehot a_{t-H})]."""

    def __init__(self, env, history_length):
        super().__init__(env)
        self.base_size = env.observation_space.shape[0]
        self.num_actions = env.action_space.n
        self.history_length = history_length
        size = self.base_size + history_length * (self.base_size + self.num_actions)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), np.float32)

    def _augment(self, observation):
        return np.concatenate([np.asarray(observation, np.float32), self.history.ravel()])

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.history = np.zeros((self.history_length, self.base_size + self.num_actions), np.float32)
        self.last_observation = np.asarray(observation, np.float32)
        return self._augment(observation), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        entry = np.zeros(self.base_size + self.num_actions, np.float32)
        entry[:self.base_size] = self.last_observation
        entry[self.base_size + int(action)] = 1.0
        self.history[1:] = self.history[:-1]          # shift: most recent first
        self.history[0] = entry
        self.last_observation = np.asarray(observation, np.float32)
        return self._augment(observation), reward, terminated, truncated, info


def history_blocks(observations, actions, episode_ids, anchor, history_length, num_actions):
    """History part for each row i, made of the pairs (s_j, a_j) with j = anchor[i] - k, k = 1..H,
    kept only when j is inside the same episode (else zeros)."""
    n, base = observations.shape
    out = np.zeros((n, history_length, base + num_actions), np.float32)
    rows = np.arange(n)
    for k in range(1, history_length + 1):
        j = anchor - k
        valid = (j >= 0) & (episode_ids[np.clip(j, 0, n - 1)] == episode_ids)
        jj = j[valid]
        out[rows[valid], k - 1, :base] = observations[jj]
        out[rows[valid], k - 1, base + actions[jj]] = 1.0
    return out.reshape(n, -1)


def augment_dataset(buffer, history_length, num_actions):
    """Offline ReplayBuffer -> new ReplayBuffer whose (next_)observations carry the history."""
    n = buffer.size
    obs, act, next_obs = buffer.observations[:n], buffer.actions[:n], buffer.next_observations[:n]
    starts = np.ones(n, dtype=bool)
    starts[1:] = np.any(next_obs[:-1] != obs[1:], axis=1)     # new episode where the chain breaks
    episode_ids = np.cumsum(starts)
    rows = np.arange(n)
    hist = history_blocks(obs, act, episode_ids, rows, history_length, num_actions)
    # s'_i is followed by the history (s_i, a_i), (s_{i-1}, a_{i-1}), ...: anchor = i + 1
    next_hist = history_blocks(obs, act, episode_ids, rows + 1, history_length, num_actions)
    size = obs.shape[1] + hist.shape[1]
    out = shared.ReplayBuffer(n, size)
    out.observations[:] = np.concatenate([obs, hist], axis=1)
    out.next_observations[:] = np.concatenate([next_obs, next_hist], axis=1)
    out.actions[:], out.rewards[:], out.terminals[:] = act, buffer.rewards[:n], buffer.terminals[:n]
    out.size, out.next_index = n, 0
    return out


def to_delta(x, base_size):
    """[s_t, s_{t-1}, onehot a_{t-1}] (H = 1) -> [s_t, s_t - s_{t-1}, onehot a_{t-1}]; zeros stay zeros
    at the episode start (no previous action). Works on a single observation or a batch."""
    x = np.array(x, np.float32, copy=True)
    has_previous = x[..., 2 * base_size:].sum(axis=-1, keepdims=True) > 0
    x[..., base_size:2 * base_size] = np.where(
        has_previous, x[..., :base_size] - x[..., base_size:2 * base_size], 0.0)
    return x


class DeltaWrapper(gym.Wrapper):
    """HistoryWrapper with H = 1, previous state replaced by the state change s_t - s_{t-1}."""

    def __init__(self, env):
        super().__init__(HistoryWrapper(env, 1))
        self.base_size = self.env.base_size
        self.observation_space = self.env.observation_space

    def reset(self, **kwargs):
        x, info = self.env.reset(**kwargs)
        return to_delta(x, self.base_size), info

    def step(self, action):
        x, reward, terminated, truncated, info = self.env.step(action)
        return to_delta(x, self.base_size), reward, terminated, truncated, info


class CurrentStateOnly(nn.Module):
    """Lets the calm Q_off (input s_t) take the augmented observation: uses its first block only."""

    def __init__(self, q_network, base_size):
        super().__init__()
        self.q, self.base_size = q_network, base_size

    def forward(self, observations):
        return self.q(observations[:, :self.base_size])


# ======================================================================================
# SECTION 3: THE ARM (OPT-style; only the inputs change)
# ======================================================================================

class OPTHistoryArm(OPTArm):
    def __init__(self):
        super().__init__()
        self.name = "o2o_opt_history"
        self.history_length = HISTORY_LENGTH

    def wrap_env(self, env):
        self.base_size, self.num_actions = env.observation_space.shape[0], env.action_space.n
        return HistoryWrapper(env, self.history_length)

    def transform_dataset(self, buffer):
        return augment_dataset(buffer, self.history_length, self.num_actions)

    def setup(self, offline_path, offline_buffer, observation_size, num_actions):
        q_off, target_off, self.optimizer_off = shared.load_offline_model(
            offline_path, self.base_size, num_actions)
        self.q_off = CurrentStateOnly(q_off, self.base_size)
        self.target_off = CurrentStateOnly(target_off, self.base_size)
        # New critic on the full history observation: fresh weights, target copy, Adam.
        self.q_on, self.target_on, self.optimizer_on = shared.build_q_networks(
            observation_size, num_actions)
        self.offline_buffer = offline_buffer


class OPTDeltaArm(OPTHistoryArm):
    """Version a: Q_on sees [s_t, s_t - s_{t-1}, onehot a_{t-1}]."""

    def __init__(self):
        super().__init__()
        self.name = "o2o_opt_delta"
        self.history_length = 1
        self.context = "delta"

    def wrap_env(self, env):
        self.base_size, self.num_actions = env.observation_space.shape[0], env.action_space.n
        return DeltaWrapper(env)

    def transform_dataset(self, buffer):
        out = augment_dataset(buffer, 1, self.num_actions)
        out.observations[:] = to_delta(out.observations, self.base_size)
        out.next_observations[:] = to_delta(out.next_observations, self.base_size)
        return out


if __name__ == "__main__":
    import sys
    if "--context" in sys.argv:                       # --context raw (default) | delta
        i = sys.argv.index("--context")
        context = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    else:
        context = "raw"
    if context == "delta":
        shared.o2o_main(OPTDeltaArm, "opt_delta", "Own method, version a: OPT-style + state change input")
    else:
        shared.o2o_main(OPTHistoryArm, "opt_history", "Own method: OPT-style + history input for Q_on")
