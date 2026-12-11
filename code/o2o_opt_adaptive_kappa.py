"""
OWN METHOD, idea 3 (experimental, owner request 2026-12-07): OPT-style with an ADAPTIVE κ.

Why: OPT mixes the two critics as (1 - κ) Q_off + κ Q_on and HAND-TUNES the κ schedule per dataset (Shin et al.,
ICML 2025, App. H, Table 15: random κ = 1 throughout; medium 0.3 -> 0.9 over 150k; medium-replay 0.1 -> 0.9 over
150k; Antmaze/Adroit 0.1 -> 0.9 over 100k-250k). Their stated rule (Sec. 3.2): "When the discrepancy between the
offline dataset and newly collected online samples is small, Q_off-pt remains reliable ... a smaller κ" and
"κ is incrementally increased to shift the reliance towards the more rapidly adapting Q_on-pt". Our main
experiment uses one fixed schedule 0.1 -> 0.9 over 150k for every dataset (fairness). Here κ is set ONLINE from
data instead, so no per-dataset tuning is needed. Two modes (--kappa-mode):

  error   reliability weighting. After every training episode, each critic's accuracy on that episode is measured
          as the mean |Q(s_t, a_t) - G_t| (G_t = discounted return-to-go actually observed), with the CURRENT
          networks; e_off, e_on are exponential moving averages over episodes (KAPPA_ERROR_EMA). Then
              κ = e_off / (e_off + e_on)       (inverse-error weights: w_on ∝ 1/e_on, w_off ∝ 1/e_off)
          clipped to [KAPPA_MIN, KAPPA_MAX]. This is OPT's own rule made measurable: rely on the critic that
          currently predicts the online returns better. (Inverse-error combination is the classic forecast
          combination rule; Online Weighted Q-Ensembles, arXiv 2209.15078, likewise give critics with larger TD
          error smaller weight.)
  bandit  ROAD-style selection (Yang et al., IJCAI 2026, reference/yang2026road.pdf, Eq. 7): candidate κ values
          KAPPA_ARMS; each training episode uses one κ chosen by sliding-window UCB,
              κ_k = argmax_κ  mean_R(κ) + sqrt(c log(min(k, τ)) / N_k(τ, κ)),
          window τ = BANDIT_WINDOW episodes, c = 2.0 (ROAD's value). Reward = the episode's training return,
          standardised by the running mean/std of all training returns so far (ROAD uses a surrogate objective
          because raw returns are noisy; here the return itself is the simplest performance signal).
          The greedy evaluation uses the κ in force at that moment (as in error mode).
  fixed   CONTROL (owner 2026-12-08): κ = KAPPA_FIXED (0.5) constant from the end of pre-training on, no adaptation.
          Both adaptive modes stayed near κ ≈ 0.5 on average; this separates "κ = 0.5 instead of OPT's 0.1 -> 0.9 ramp"
          from the effect of adapting/switching κ.

Everything else is OPT-style unchanged (warm-up, meta-adaptation pre-training with the frozen offline policy,
50/50 batches, both critics trained, Q_on and Q_off TD next action = argmax of the mixed Q with the CURRENT κ).
Until the first episode that starts after pre-training ends, κ = KAPPA_MIN (= OPT's starting value); the
episode in progress when pre-training ends is not used to update κ.

Output: code/runs/o2o[_wind_<P>]/opt_kappa_<mode>/...   (eval.csv logs κ; kappa_log.csv logs κ per episode)

Run:
    python o2o_opt_adaptive_kappa.py --kappa-mode error --envs LunarLander-v3 --datasets expert --seeds 0 --wind-power 15
"""

import argparse
import math
import os
import sys

import numpy as np
import torch

import ddqn_shared as shared
from o2o_opt_style import OPTArm, MixedQ


# ======================================================================================
# SECTION 1: PARAMETERS
# ======================================================================================

KAPPA_MIN, KAPPA_MAX = 0.1, 0.9          # the range of OPT's schedule in the main experiment
KAPPA_ERROR_EMA = 0.9                    # error mode: e <- 0.9 e + 0.1 e_episode
KAPPA_ARMS = (0.1, 0.3, 0.5, 0.7, 0.9)   # bandit mode: candidate κ values
BANDIT_WINDOW = 100                      # bandit mode: sliding window τ (episodes)
BANDIT_C = 2.0                           # bandit mode: UCB exploration constant (ROAD: c = 2.0)
KAPPA_FIXED = 0.5                        # fixed mode (control): constant κ


# ======================================================================================
# SECTION 2: THE ARM
# ======================================================================================

class OPTAdaptiveKappaArm(OPTArm):
    def __init__(self, mode):
        super().__init__()
        assert mode in ("error", "bandit", "fixed")
        self.name = f"o2o_opt_kappa_{mode}"
        self.kappa_mode = mode
        self.kappa = KAPPA_FIXED if mode == "fixed" else KAPPA_MIN
        self.kappa_min, self.kappa_max = KAPPA_MIN, KAPPA_MAX
        self.episode = []                      # (observation, action, reward) of the running episode
        self.skip_episode = False              # True while an episode that began before pre-training ended runs
        self.e_off = self.e_on = None          # error mode
        self.history = []                      # bandit mode: (arm index, raw return) per episode
        self.arm_index = 0
        self.kappa_log = None

    # --- κ used everywhere OPT used the schedule ----------------------------------------------
    def acting_q(self, online_step):
        if not self.pretrained:
            return self.q_off
        return MixedQ(self.q_off, self.q_on, self.kappa)

    def extra_eval_fields(self, online_step):
        return {"kappa": self.kappa if self.pretrained else 0.0}

    # --- episode bookkeeping (hook called by run_o2o after every env step) ---------------------
    def observe_step(self, observation, action, reward, terminated, truncated, online_step):
        done = terminated or truncated
        if not self.pretrained or self.skip_episode:
            # The episode running when pre-training ends began under the frozen offline policy, so it is not a
            # complete episode under any κ: it is not used to update κ (bandit reward / error estimate).
            self.skip_episode = not done          # skip until that episode ends
            return
        self.episode.append((np.asarray(observation, np.float32), int(action), float(reward)))
        if terminated or truncated:
            self._end_of_episode(online_step)
            self.episode = []

    def _end_of_episode(self, online_step):
        observations = torch.as_tensor(np.stack([e[0] for e in self.episode]))
        actions = torch.as_tensor([e[1] for e in self.episode]).unsqueeze(1)
        rewards = [e[2] for e in self.episode]
        row = {"online_step": online_step, "episode_return": sum(rewards), "kappa_used": self.kappa}
        if self.kappa_mode == "error":
            returns_to_go, running = np.zeros(len(rewards), np.float32), 0.0
            for t in reversed(range(len(rewards))):
                running = rewards[t] + shared.GAMMA * running
                returns_to_go[t] = running
            g = torch.as_tensor(returns_to_go)
            with torch.no_grad():
                err_off = (self.q_off(observations).gather(1, actions).squeeze(1) - g).abs().mean().item()
                err_on = (self.q_on(observations).gather(1, actions).squeeze(1) - g).abs().mean().item()
            b = KAPPA_ERROR_EMA
            self.e_off = err_off if self.e_off is None else b * self.e_off + (1 - b) * err_off
            self.e_on = err_on if self.e_on is None else b * self.e_on + (1 - b) * err_on
            self.kappa = float(np.clip(self.e_off / (self.e_off + self.e_on + 1e-8), KAPPA_MIN, KAPPA_MAX))
            row.update({"err_off": err_off, "err_on": err_on, "ema_off": self.e_off, "ema_on": self.e_on})
        elif self.kappa_mode == "bandit":
            self.history.append((self.arm_index, sum(rewards)))
            self.arm_index = self._ucb_arm()
            self.kappa = KAPPA_ARMS[self.arm_index]
        row["kappa_next"] = self.kappa
        if self.kappa_log is not None:
            self.kappa_log.log(row)

    # --- bandit helpers -------------------------------------------------------------------------
    def _window_stats(self):
        returns = np.array([r for _, r in self.history])
        mean, std = returns.mean(), returns.std() + 1e-8           # standardise by ALL returns so far
        window = self.history[-BANDIT_WINDOW:]
        sums, counts = np.zeros(len(KAPPA_ARMS)), np.zeros(len(KAPPA_ARMS))
        for arm, r in window:
            sums[arm] += (r - mean) / std
            counts[arm] += 1
        return sums, counts

    def _ucb_arm(self):
        sums, counts = self._window_stats()
        if np.any(counts == 0):
            return int(np.argmin(counts))                          # try every arm in the window first
        k = len(self.history)
        bonus = np.sqrt(BANDIT_C * math.log(min(k, BANDIT_WINDOW)) / counts)
        return int(np.argmax(sums / counts + bonus))

    # --- fine-tuning: OPT's step with the adaptive κ -------------------------------------------
    def gradient_step(self, online_buffer, online_step):
        batch = shared.sample_mixed_batch(self.offline_buffer, online_buffer, shared.BATCH_SIZE,
                                          self.offline_fraction)
        next_observations = torch.as_tensor(batch[3], device=shared.DEVICE)
        with torch.no_grad():
            mixed_next = MixedQ(self.q_off, self.q_on, self.kappa)(next_observations).argmax(dim=1)
        off_next = mixed_next if self.q_off_next_action == "mixed" else None
        losses_off = shared.double_dqn_update(self.q_off, self.target_off, self.optimizer_off,
                                              batch, next_actions=off_next)
        losses_on = shared.double_dqn_update(self.q_on, self.target_on, self.optimizer_on,
                                             batch, next_actions=mixed_next)
        return {**{f"off_{k}": v for k, v in losses_off.items()},
                **{f"on_{k}": v for k, v in losses_on.items()}, "kappa": self.kappa}


if __name__ == "__main__":
    # --kappa-mode is this script's own option; the rest goes to shared.o2o_main
    mode_parser = argparse.ArgumentParser(add_help=False)
    mode_parser.add_argument("--kappa-mode", choices=("error", "bandit", "fixed"))
    known, rest = mode_parser.parse_known_args()
    if known.kappa_mode is None and not ({"-h", "--help"} & set(rest)):
        raise SystemExit("--kappa-mode error|bandit|fixed is required")
    mode = known.kappa_mode or "error"
    sys.argv = [sys.argv[0]] + rest

    def make_arm():
        arm = OPTAdaptiveKappaArm(mode)
        original_setup = arm.setup

        def setup_with_log(offline_path, offline_buffer, observation_size, num_actions):
            original_setup(offline_path, offline_buffer, observation_size, num_actions)
            # kappa_log.csv next to the run's other logs: offline_path tells us (env, dataset, seed)
            parts = offline_path.split(os.sep)
            env_name, dataset, seed_dir = parts[-4], parts[-3], parts[-2]
            arm.kappa_log = shared.CsvLogger(os.path.join(arm.output_root, env_name, dataset, seed_dir,
                                                          "kappa_log.csv"))
        arm.setup = setup_with_log
        return arm

    # o2o_main builds the output root; repeat its rule here (same options) so the arm can find its run folder
    root_parser = argparse.ArgumentParser(add_help=False)
    root_parser.add_argument("--wind-power", type=float, default=None)
    root_parser.add_argument("--tag", default=f"opt_kappa_{mode}")
    root_args, _ = root_parser.parse_known_args()
    wind = root_args.wind_power
    output_root = os.path.join(shared.ARTIFACT_ROOT,
                               f"o2o_{shared.wind_tag(wind)}" if wind else "o2o", root_args.tag)

    def make_arm_with_root():
        arm = make_arm()
        arm.output_root = output_root
        return arm

    shared.o2o_main(make_arm_with_root, f"opt_kappa_{mode}", f"Own method, idea 3: OPT + adaptive κ ({mode})")
