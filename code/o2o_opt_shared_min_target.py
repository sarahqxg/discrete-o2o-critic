"""
OWN METHOD, design A (experimental, owner request 2026-12-08): OPT-style with a SHARED PESSIMISTIC TARGET for the two
critics, acting on their equal-weight average.

Why: the fixed-κ control (diary 2026-12-08) showed that acting on the equal-weight average of the old and new critic
(κ = 0.5) beats OPT under a dynamics shift, most of all late in fine-tuning. Design A keeps that average for acting and
changes ONLY the critics' TD target: both critics learn from one shared, pessimistic target, the minimum of the two
target networks (instead of each critic bootstrapping from its own target network as in OPT).

Sources (literature notes in diary 2026-12-08):
  REDQ (Chen et al., ICLR 2021, arXiv 2101.05982): target = min over a random subset (M = 2) of an ensemble; policy on
      the ensemble mean. RLPD (Ball et al., ICML 2023, arXiv 2302.02948) and ENOTO (Zhao et al., arXiv 2306.06871) use the
      same pair-min target in O2O / online RL with offline data. With two critics the "random pair" is just both.
  Averaged-DQN (Anschel et al., ICML 2017, arXiv 1611.01929): act on the equal-weight average of Q estimates.

Everything is OPT-style (o2o_opt_style.py: warm-up, meta-adaptation pre-training of Q_on unchanged, 50/50 batches, both
critics trained) except, from the end of pre-training on:
    acting        greedy / ε-greedy on 0.5 Q_off + 0.5 Q_on           (= the fixed-κ control, KAPPA = 0.5)
    next action   a' = argmax_a [0.5 Q_off + 0.5 Q_on](s', a)          (as OPT: the action of the current policy)
    shared target y = r + γ (1 - done) min( Q_off_target(s', a'), Q_on_target(s', a') )   for BOTH critics
So the ONLY difference from the fixed-κ control (o2o_opt_adaptive_kappa.py --kappa-mode fixed) is the target.

Output: code/runs/o2o[_wind_<P>]/opt_shared_min/...   (train_log.csv also logs the mean |Q_off - Q_on| on the batch)

Run:
    python o2o_opt_shared_min_target.py --envs LunarLander-v3 --datasets expert --seeds 0 --wind-power 15
"""

import torch
import torch.nn as nn

import ddqn_shared as shared
from o2o_opt_style import OPTArm, MixedQ


# ======================================================================================
# SECTION 1: PARAMETERS
# ======================================================================================

KAPPA = 0.5        # equal-weight average of the two critics for acting and for the next action


# ======================================================================================
# SECTION 2: SHARED PESSIMISTIC TARGET
# ======================================================================================

class MinTarget(nn.Module):
    """Element-wise min of the two target networks; passed to double_dqn_update as the target network."""

    def __init__(self, target_off, target_on):
        super().__init__()
        self.target_off, self.target_on = target_off, target_on

    def forward(self, observations):
        return torch.minimum(self.target_off(observations), self.target_on(observations))


# ======================================================================================
# SECTION 3: THE ARM
# ======================================================================================

class OPTSharedMinArm(OPTArm):
    def __init__(self):
        super().__init__()
        self.name = "o2o_opt_shared_min"
        self.kappa = KAPPA

    def setup(self, offline_path, offline_buffer, observation_size, num_actions):
        super().setup(offline_path, offline_buffer, observation_size, num_actions)
        self.min_target = MinTarget(self.target_off, self.target_on)   # holds references: follows target updates

    def acting_q(self, online_step):
        if not self.pretrained:
            return self.q_off
        return MixedQ(self.q_off, self.q_on, self.kappa)

    def extra_eval_fields(self, online_step):
        return {"kappa": self.kappa if self.pretrained else 0.0}

    def gradient_step(self, online_buffer, online_step):
        batch = shared.sample_mixed_batch(self.offline_buffer, online_buffer, shared.BATCH_SIZE,
                                          self.offline_fraction)
        observations = torch.as_tensor(batch[0], device=shared.DEVICE)
        next_observations = torch.as_tensor(batch[3], device=shared.DEVICE)
        with torch.no_grad():
            mixed_next = MixedQ(self.q_off, self.q_on, self.kappa)(next_observations).argmax(dim=1)
            gap = (self.q_off(observations) - self.q_on(observations)).abs().mean().item()
        losses_off = shared.double_dqn_update(self.q_off, self.min_target, self.optimizer_off, batch,
                                              next_actions=mixed_next)
        losses_on = shared.double_dqn_update(self.q_on, self.min_target, self.optimizer_on, batch,
                                             next_actions=mixed_next)
        return {**{f"off_{k}": v for k, v in losses_off.items()},
                **{f"on_{k}": v for k, v in losses_on.items()},
                "kappa": self.kappa, "q_gap_abs_mean": gap}


if __name__ == "__main__":
    shared.o2o_main(OPTSharedMinArm, "opt_shared_min",
                    "Own method, design A: OPT-style + shared pessimistic min target, act on the critic average")
