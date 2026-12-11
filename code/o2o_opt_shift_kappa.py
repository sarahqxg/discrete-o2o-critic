"""
OWN METHOD, option 1 (experimental, owner request 2026-12-08): OPT-style with a SHIFT-AWARE κ.

Why: the fixed-κ control (diary 2026-12-08) showed that OPT's ramp κ 0.1 -> 0.9 over 150k relies on the old critic too
long when the online dynamics differ from the offline data (wind: fixed κ = 0.5 beat OPT, often above its 5-seed range),
while in calm conditions OPT's ramp is already as good. OPT states the rule itself (Shin et al., ICML 2025, Sec. 3.2):
"When the discrepancy between the offline dataset and newly collected online samples is small, Q_off-pt remains
reliable ... a smaller κ", and tunes κ by hand per dataset (App. H, Table 15). Here the discrepancy is MEASURED.

Discrepancy measure (DARC, Eysenbach et al., ICLR 2021, arXiv 2006.13916): the two domain classifiers of
o2o_opt_dynamics_weight.py, c_sas(s, a, Δs) and c_sa(s, a), trained offline (label 0) vs online (label 1) on balanced
batches. Their logit difference estimates log p_online(s'|s,a) - log p_offline(s'|s,a). Its mean over ONLINE transitions
estimates the KL divergence between the online and offline dynamics:
    KL_hat = mean_{(s,a,s') ~ online} [logit_sas - logit_sa]          (clipped at 0)
    shift  = 1 - exp(-KL_hat)                                         (0 = same dynamics, -> 1 = very different)
shift is an exponential moving average (SHIFT_EMA) of the per-update estimate on a fresh online batch.

κ rule:
    κ(t) = max( κ_OPT(t),  KAPPA_START + (KAPPA_END - KAPPA_START) * shift_t )
κ_OPT(t) = OPT's linear ramp. Same dynamics (shift ≈ 0) -> exactly OPT; large shift -> rely on the new critic early.
The classifiers are only used for κ (NO weighting of the TD loss, unlike idea 2). Everything else is OPT-style.

Classifiers: pre-trained CLASSIFIER_PRETRAIN_STEPS at the end of the warm-up (before OPT's Q_on pre-training), then one
step per fine-tuning gradient step (settings as in idea 2).

Output: code/runs/o2o[_wind_<P>]/opt_shift_kappa/...   (train_log.csv logs kl_hat, shift, kappa)

Run:
    python o2o_opt_shift_kappa.py --envs LunarLander-v3 --datasets expert --seeds 0 --wind-power 15
"""

import math

import numpy as np
import torch

import ddqn_shared as shared
from o2o_opt_style import OPTArm, MixedQ, kappa_at
from o2o_opt_dynamics_weight import DynamicsGap, CLASSIFIER_PRETRAIN_STEPS


# ======================================================================================
# SECTION 1: PARAMETERS
# ======================================================================================

SHIFT_EMA = 0.99                 # shift <- 0.99 shift + 0.01 estimate (one estimate per gradient step)
SHIFT_BATCH = shared.BATCH_SIZE  # online transitions per KL estimate


# ======================================================================================
# SECTION 2: THE ARM
# ======================================================================================

class OPTShiftKappaArm(OPTArm):
    def __init__(self):
        super().__init__()
        self.name = "o2o_opt_shift_kappa"
        self.shift = 0.0
        self.kl_hat = 0.0

    def setup(self, offline_path, offline_buffer, observation_size, num_actions):
        super().setup(offline_path, offline_buffer, observation_size, num_actions)
        n = offline_buffer.size
        delta_std = (offline_buffer.next_observations[:n] - offline_buffer.observations[:n]).std(axis=0) + 1e-6
        self.gap = DynamicsGap(observation_size, num_actions, delta_std)

    # --- shift estimate ------------------------------------------------------------------------
    @torch.no_grad()
    def _kl_estimate(self, online_buffer):
        sa, sas = self.gap._inputs(online_buffer.sample(SHIFT_BATCH))
        log_ratio = self.gap.c_sas(sas).squeeze(1) - self.gap.c_sa(sa).squeeze(1)
        return max(float(log_ratio.mean()), 0.0)

    def _update_shift(self, online_buffer):
        kl = self._kl_estimate(online_buffer)
        self.kl_hat = SHIFT_EMA * self.kl_hat + (1 - SHIFT_EMA) * kl
        self.shift = 1.0 - math.exp(-self.kl_hat)

    def kappa(self, online_step):
        floor = shared.KAPPA_START + (shared.KAPPA_END - shared.KAPPA_START) * self.shift
        return max(kappa_at(online_step, self.env_name), floor)

    # --- policy --------------------------------------------------------------------------------
    def acting_q(self, online_step):
        if not self.pretrained:
            return self.q_off
        return MixedQ(self.q_off, self.q_on, self.kappa(online_step))

    def extra_eval_fields(self, online_step):
        return {"kappa": self.kappa(online_step) if self.pretrained else 0.0, "shift": self.shift,
                "kl_hat": self.kl_hat}

    # --- end of warm-up: classifiers first, then OPT's pre-training ----------------------------
    def end_of_warmup(self, online_buffer, log):
        for step in range(1, CLASSIFIER_PRETRAIN_STEPS + 1):
            losses = self.gap.train_step(self.offline_buffer.sample(shared.BATCH_SIZE),
                                         online_buffer.sample(shared.BATCH_SIZE))
            if step % 500 == 0:
                # classifier pre-training rows: pretrain_step < 0, pretrain_loss_off = c_sas BCE, pretrain_loss_on = c_sa BCE
                log.log({"online_step": shared.WARMUP_STEPS, "pretrain_step": -step,
                         "pretrain_loss_off": losses["cls_loss_sas"],
                         "pretrain_loss_on": losses["cls_loss_sa"], "pretrain_weight": float("nan")})
        # initial estimate: average over several fresh batches
        self.kl_hat = float(np.mean([self._kl_estimate(online_buffer) for _ in range(20)]))
        self.shift = 1.0 - math.exp(-self.kl_hat)
        super().end_of_warmup(online_buffer, log)

    # --- fine-tuning: OPT's step with the shift-aware κ ----------------------------------------
    def gradient_step(self, online_buffer, online_step):
        cls_losses = self.gap.train_step(self.offline_buffer.sample(shared.BATCH_SIZE),
                                         online_buffer.sample(shared.BATCH_SIZE))
        self._update_shift(online_buffer)
        kappa = self.kappa(online_step)
        batch = shared.sample_mixed_batch(self.offline_buffer, online_buffer, shared.BATCH_SIZE,
                                          self.offline_fraction)
        next_observations = torch.as_tensor(batch[3], device=shared.DEVICE)
        with torch.no_grad():
            mixed_next = MixedQ(self.q_off, self.q_on, kappa)(next_observations).argmax(dim=1)
        off_next = mixed_next if self.q_off_next_action == "mixed" else None
        losses_off = shared.double_dqn_update(self.q_off, self.target_off, self.optimizer_off,
                                              batch, next_actions=off_next)
        losses_on = shared.double_dqn_update(self.q_on, self.target_on, self.optimizer_on,
                                             batch, next_actions=mixed_next)
        return {**{f"off_{k}": v for k, v in losses_off.items()},
                **{f"on_{k}": v for k, v in losses_on.items()},
                "kappa": kappa, "kl_hat": self.kl_hat, "shift": self.shift, **cls_losses}

    def state(self):
        return {**super().state(), "c_sas": self.gap.c_sas.state_dict(), "c_sa": self.gap.c_sa.state_dict()}


if __name__ == "__main__":
    shared.o2o_main(OPTShiftKappaArm, "opt_shift_kappa", "Own method, option 1: OPT-style + shift-aware κ")
