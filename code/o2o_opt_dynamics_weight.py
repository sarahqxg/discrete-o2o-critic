"""
OWN METHOD, idea 2 (experimental, owner request 2026-12-07): OPT-style + DYNAMICS-WEIGHTED offline data.

Motivation: in the wind experiment the offline data is calm while the online env is windy. Keeping offline data
helps (OPT and Std beat WSRL at every wind level), but a calm transition (s, a, s') is partly wrong for the windy
dynamics. Idea: trust each offline transition according to how plausible it is under the ONLINE dynamics.

Sources:
  DARC (Eysenbach et al., ICLR 2021, arXiv 2006.13916): two domain classifiers, on (s, a, s') and on (s, a); the
      difference of their logits estimates log p_target(s'|s,a) - log p_source(s'|s,a) (the (s, a) classifier
      removes the part due to different state-action visitation). "DARC is applicable to any MaxEnt RL algorithm".
  H2O (Niu et al., NeurIPS 2022, arXiv 2206.13464): uses such a dynamics-gap estimate to re-weight the less trusted
      data inside a CQL-style value learner.

Here (discrete actions, Double DQN, on top of OPT-style; everything in o2o_opt_style.py is unchanged except):
    classifiers  c_sas(s, a, Δs) and c_sa(s, a), MLP [64, 64], logit of "online (windy)"; Δs = s' - s scaled by the
                 offline data's per-dimension std (the wind shows up in the state change, which is small)
                 trained with BCE on balanced batches: 128 offline (label 0) + 128 online (label 1), Gaussian input
                 noise (std 0.1, DARC also trains its classifiers with input noise), Adam 3e-4
                 pre-trained CLASSIFIER_PRETRAIN_STEPS at the end of the warm-up, then 1 step per gradient step
    weight       w = clip(exp(logit_sas - logit_sa), 0, 1) for each OFFLINE transition in a batch: ~1 if the calm
                 transition is as plausible online, < 1 if it looks calm-only; online transitions keep weight 1
    use          fine-tuning TD loss of BOTH Q_off and Q_on = mean_i w_i * Huber_i on the usual 50/50 batch
                 (OPT's pre-training of Q_on is unchanged)

Output: code/runs/o2o_wind_<P>/opt_dynamics_weight/...   (train_log.csv also logs the weights and classifier losses)

Run:
    python o2o_opt_dynamics_weight.py --envs LunarLander-v3 --datasets expert --seeds 0 --wind-power 15
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ddqn_shared as shared
from o2o_opt_style import OPTArm, MixedQ, kappa_at


# ======================================================================================
# SECTION 1: PARAMETERS
# ======================================================================================

CLASSIFIER_HIDDEN = 64
CLASSIFIER_LR = 3e-4
CLASSIFIER_NOISE_STD = 0.1
CLASSIFIER_PRETRAIN_STEPS = 2_000
CLASSIFIER_STEPS_PER_UPDATE = 1
WEIGHT_MAX = 1.0                     # only DOWN-weight offline data (never trust it more than online data)


# ======================================================================================
# SECTION 2: DOMAIN CLASSIFIERS (DARC-style)
# ======================================================================================

def mlp(inputs):
    return nn.Sequential(nn.Linear(inputs, CLASSIFIER_HIDDEN), nn.ReLU(),
                         nn.Linear(CLASSIFIER_HIDDEN, CLASSIFIER_HIDDEN), nn.ReLU(),
                         nn.Linear(CLASSIFIER_HIDDEN, 1)).to(shared.DEVICE)


class DynamicsGap:
    """Estimates log p_online(s'|s,a) - log p_offline(s'|s,a) with two classifiers."""

    def __init__(self, observation_size, num_actions, delta_std):
        self.num_actions = num_actions
        self.delta_std = torch.as_tensor(delta_std, dtype=torch.float32, device=shared.DEVICE)
        self.c_sas = mlp(2 * observation_size + num_actions)
        self.c_sa = mlp(observation_size + num_actions)
        self.optimizer = torch.optim.Adam(list(self.c_sas.parameters()) + list(self.c_sa.parameters()),
                                          lr=CLASSIFIER_LR)

    def _inputs(self, batch):
        obs, actions, _, next_obs, _ = [torch.as_tensor(x, device=shared.DEVICE) for x in batch]
        onehot = F.one_hot(actions.long(), self.num_actions).float()
        sa = torch.cat([obs, onehot], dim=1)
        sas = torch.cat([sa, (next_obs - obs) / self.delta_std], dim=1)
        return sa, sas

    def train_step(self, offline_batch, online_batch):
        sa_off, sas_off = self._inputs(offline_batch)
        sa_on, sas_on = self._inputs(online_batch)
        sa, sas = torch.cat([sa_off, sa_on]), torch.cat([sas_off, sas_on])
        labels = torch.cat([torch.zeros(len(sa_off)), torch.ones(len(sa_on))]).to(shared.DEVICE)
        sa = sa + CLASSIFIER_NOISE_STD * torch.randn_like(sa)
        sas = sas + CLASSIFIER_NOISE_STD * torch.randn_like(sas)
        loss_sas = F.binary_cross_entropy_with_logits(self.c_sas(sas).squeeze(1), labels)
        loss_sa = F.binary_cross_entropy_with_logits(self.c_sa(sa).squeeze(1), labels)
        self.optimizer.zero_grad()
        (loss_sas + loss_sa).backward()
        self.optimizer.step()
        return {"cls_loss_sas": loss_sas.item(), "cls_loss_sa": loss_sa.item()}

    @torch.no_grad()
    def weights(self, batch):
        sa, sas = self._inputs(batch)
        log_ratio = self.c_sas(sas).squeeze(1) - self.c_sa(sa).squeeze(1)
        return torch.clamp(torch.exp(log_ratio), 0.0, WEIGHT_MAX).cpu().numpy()


# ======================================================================================
# SECTION 3: THE ARM
# ======================================================================================

class OPTDynamicsWeightArm(OPTArm):
    def __init__(self):
        super().__init__()
        self.name = "o2o_opt_dynamics_weight"
        self.classifier_pretrain_steps = CLASSIFIER_PRETRAIN_STEPS
        self.classifier_noise_std = CLASSIFIER_NOISE_STD
        self.weight_max = WEIGHT_MAX

    def setup(self, offline_path, offline_buffer, observation_size, num_actions):
        super().setup(offline_path, offline_buffer, observation_size, num_actions)
        n = offline_buffer.size
        delta_std = (offline_buffer.next_observations[:n] - offline_buffer.observations[:n]).std(axis=0) + 1e-6
        self.gap = DynamicsGap(observation_size, num_actions, delta_std)

    def end_of_warmup(self, online_buffer, log):
        for step in range(1, self.classifier_pretrain_steps + 1):
            losses = self.gap.train_step(self.offline_buffer.sample(shared.BATCH_SIZE),
                                         online_buffer.sample(shared.BATCH_SIZE))
            if step % 500 == 0:
                # classifier pre-training rows: pretrain_step < 0, pretrain_loss_off = c_sas BCE, pretrain_loss_on = c_sa BCE
                log.log({"online_step": shared.WARMUP_STEPS, "pretrain_step": -step,
                         "pretrain_loss_off": losses["cls_loss_sas"],
                         "pretrain_loss_on": losses["cls_loss_sa"], "pretrain_weight": float("nan")})
        super().end_of_warmup(online_buffer, log)     # OPT's Q_on pre-training, unchanged

    def gradient_step(self, online_buffer, online_step):
        for _ in range(CLASSIFIER_STEPS_PER_UPDATE):
            cls_losses = self.gap.train_step(self.offline_buffer.sample(shared.BATCH_SIZE),
                                             online_buffer.sample(shared.BATCH_SIZE))
        batch = shared.sample_mixed_batch(self.offline_buffer, online_buffer, shared.BATCH_SIZE,
                                          self.offline_fraction)
        num_offline = int(round(shared.BATCH_SIZE * self.offline_fraction))   # offline rows come first
        offline_part = tuple(x[:num_offline] for x in batch)
        w_off = self.gap.weights(offline_part)
        weights = np.concatenate([w_off, np.ones(shared.BATCH_SIZE - num_offline, np.float32)])

        next_observations = torch.as_tensor(batch[3], device=shared.DEVICE)
        with torch.no_grad():
            mixed_next = MixedQ(self.q_off, self.q_on,
                                kappa_at(online_step, self.env_name))(next_observations).argmax(dim=1)
        off_next = mixed_next if self.q_off_next_action == "mixed" else None
        losses_off = shared.double_dqn_update(self.q_off, self.target_off, self.optimizer_off, batch,
                                              next_actions=off_next, sample_weights=weights)
        losses_on = shared.double_dqn_update(self.q_on, self.target_on, self.optimizer_on, batch,
                                             next_actions=mixed_next, sample_weights=weights)
        return {**{f"off_{k}": v for k, v in losses_off.items()},
                **{f"on_{k}": v for k, v in losses_on.items()},
                "kappa": kappa_at(online_step, self.env_name),
                "offline_weight_mean": float(w_off.mean()),
                "offline_weight_below_half": float((w_off < 0.5).mean()),
                **cls_losses}

    def state(self):
        return {**super().state(), "c_sas": self.gap.c_sas.state_dict(), "c_sa": self.gap.c_sa.state_dict()}


if __name__ == "__main__":
    shared.o2o_main(OPTDynamicsWeightArm, "opt_dynamics_weight",
                    "Own method, idea 2: OPT-style + dynamics-weighted offline data")
