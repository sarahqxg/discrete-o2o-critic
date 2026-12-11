"""
O2O arm 3: OPT-style (Shin et al., ICML 2025): KEEP offline data, ADD a new Q-function Q_on.

Adapted from the OPT authors' code, https://github.com/sarahqxg/opt (algorithms/opt.py:
`Hot_Plug`, `online_pretrain()`, `online_train()`, the kappa schedule in the main loop), to the
shared discrete-action Double DQN backbone (CLAUDE.md section 8):

    Q_off      the pure-offline Q of the same (env, dataset, seed); Q, target and Adam state kept
    Q_on       NEW, randomly initialised, with its own target network and its own (fresh) Adam
    warm-up    shared K = 5k env steps; the frozen offline policy (argmax Q_off, epsilon 0.1) acts
    pre-train  at the end of the warm-up, 2K = 10k gradient steps on Q_on only (Q_off and the policy
               frozen), with OPT's META-ADAPTATION objective, per step:
                 1. L_off(θ): TD loss of Q_on on an OFFLINE batch; virtual SGD step
                    θ' = θ - 3e-4 ∇L_off (graph kept, like OPT's Hot_Plug with create_graph=True)
                 2. L_on(θ'): TD loss of the adapted Q_on on an ONLINE batch
                 3. w = min(L_off, L_on) / L_on (detached): the online term is never scaled up
                 4. gradient ∇L_off(θ) + w ∇θ L_on(θ'); one Adam step on θ (clipped to norm 10)
               TD targets use Q_on's target network at a' = argmax Q_off(s') (the frozen policy).
    policy     greedy / epsilon-greedy on the mixed Q = (1 - κ) Q_off + κ Q_on
    κ          linear 0.1 -> 0.9 from the end of the warm-up to KAPPA_DECAY_END online steps (as in
               OPT's main loop, where κ starts at its initial value after N_tau collection steps and
               reaches its end value at kappa_cool online steps); the same schedule for every dataset
    fine-tune  both Q_off and Q_on train with Double DQN TD (Huber, no CQL) on the SAME batch, 50%
               offline + 50% online (no balanced replay). Q_on's next action = argmax mixed Q(s').
               Q_off's next action: see Q_OFF_NEXT_ACTION below.
Losses are Huber (the shared backbone), not OPT's MSE; targets are hard copies every 250 steps.

Output: code/runs/o2o/opt_style/<env>/<dataset>/seed_<n>/ (calm) or code/runs/o2o_wind_<P>/opt_style/... (--wind-power P);
        eval.csv also logs κ

Run:
    python o2o_opt_style.py
    python o2o_opt_style.py --envs Acrobot-v1 --datasets expert --seeds 0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

import ddqn_shared as shared


# ======================================================================================
# SECTION 1: PARAMETERS OF THIS ARM (shared values live in ddqn_shared.py)
# ======================================================================================

OFFLINE_FRACTION = shared.RETAINED_OFFLINE_FRACTION   # 0.5: offline data is KEPT
# Next action in Q_off's TD target during fine-tuning:
#   "mixed": argmax of the mixed Q, like Q_on (OPT updates BOTH critics with the policy's next
#            action: the same `actor_target(next_state)` in online_train() for critic and opt_critic)
#   "own":   argmax Q_off (plain Double DQN, as in the other two arms)
# Owner decision 2026-12-03: "mixed" (faithful to OPT).
Q_OFF_NEXT_ACTION = "mixed"
LOG_PERIOD_PRETRAIN = 1_000       # loss row every this many pre-training steps


# ======================================================================================
# SECTION 2: MIXED Q (the OPT-style policy)
# ======================================================================================

class MixedQ(nn.Module):
    """(1 - κ) Q_off + κ Q_on; behaves like a QNetwork for acting and evaluation."""

    def __init__(self, q_off, q_on, kappa):
        super().__init__()
        self.q_off, self.q_on, self.kappa = q_off, q_on, kappa

    def forward(self, observations):
        return (1.0 - self.kappa) * self.q_off(observations) + self.kappa * self.q_on(observations)


def kappa_at(online_step, env_name):
    """Linear κ from KAPPA_START at the end of the warm-up to KAPPA_END at KAPPA_DECAY_END."""
    start, end = shared.WARMUP_STEPS, shared.KAPPA_DECAY_END[env_name]
    progress = min(max((online_step - start) / (end - start), 0.0), 1.0)
    return shared.KAPPA_START + progress * (shared.KAPPA_END - shared.KAPPA_START)


# ======================================================================================
# SECTION 3: THE ARM
# ======================================================================================

class OPTArm:
    def __init__(self):
        self.name = "o2o_opt_style"
        self.offline_fraction = OFFLINE_FRACTION
        self.q_off_next_action = Q_OFF_NEXT_ACTION
        self.pretrained = False
        self.env_name = None              # set by run_o2o() before setup()

    def setup(self, offline_path, offline_buffer, observation_size, num_actions):
        self.q_off, self.target_off, self.optimizer_off = shared.load_offline_model(
            offline_path, observation_size, num_actions)
        # New critic: fresh weights, fresh target copy, fresh Adam.
        self.q_on, self.target_on, self.optimizer_on = shared.build_q_networks(
            observation_size, num_actions)
        self.offline_buffer = offline_buffer

    # --- policy ------------------------------------------------------------------------------
    def acting_q(self, online_step):
        """Frozen offline policy until Q_on is pre-trained, then the mixed Q with κ(step)."""
        if not self.pretrained:
            return self.q_off
        return MixedQ(self.q_off, self.q_on, kappa_at(online_step, self.env_name))

    # --- online pre-training of Q_on (meta-adaptation) -----------------------------------
    def _td_targets(self, batch_tensors, next_actions):
        _, _, rewards, next_observations, terminals = batch_tensors
        with torch.no_grad():
            next_q = self.target_on(next_observations).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            return rewards + shared.GAMMA * (1.0 - terminals) * next_q

    def _meta_step(self, offline_batch, online_batch):
        off = [torch.as_tensor(x, device=shared.DEVICE) for x in offline_batch]
        on = [torch.as_tensor(x, device=shared.DEVICE) for x in online_batch]
        with torch.no_grad():   # policy during pre-training = frozen offline policy
            off_next = self.q_off(off[3]).argmax(dim=1)
            on_next = self.q_off(on[3]).argmax(dim=1)
        y_off, y_on = self._td_targets(off, off_next), self._td_targets(on, on_next)

        params = dict(self.q_on.named_parameters())
        # 1. offline loss and virtual SGD step (graph kept -> second-order gradient, like OPT)
        q_off_taken = functional_call(self.q_on, params, (off[0],)).gather(
            1, off[1].unsqueeze(1)).squeeze(1)
        loss_off = F.huber_loss(q_off_taken, y_off, delta=shared.HUBER_DELTA)
        grads = torch.autograd.grad(loss_off, list(params.values()), create_graph=True)
        adapted = {name: p - shared.OPT_INNER_LR * g
                   for (name, p), g in zip(params.items(), grads)}
        # 2. online loss of the adapted parameters
        q_on_taken = functional_call(self.q_on, adapted, (on[0],)).gather(
            1, on[1].unsqueeze(1)).squeeze(1)
        loss_on = F.huber_loss(q_on_taken, y_on, delta=shared.HUBER_DELTA)
        # 3. weight so the online term is never scaled up
        weight = (torch.minimum(loss_off, loss_on) / loss_on).detach()
        # 4. combined gradient, one Adam step on the original parameters
        total = loss_off + weight * loss_on
        self.optimizer_on.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.q_on.parameters(), shared.MAX_GRAD_NORM)
        self.optimizer_on.step()
        return {"pretrain_loss_off": loss_off.item(), "pretrain_loss_on": loss_on.item(),
                "pretrain_weight": weight.item()}

    def end_of_warmup(self, online_buffer, log):
        for step in range(1, shared.OPT_PRETRAIN_STEPS + 1):
            losses = self._meta_step(self.offline_buffer.sample(shared.BATCH_SIZE),
                                     online_buffer.sample(shared.BATCH_SIZE))
            if step % shared.TARGET_UPDATE_INTERVAL == 0:
                shared.hard_update(self.target_on, self.q_on)
            if step % LOG_PERIOD_PRETRAIN == 0:
                log.log({"online_step": shared.WARMUP_STEPS, "pretrain_step": step, **losses})
        shared.hard_update(self.target_on, self.q_on)
        self.pretrained = True

    # --- fine-tuning ------------------------------------------------------------------------
    def gradient_step(self, online_buffer, online_step):
        batch = shared.sample_mixed_batch(self.offline_buffer, online_buffer, shared.BATCH_SIZE,
                                          self.offline_fraction)
        next_observations = torch.as_tensor(batch[3], device=shared.DEVICE)
        with torch.no_grad():
            mixed_next = MixedQ(self.q_off, self.q_on,
                                kappa_at(online_step, self.env_name))(next_observations).argmax(dim=1)
        off_next = mixed_next if self.q_off_next_action == "mixed" else None   # None -> own argmax
        losses_off = shared.double_dqn_update(self.q_off, self.target_off, self.optimizer_off,
                                              batch, next_actions=off_next)
        losses_on = shared.double_dqn_update(self.q_on, self.target_on, self.optimizer_on,
                                             batch, next_actions=mixed_next)
        return {**{f"off_{k}": v for k, v in losses_off.items()},
                **{f"on_{k}": v for k, v in losses_on.items()},
                "kappa": kappa_at(online_step, self.env_name)}

    def update_targets(self):
        shared.hard_update(self.target_off, self.q_off)
        shared.hard_update(self.target_on, self.q_on)

    def extra_eval_fields(self, online_step):
        return {"kappa": kappa_at(online_step, self.env_name) if self.pretrained else 0.0}

    def state(self):
        return {"q_off": self.q_off.state_dict(), "target_off": self.target_off.state_dict(),
                "optimizer_off": self.optimizer_off.state_dict(),
                "q_on": self.q_on.state_dict(), "target_on": self.target_on.state_dict(),
                "optimizer_on": self.optimizer_on.state_dict(), "pretrained": self.pretrained}


if __name__ == "__main__":
    shared.o2o_main(OPTArm, "opt_style", "O2O arm: OPT-style")
