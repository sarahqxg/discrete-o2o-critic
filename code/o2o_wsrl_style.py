"""
O2O arm 2: WSRL-style (Zhou et al., ICLR 2025): recalibrate the OLD Q, DISCARD offline data.

Starts from the pure-offline model (Q, target, Adam state kept, as WSRL keeps the optimizer state)
of the same (env, dataset, seed), runs the shared warm-up (K = 5k env steps, frozen offline policy,
epsilon 0.1, no updates) into an EMPTY online buffer, then fine-tunes the same Q with plain Double DQN
(no CQL) on online data only.

Reference: https://github.com/sarahqxg/wsrl, finetune.py: default `offline_data_ratio = 0.0` with
`online_sampling_method = "mixed"` (offline data never enters the buffer, lines 279-285 and 345-354),
warm-up with no updates (lines 338-342); never overridden by the WSRL launch scripts.
WSRL's UTD 4 and Q-ensemble are backbone choices and are NOT adopted. Its layer norm is in the shared
backbone for every arm (ddqn_shared.LAYER_NORM, decided 2026-12-06).

Everything else (loop, budgets, evaluation, logging) is the shared run_o2o() in ddqn_shared.py.
Output: code/runs/o2o/wsrl_style/<env>/<dataset>/seed_<n>/

Run:
    python o2o_wsrl_style.py
    python o2o_wsrl_style.py --envs Acrobot-v1 --datasets expert --seeds 0
"""

import ddqn_shared as shared


# ======================================================================================
# SECTION 1: THE ARM (its only defining setting)
# ======================================================================================

OFFLINE_FRACTION = 0.0            # offline data is DISCARDED after offline training


def make_arm():
    return shared.SingleQArm("o2o_wsrl_style", offline_fraction=OFFLINE_FRACTION)


if __name__ == "__main__":
    shared.o2o_main(make_arm, "wsrl_style", "O2O arm: WSRL-style")
