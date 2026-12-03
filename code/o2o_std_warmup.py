"""
O2O arm 1: Standard O2O + warm-up (the matched baseline).

Starts from the pure-offline model (Q, target, Adam state) of the same (env, dataset, seed), runs the
shared warm-up (K = 5k env steps, frozen offline policy, epsilon 0.1, no updates), then keeps training
the SAME offline Q online with plain Double DQN (no CQL) on batches that are 50% offline data and
50% online data. This 50/50 retention matches the RLPD setting (`--offline_data_ratio 0.5`) in the
WSRL authors' repo, https://github.com/sarahqxg/wsrl (experiments/scripts/*/launch_rlpd.sh).

Everything else (loop, budgets, evaluation, logging) is the shared run_o2o() in ddqn_shared.py.
Output: code/runs/o2o/std_warmup/<env>/<dataset>/seed_<n>/

Run:
    python o2o_std_warmup.py
    python o2o_std_warmup.py --envs Acrobot-v1 --datasets expert --seeds 0
"""

import ddqn_shared as shared


# ======================================================================================
# SECTION 1: THE ARM (its only defining setting)
# ======================================================================================

OFFLINE_FRACTION = shared.RETAINED_OFFLINE_FRACTION   # 0.5: offline data is KEPT


def make_arm():
    return shared.SingleQArm("o2o_std_warmup", offline_fraction=OFFLINE_FRACTION)


if __name__ == "__main__":
    shared.o2o_main(make_arm, "std_warmup", "O2O arm: standard O2O + warm-up")
