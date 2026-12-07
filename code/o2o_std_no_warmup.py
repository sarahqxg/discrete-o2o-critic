"""
EXTRA arm (not one of the three main arms): Standard O2O WITHOUT warm-up.

The no-warm-up arm was dropped from the main design (2026-12-01). It is brought back on the owner's request
(2026-12-07) as an extra comparison for the wind experiment: does the warm-up of the Std arm matter?

Identical to o2o_std_warmup.py (same offline model, Q + target + Adam state kept, 50/50 offline/online batches,
same budget, epsilon, evaluation), except the shared warm-up length K is set to 0: gradient steps start at
online step 4, on an online buffer that holds only the few transitions collected so far (sampled uniformly with
replacement, as SB3 does). The online budget T is unchanged, so this arm gets K = 5k more training env steps.

Everything else is the shared run_o2o() in ddqn_shared.py (it reads ddqn_shared.WARMUP_STEPS at call time).

Output: code/runs/o2o/std_no_warmup/... (calm) or code/runs/o2o_wind_<P>/std_no_warmup/... (--wind-power P)

Run:
    python o2o_std_no_warmup.py --envs LunarLander-v3 --datasets expert --seeds 0 --wind-power 15
"""

import ddqn_shared as shared


# ======================================================================================
# SECTION 1: THE ARM (its defining settings)
# ======================================================================================

WARMUP_STEPS = 0                                      # no warm-up (the only change vs Std O2O + warm-up)
OFFLINE_FRACTION = shared.RETAINED_OFFLINE_FRACTION   # 0.5: offline data is KEPT


def make_arm():
    return shared.SingleQArm("o2o_std_no_warmup", offline_fraction=OFFLINE_FRACTION)


if __name__ == "__main__":
    shared.WARMUP_STEPS = WARMUP_STEPS                # read by run_o2o() when it runs
    shared.o2o_main(make_arm, "std_no_warmup", "Extra O2O arm: standard O2O without warm-up")
