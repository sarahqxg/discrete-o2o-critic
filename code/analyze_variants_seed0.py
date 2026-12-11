"""
RQ3 exploratory analysis: every OPT-style variant on seed 0 against OPT-style, LunarLander, calm + wind 5/10/15/20
x {medium, expert, medium-replay} (history / delta input: wind 15 only). Std O2O + warm-up and WSRL-style are
included for scale. These variants were developed on seed 0, so this is EXPLORATORY (one seed, no correction).

Per cell: mean_return (trapezoid area under the eval-return curve / span) over all (0-300k), early (0-150k) and
late (150k-300k) for the variant's seed 0, against OPT-style seed 0 (same offline model; d_s0) and the OPT-style
mean over seeds 0-4 (d_mean, z = d_mean / OPT sd); pos = above / inside / below the OPT seed range.
Summary per variant ("all" span): cells above/inside/below, cells better than OPT seed 0 with a sign test
(binomial, p = 0.5), mean d_s0 and mean d_mean overall and per wind group.

Reads:  code/runs/o2o[_wind_<P>]/<variant>/LunarLander-v3/<dataset>/seed_<n>/eval.csv
Output: code/runs/own_method_analysis/per_cell.csv, summary.csv
Run from anywhere:  python analyze_variants_seed0.py
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

# ------------------------------------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
OUT = os.path.join(RUNS, "own_method_analysis")

WINDS = (0, 5, 10, 15, 20)                       # 0 = calm
DATASETS = ("medium", "expert", "medium-replay")
VARIANTS = {"opt_kappa_fixed": "fixed κ=0.5", "opt_shared_min": "A: shared min target", "opt_kappa_bandit": "bandit κ",
            "opt_kappa_error": "error κ", "opt_shift_kappa": "shift-aware κ", "opt_dynamics_weight": "dynamics weight",
            "opt_delta": "delta context", "opt_history": "history H=10", "std_warmup": "Std O2O", "wsrl_style": "WSRL"}
SPANS = {"all": (0, 300000), "early": (0, 150000), "late": (150000, 300000)}
OPT_SEEDS = range(5)


def root(wind):
    return os.path.join(RUNS, "o2o" if wind == 0 else f"o2o_wind_{wind}")


def mean_return(path, lo=0, hi=300000):
    if not os.path.exists(path):
        return np.nan                            # variant not run in this cell
    d = pd.read_csv(path)
    d = d[(d.online_step >= lo) & (d.online_step <= hi)]
    return np.trapezoid(d.eval_return_mean, d.online_step) / (hi - lo)


# ------------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------------
def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for wind in WINDS:
        for dataset in DATASETS:
            def path(arm, seed):
                return os.path.join(root(wind), arm, "LunarLander-v3", dataset, f"seed_{seed}", "eval.csv")
            for arm, name in VARIANTS.items():
                for part, (lo, hi) in SPANS.items():
                    x = mean_return(path(arm, 0), lo, hi)
                    if np.isnan(x):
                        continue
                    o = np.array([mean_return(path("opt_style", s), lo, hi) for s in OPT_SEEDS])
                    rows.append(dict(variant=name, wind=wind, dataset=dataset, part=part, value=x, opt_s0=o[0],
                                     opt_mean=o.mean(), opt_sd=o.std(ddof=1), opt_lo=o.min(), opt_hi=o.max()))
    df = pd.DataFrame(rows)
    df["d_s0"] = df.value - df.opt_s0
    df["d_mean"] = df.value - df.opt_mean
    df["z"] = df.d_mean / df.opt_sd
    df["pos"] = np.where(df.value > df.opt_hi, "above", np.where(df.value < df.opt_lo, "below", "inside"))
    df.to_csv(os.path.join(OUT, "per_cell.csv"), index=False)

    a = df[df.part == "all"]
    summary = []
    for v in VARIANTS.values():
        g = a[a.variant == v]
        if g.empty:
            continue
        wins, n = (g.d_s0 > 0).sum(), len(g)
        summary.append(dict(
            variant=v, cells=n, above=(g.pos == "above").sum(), inside=(g.pos == "inside").sum(),
            below=(g.pos == "below").sum(), beats_opt_s0=f"{wins}/{n}", sign_p=stats.binomtest(wins, n, 0.5).pvalue,
            mean_d_s0=g.d_s0.mean(), mean_d_optmean=g.d_mean.mean(), mean_z=g.z.mean(),
            calm=g[g.wind == 0].d_mean.mean(), wind5_10=g[g.wind.isin([5, 10])].d_mean.mean(),
            wind15_20=g[g.wind.isin([15, 20])].d_mean.mean()))
    S = pd.DataFrame(summary)
    S.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(S.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
