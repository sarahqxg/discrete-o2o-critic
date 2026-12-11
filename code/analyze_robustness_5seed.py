"""
RQ3 analysis: the three OPT-style variants run on 5 seeds (fixed κ = 0.5, bandit κ, dynamics weight) against
OPT-style, LunarLander, calm + wind 5/10/15/20 x {medium, expert, medium-replay} x seeds 0-4.

A variant and OPT-style with the same (wind, dataset, seed) start from the same offline model, so they are compared
PAIRED BY SEED.

Per run: mean_return = trapezoid area under the eval-return curve / span, over the whole budget (0-300k),
the early half (0-150k) and the late half (150k-300k); final = last eval return.

Per cell (wind, dataset, variant, metric in {mean_return, final}): Welch t-test and paired t-test vs OPT-style;
Holm-Bonferroni over the 15 cells of each (variant, metric).
Pooled: per-seed paired differences over all cells of a wind group (all / calm / wind 5-10 / wind 15-20); mean,
95% percentile-bootstrap CI (10,000 resamples, numpy default_rng(0)), fraction of pairs better, Wilcoxon signed-rank.

Reads:  code/runs/o2o[_wind_<P>]/{opt_style,opt_kappa_fixed,opt_kappa_bandit,opt_dynamics_weight}/LunarLander-v3/...
Output: code/runs/robustness_5seed_analysis/per_run.csv, per_cell.csv, pooled.csv
Run from anywhere:  python analyze_robustness_5seed.py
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
OUT = os.path.join(RUNS, "robustness_5seed_analysis")

WINDS = (0, 5, 10, 15, 20)                       # 0 = calm
DATASETS = ("medium", "expert", "medium-replay")
VARIANTS = {"opt_kappa_fixed": "fixed κ", "opt_kappa_bandit": "bandit κ", "opt_dynamics_weight": "dynamics weight"}
SEEDS = range(5)
BUDGET = 300000                                  # LunarLander online env steps
HALF = 150000
WIND_GROUPS = {"all": WINDS, "calm": (0,), "wind 5-10": (5, 10), "wind 15-20": (15, 20)}
BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED = 10000, 0


def root(wind):
    return os.path.join(RUNS, "o2o" if wind == 0 else f"o2o_wind_{wind}")


def mean_return(path, lo=0, hi=BUDGET):
    d = pd.read_csv(path)
    d = d[(d.online_step >= lo) & (d.online_step <= hi)]
    return np.trapezoid(d.eval_return_mean, d.online_step) / (hi - lo)


def final_return(path):
    return pd.read_csv(path).eval_return_mean.iloc[-1]


def holm(p_values):
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    order = np.argsort(p_values)
    adjusted, running = np.empty_like(p_values), 0
    for k, i in enumerate(order):
        running = max(running, min(1, (len(p_values) - k) * p_values[i]))
        adjusted[i] = running
    return adjusted


# ------------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------------
def main():
    os.makedirs(OUT, exist_ok=True)

    # per run
    rows = []
    for wind in WINDS:
        for dataset in DATASETS:
            for arm in ["opt_style", *VARIANTS]:
                for seed in SEEDS:
                    p = os.path.join(root(wind), arm, "LunarLander-v3", dataset, f"seed_{seed}", "eval.csv")
                    rows.append(dict(arm=arm, wind=wind, dataset=dataset, seed=seed, mean_return=mean_return(p),
                                     early=mean_return(p, 0, HALF), late=mean_return(p, HALF, BUDGET),
                                     final=final_return(p)))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "per_run.csv"), index=False)

    # per cell: Welch + paired t-test vs OPT, Holm over the 15 cells of each (variant, metric)
    cells = []
    for v, name in VARIANTS.items():
        for (wind, dataset), g in R.groupby(["wind", "dataset"]):
            o = g[g.arm == "opt_style"].sort_values("seed")
            x = g[g.arm == v].sort_values("seed")
            for m in ["mean_return", "final"]:
                t = stats.ttest_ind(x[m], o[m], equal_var=False)
                pt = stats.ttest_rel(x[m].values, o[m].values)
                cells.append(dict(variant=name, wind=wind, dataset=dataset, metric=m, var_mean=x[m].mean(),
                                  opt_mean=o[m].mean(), diff=x[m].mean() - o[m].mean(), var_sd=x[m].std(ddof=1),
                                  opt_sd=o[m].std(ddof=1), welch_p=t.pvalue, paired_p=pt.pvalue,
                                  seeds_better=int((x[m].values > o[m].values).sum())))
    C = pd.DataFrame(cells)
    for (v, m), idx in C.groupby(["variant", "metric"]).groups.items():
        for col in ["welch_p", "paired_p"]:
            C.loc[idx, col + "_holm"] = holm(C.loc[idx, col].values)
    C.to_csv(os.path.join(OUT, "per_cell.csv"), index=False)
    pd.set_option("display.width", 250)
    c = C[C.metric == "mean_return"]
    print(c[["variant", "wind", "dataset", "var_mean", "opt_mean", "diff", "seeds_better", "welch_p", "paired_p",
             "paired_p_holm"]].round(3).to_string(index=False))

    # pooled paired differences, bootstrap CI
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    S = []
    for v, name in VARIANTS.items():
        for group, winds in WIND_GROUPS.items():
            for m in ["mean_return", "early", "late"]:
                a = R[(R.arm == v) & R.wind.isin(winds)].set_index(["wind", "dataset", "seed"])[m]
                b = R[(R.arm == "opt_style") & R.wind.isin(winds)].set_index(["wind", "dataset", "seed"])[m]
                d = (a - b).values
                bs = rng.choice(d, (BOOTSTRAP_RESAMPLES, len(d))).mean(1)
                S.append(dict(variant=name, winds=group, metric=m, n=len(d), mean_diff=d.mean(),
                              ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                              frac_better=(d > 0).mean(), wilcoxon_p=stats.wilcoxon(d).pvalue))
    S = pd.DataFrame(S)
    S.to_csv(os.path.join(OUT, "pooled.csv"), index=False)
    print()
    print(S.round(3).to_string(index=False))

    # seed 0 vs seeds 1-4 (the variants were developed on seed 0)
    print("\nmean_return gain vs OPT, seed 0 vs seeds 1-4:")
    for v, name in VARIANTS.items():
        a = R[R.arm == v].set_index(["wind", "dataset", "seed"]).mean_return
        b = R[R.arm == "opt_style"].set_index(["wind", "dataset", "seed"]).mean_return
        d = (a - b).reset_index()
        print(name, round(d[d.seed == 0].mean_return.mean(), 1), round(d[d.seed > 0].mean_return.mean(), 1))


if __name__ == "__main__":
    main()
