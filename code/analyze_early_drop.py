"""
RQ1 analysis: the early-fine-tuning drop of the four O2O arms, and Std O2O without vs with warm-up.

Per run (greedy eval every 5k online steps; online step 0 = end of offline training):
    start        eval return at online step 0 (the offline model)
    dip          start minus the lowest eval return after the switch, over the whole online phase
    early_drop   start minus the lowest eval return in the first 1/6 of the budget
                 (LunarLander 50k env steps, Acrobot ~15k)
    mean_return  trapezoid area under the eval-return curve / online budget

Conditions: LunarLander calm, Acrobot calm, LunarLander wind 15; 5 datasets; arms NoWU, WU, WSRL, OPT; seeds 0-4.

Statistics: Welch two-sample t-test (scipy.stats.ttest_ind, equal_var=False), NoWU vs WU, per dataset, on dip,
early_drop and mean_return. Holm-Bonferroni over the 5 datasets within each (env, wind, metric) block
(3 blocks x 3 metrics x 5 datasets = 45 tests).

Reads:  code/runs/o2o[_wind_15]/<arm>/<env>/<dataset>/seed_<n>/eval.csv
Output: code/runs/o2o_no_warmup_logs/analysis/per_run.csv, welch_nowu_vs_wu.csv
Run from anywhere:  python analyze_early_drop.py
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
OUT = os.path.join(RUNS, "o2o_no_warmup_logs", "analysis")

ARMS = ["std_no_warmup", "std_warmup", "wsrl_style", "opt_style"]
LABELS = ["NoWU", "WU", "WSRL", "OPT"]
BUDGET = {"LunarLander-v3": 300000, "Acrobot-v1": 100000}     # online env steps, warm-up included
ALL_DATASETS = ["random", "medium", "expert", "medium-expert", "medium-replay"]
CONDITIONS = [(0, "LunarLander-v3", ALL_DATASETS),            # (wind power, env, datasets); 0 = calm
              (0, "Acrobot-v1", ALL_DATASETS),
              (15, "LunarLander-v3", ALL_DATASETS)]
SEEDS = range(5)


# ------------------------------------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------------------------------------
def run_metrics(path, env):
    d = pd.read_csv(path)
    r = d.eval_return_mean.to_numpy()
    s = d.online_step.to_numpy()
    after = r[1:]
    dip = r[0] - after.min()                                   # whole online phase
    early = r[0] - r[(s > 0) & (s <= BUDGET[env] // 6)].min()  # first 1/6 of the budget
    return r[0], dip, early, np.trapezoid(r, s) / BUDGET[env]


def holm(p_values):
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    order = np.argsort(p_values)
    n = len(p_values)
    adjusted, running = np.empty(n), 0
    for k, i in enumerate(order):
        running = max(running, min(1, (n - k) * p_values[i]))
        adjusted[i] = running
    return adjusted


# ------------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------------
def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for wind, env, datasets in CONDITIONS:
        root = os.path.join(RUNS, "o2o" if wind == 0 else f"o2o_wind_{wind}")
        for dataset in datasets:
            for arm in ARMS:
                for seed in SEEDS:
                    start, dip, early, mean_return = run_metrics(
                        os.path.join(root, arm, env, dataset, f"seed_{seed}", "eval.csv"), env)
                    rows.append(dict(wind=wind, env=env, dataset=dataset, arm=arm, seed=seed, start=start, dip=dip,
                                     early_drop=early, mean_return=mean_return))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "per_run.csv"), index=False)

    # summary print: start | early drop | dip | mean return per arm
    g = df.groupby(["wind", "env", "dataset", "arm"]).agg(
        start=("start", "mean"), dip=("dip", "mean"), early=("early_drop", "mean"),
        mr=("mean_return", "mean")).reset_index()
    for (wind, env), G in g.groupby(["wind", "env"]):
        print(f"\n== {env} wind {wind}  (early drop | dip | mean return)")
        for dataset, H in G.groupby("dataset", sort=False):
            H = H.set_index("arm").loc[ARMS]
            print(f"{dataset:14s} start {H.start.iloc[0]:7.1f} | " + " | ".join(
                f"{l}: {e:6.1f} {d:6.1f} {m:7.1f}" for l, e, d, m in zip(LABELS, H.early, H.dip, H.mr)))

    # Welch NoWU vs WU, Holm within each (env, wind, metric) block
    out = []
    for (wind, env), G in df.groupby(["wind", "env"]):
        for metric in ("dip", "early_drop", "mean_return"):
            p_values, keys = [], []
            for dataset, H in G.groupby("dataset"):
                a = H[H.arm == "std_no_warmup"][metric]
                b = H[H.arm == "std_warmup"][metric]
                p_values.append(stats.ttest_ind(a, b, equal_var=False).pvalue)
                keys.append((dataset, a.mean() - b.mean()))
            for (dataset, diff), p, q in zip(keys, p_values, holm(p_values)):
                out.append(dict(env=env, wind=wind, metric=metric, dataset=dataset,
                                diff_nowu_minus_wu=round(diff, 1), p=round(p, 3), p_holm=round(q, 3)))
    o = pd.DataFrame(out)
    o.to_csv(os.path.join(OUT, "welch_nowu_vs_wu.csv"), index=False)
    print("\nWelch NoWU vs WU, p < 0.1:")
    print(o[o.p < 0.1].to_string(index=False))
    print("significant after Holm:", (o.p_holm < 0.05).sum(), "of", len(o))


if __name__ == "__main__":
    main()
