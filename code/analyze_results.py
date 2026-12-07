"""
Analysis of all runs: per-run metrics, summary tables (mean, 95% bootstrap CI over seeds), Welch t-tests with
Holm-Bonferroni correction, and figures. Metric definitions follow CLAUDE.md section 9.

Per O2O run (greedy eval every 5k online steps; online step 0 = end of offline training):
    final_return       eval return at the last online step
    auc                area under the raw eval-return curve over the whole online phase (trapezoid,
                       return x env steps); auc_mean_return = auc / online budget (same unit as return)
    convergence_step   first online step whose eval return >= the env threshold (NaN if never)
    dip                end-of-offline return minus the lowest eval return after the switch
                       (> 0 means performance dropped); dip_step = where that lowest return occurs
    recovery_steps     env steps from the lowest point until the eval return is back at the
                       end-of-offline level (0 if there was no drop; NaN if it never recovers)
    normalized_*       100 (J - J_random) / (J_expert - J_random), from reference_returns.json
    q_error_*          Q-estimation error (predicted Q minus Monte-Carlo return on eval rollouts)
    online_cumulative_reward   sum of all completed training-episode returns (epsilon-greedy)

Statistics, per (env, dataset), on final_return and auc, over the 3 pairs of arms:
    Welch two-sample t-test (scipy.stats.ttest_ind, equal_var=False); Holm-Bonferroni over the 3
    comparisons of each (env, dataset, metric); significant if adjusted p < 0.05.
95% CI over seeds: percentile BOOTSTRAP of the mean (resample the seeds with replacement,
BOOTSTRAP_RESAMPLES times, fixed BOOTSTRAP_SEED; CI = 2.5th and 97.5th percentiles of the
resampled means), in the spirit of Agarwal et al. (2021). Owner decision 2026-12-03 (was t-based).
Bootstrap intervals are asymmetric, so tables give _ci_low / _ci_high.

Missing runs (e.g. while the sweep is still running) are skipped with a warning.

Output: code/runs/analysis/
    per_run_metrics.csv, summary_by_arm.csv, t_tests.csv, baselines.csv, figures/*.png

Wind experiment (--wind-power P, LunarLander only, decided 2026-12-07): reads runs/o2o_wind_<P>/,
normalizes with runs/wind_reference_<P>/ (compute_wind_reference_returns.py), pure online from
runs/pure_online_wind_<P>/ (if it exists), and uses as the "pure offline" reference the calm offline model
evaluated in wind (= the O2O step-0 eval, identical for every arm). Datasets without runs are skipped.
Output: code/runs/analysis_wind_<P>/

Run:
    python analyze_results.py
    python analyze_results.py --wind-power 15
"""

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import ddqn_shared as shared


# ======================================================================================
# SECTION 1: PARAMETERS
# ======================================================================================

ENV_NAMES = ["LunarLander-v3", "Acrobot-v1"]
DATASET_NAMES = ["random", "medium", "expert", "medium-expert", "medium-replay"]
ARMS = ["std_warmup", "wsrl_style", "opt_style"]
ARM_LABELS = {"std_warmup": "Std O2O + warm-up", "wsrl_style": "WSRL-style",
              "opt_style": "OPT-style"}
# Reference categorical palette (slots 1-3) + a line style per arm, so identity is never colour-only.
ARM_COLORS = {"std_warmup": "#257de0", "wsrl_style": "#f47230", "opt_style": "#00b894"}
ARM_STYLES = {"std_warmup": "-", "wsrl_style": "--", "opt_style": ":"}
TEXT_SECONDARY = "#6b6b6b"
SEEDS = [0, 1, 2, 3, 4]
ALPHA = 0.05
TEST_METRICS = ["final_return", "auc"]
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0

ROOT = shared.ARTIFACT_ROOT
OUT = os.path.join(ROOT, "analysis")
# Folders under ROOT; main() switches them for --wind.
WIND = False
O2O_DIR = "o2o"
REFERENCE_DIR = "datasets"
PURE_ONLINE_DIR = "pure_online"


# ======================================================================================
# SECTION 2: LOADING
# ======================================================================================

def reference_returns(env_name):
    with open(os.path.join(ROOT, REFERENCE_DIR, env_name, "reference_returns.json")) as f:
        ref = json.load(f)
    return ref["J_random"], ref["J_expert"]


def normalized(value, env_name):
    j_random, j_expert = reference_returns(env_name)
    return 100.0 * (value - j_random) / (j_expert - j_random)


def o2o_folder(arm, env_name, dataset, seed):
    return os.path.join(ROOT, O2O_DIR, arm, env_name, dataset, f"seed_{seed}")


def load_o2o_eval(arm, env_name, dataset, seed):
    """eval.csv of a finished run (summary.json present), else None."""
    folder = o2o_folder(arm, env_name, dataset, seed)
    if not os.path.exists(os.path.join(folder, "summary.json")):
        return None
    return pd.read_csv(os.path.join(folder, "eval.csv"))


# ======================================================================================
# SECTION 3: PER-RUN METRICS
# ======================================================================================

def run_metrics(eval_df, episodes_df, env_name):
    steps = eval_df["online_step"].to_numpy(dtype=float)
    returns = eval_df["eval_return_mean"].to_numpy(dtype=float)
    budget = shared.O2O_ONLINE_BUDGET[env_name]
    threshold = shared.ENV_THRESHOLDS[env_name]

    start = returns[0]                               # end of offline training (online step 0)
    after = returns[1:]
    low_index = int(np.argmin(after)) + 1
    dip = start - returns[low_index]
    if dip <= 0:
        recovery = 0.0
    else:
        back = np.nonzero(returns[low_index:] >= start)[0]
        recovery = float(steps[low_index + back[0]] - steps[low_index]) if len(back) else np.nan
    reached = np.nonzero(returns >= threshold)[0]
    auc = float(np.trapezoid(returns, steps))

    return {
        "start_return": start,
        "final_return": returns[-1],
        "auc": auc,
        "auc_mean_return": auc / budget,
        "convergence_step": float(steps[reached[0]]) if len(reached) else np.nan,
        "dip": dip,
        "dip_step": steps[low_index],
        "recovery_steps": recovery,
        "normalized_final": normalized(returns[-1], env_name),
        "normalized_auc_mean": normalized(auc / budget, env_name),
        "q_error_start": eval_df["q_error_mean"].iloc[0],
        "q_error_final": eval_df["q_error_mean"].iloc[-1],
        "q_error_abs_mean_over_run": eval_df["q_error_abs_mean"].mean(),
        "online_cumulative_reward": float(episodes_df["return"].sum()),
    }


def collect_per_run():
    rows, missing = [], 0
    for arm in ARMS:
        for env_name in ENV_NAMES:
            for dataset in DATASET_NAMES:
                for seed in SEEDS:
                    eval_df = load_o2o_eval(arm, env_name, dataset, seed)
                    if eval_df is None:
                        missing += 1
                        continue
                    episodes = pd.read_csv(os.path.join(
                        o2o_folder(arm, env_name, dataset, seed), "train_episodes.csv"))
                    rows.append({"arm": arm, "env": env_name, "dataset": dataset, "seed": seed,
                                 **run_metrics(eval_df, episodes, env_name)})
    if missing:
        print(f"[warn] {missing} O2O runs not finished yet; they are left out.")
    return pd.DataFrame(rows)


# ======================================================================================
# SECTION 4: SUMMARIES, CI AND TESTS
# ======================================================================================

def bootstrap_ci(matrix):
    """Percentile bootstrap 95% CI of the mean over rows (seeds), per column.

    matrix: (n_seeds, n_points). Returns (mean, low, high), each of shape (n_points,).
    """
    matrix = np.asarray(matrix, dtype=float)
    n = matrix.shape[0]
    mean = matrix.mean(axis=0)
    if n < 2:
        return mean, np.full_like(mean, np.nan), np.full_like(mean, np.nan)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    picks = rng.integers(0, n, size=(BOOTSTRAP_RESAMPLES, n))
    resampled_means = matrix[picks].mean(axis=1)          # (resamples, n_points)
    low, high = np.percentile(resampled_means, [2.5, 97.5], axis=0)
    return mean, low, high


def mean_ci(values):
    """(mean, ci_low, ci_high, n) of one metric over seeds; NaN values are left out."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    n = len(values)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    mean, low, high = bootstrap_ci(values[:, None])
    return float(mean[0]), float(low[0]), float(high[0]), n


def summarize(per_run):
    metrics = [c for c in per_run.columns if c not in ("arm", "env", "dataset", "seed")]
    rows = []
    for (env_name, dataset, arm), group in per_run.groupby(["env", "dataset", "arm"]):
        row = {"env": env_name, "dataset": dataset, "arm": arm, "n_seeds": len(group)}
        for metric in metrics:
            mean, low, high, n = mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
            row[f"{metric}_n"] = n
        rows.append(row)
    return pd.DataFrame(rows)


def holm(p_values):
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[index]))
        adjusted[index] = running
    return adjusted


def t_tests(per_run):
    pairs = [("std_warmup", "wsrl_style"), ("std_warmup", "opt_style"), ("wsrl_style", "opt_style")]
    rows = []
    for env_name in ENV_NAMES:
        for dataset in DATASET_NAMES:
            for metric in TEST_METRICS:
                block = []
                for a, b in pairs:
                    x = per_run.query("env == @env_name and dataset == @dataset and arm == @a")[metric]
                    y = per_run.query("env == @env_name and dataset == @dataset and arm == @b")[metric]
                    if len(x) < 2 or len(y) < 2:
                        continue
                    result = stats.ttest_ind(x, y, equal_var=False)
                    block.append({"env": env_name, "dataset": dataset, "metric": metric,
                                  "arm_a": a, "arm_b": b, "n_a": len(x), "n_b": len(y),
                                  "mean_a": x.mean(), "mean_b": y.mean(),
                                  "t": result.statistic, "p": result.pvalue})
                if block:
                    adjusted = holm([r["p"] for r in block])
                    for r, p_adj in zip(block, adjusted):
                        r["p_holm"] = p_adj
                        r["significant"] = bool(p_adj < ALPHA)
                    rows.extend(block)
    return pd.DataFrame(rows)


def baselines():
    """Pure offline (per dataset) and pure online (per env) numbers for comparison."""
    rows = []
    for env_name in ENV_NAMES:
        for dataset in DATASET_NAMES:
            finals = []
            for seed in SEEDS:
                if WIND:   # calm offline model evaluated in wind = O2O step-0 eval (same for all arms)
                    eval_df = load_o2o_eval(ARMS[0], env_name, dataset, seed)
                    if eval_df is not None:
                        finals.append(float(eval_df["eval_return_mean"].iloc[0]))
                    continue
                path = os.path.join(ROOT, "pure_offline", env_name, dataset, f"seed_{seed}",
                                    "summary.json")
                if os.path.exists(path):
                    with open(path) as f:
                        finals.append(json.load(f)["final_eval_return_mean"])
            mean, low, high, n = mean_ci(finals)
            rows.append({"config": "pure_offline", "env": env_name, "dataset": dataset,
                         "final_return_mean": mean, "final_return_ci_low": low,
                         "final_return_ci_high": high, "n_seeds": n,
                         "normalized_final_mean": normalized(mean, env_name)})
        finals, conv = [], []
        for seed in SEEDS:
            path = os.path.join(ROOT, PURE_ONLINE_DIR, env_name, f"seed_{seed}", "summary.json")
            if os.path.exists(path):
                with open(path) as f:
                    summary = json.load(f)
                finals.append(summary["final_eval_return_mean"])
                conv.append(summary["steps_to_converge"] or np.nan)
        mean, low, high, n = mean_ci(finals)
        c_mean, c_low, c_high, _ = mean_ci(conv)
        rows.append({"config": "pure_online", "env": env_name, "dataset": "-",
                     "final_return_mean": mean, "final_return_ci_low": low,
                     "final_return_ci_high": high, "n_seeds": n,
                     "normalized_final_mean": normalized(mean, env_name),
                     "steps_to_converge_mean": c_mean, "steps_to_converge_ci_low": c_low,
                     "steps_to_converge_ci_high": c_high})
    return pd.DataFrame(rows)


# ======================================================================================
# SECTION 5: FIGURES
# ======================================================================================

def curve_stack(arm, env_name, dataset, column):
    """(steps, matrix seeds x steps) for one arm, finished runs only."""
    curves, steps = [], None
    for seed in SEEDS:
        df = load_o2o_eval(arm, env_name, dataset, seed)
        if df is None:
            continue
        steps = df["online_step"].to_numpy()
        curves.append(df[column].to_numpy(dtype=float))
    return steps, (np.vstack(curves) if curves else None)


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def plot_curves(column, ylabel, filename, offline_reference=False):
    """One figure per env: one panel per dataset, mean, 95% bootstrap CI over seeds for each arm."""
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    base = baselines() if offline_reference else None
    for env_name in ENV_NAMES:
        fig, axes = plt.subplots(1, len(DATASET_NAMES), figsize=(18, 3.6), sharey=True)
        for ax, dataset in zip(axes, DATASET_NAMES):
            for arm in ARMS:
                steps, mat = curve_stack(arm, env_name, dataset, column)
                if mat is None:
                    continue
                n = mat.shape[0]
                mean, low, high = bootstrap_ci(mat)
                ax.plot(steps / 1000, mean, color=ARM_COLORS[arm], linestyle=ARM_STYLES[arm],
                        linewidth=2, label=f"{ARM_LABELS[arm]} (n={n})")
                if n >= 2:
                    ax.fill_between(steps / 1000, low, high,
                                    color=ARM_COLORS[arm], alpha=0.15, linewidth=0)
            ax.axvline(shared.WARMUP_STEPS / 1000, color=TEXT_SECONDARY, linewidth=1,
                       linestyle=(0, (2, 2)))
            if offline_reference:
                ax.axhline(shared.ENV_THRESHOLDS[env_name], color=TEXT_SECONDARY, linewidth=0.8)
                row = base.query("config == 'pure_offline' and env == @env_name and "
                                 "dataset == @dataset")
                if len(row) and not np.isnan(row["final_return_mean"].iloc[0]):
                    ax.axhline(row["final_return_mean"].iloc[0], color=TEXT_SECONDARY,
                               linewidth=0.8, linestyle="-.")
            ax.set_title(dataset, fontsize=10)
            ax.set_xlabel("online env steps (k)", fontsize=9, color=TEXT_SECONDARY)
            style_axes(ax)
        axes[0].set_ylabel(ylabel, fontsize=9, color=TEXT_SECONDARY)
        handles, labels = axes[0].get_legend_handles_labels()
        note = "dotted vertical: end of warm-up"
        if offline_reference:
            note += " · solid grey: solve threshold · dash-dot grey: pure-offline mean"
        fig.suptitle(f"{env_name}{' (wind)' if WIND else ''}: {ylabel} (mean, 95% bootstrap CI over seeds)", fontsize=11)
        fig.legend(handles, labels, loc="upper right", fontsize=8, frameon=False)
        fig.text(0.01, 0.01, note, fontsize=7, color=TEXT_SECONDARY)
        fig.tight_layout(rect=(0, 0.03, 0.88, 0.95))
        fig.savefig(os.path.join(OUT, "figures", f"{filename}_{env_name}.png"), dpi=150)
        plt.close(fig)


def plot_final_scores(summary):
    """Grouped bars: normalized final return per dataset and arm, with 95% CI."""
    for env_name in ENV_NAMES:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        width = 0.26
        x = np.arange(len(DATASET_NAMES))
        for i, arm in enumerate(ARMS):
            means, lows, highs = [], [], []
            for dataset in DATASET_NAMES:
                row = summary.query("env == @env_name and dataset == @dataset and arm == @arm")
                means.append(row["normalized_final_mean"].iloc[0] if len(row) else np.nan)
                lows.append(row["normalized_final_ci_low"].iloc[0] if len(row) else np.nan)
                highs.append(row["normalized_final_ci_high"].iloc[0] if len(row) else np.nan)
            means, lows, highs = map(np.asarray, (means, lows, highs))
            ax.bar(x + (i - 1) * width, means, width * 0.92, color=ARM_COLORS[arm],
                   label=ARM_LABELS[arm], yerr=[means - lows, highs - means], capsize=3,
                   error_kw={"elinewidth": 1, "ecolor": TEXT_SECONDARY})
        ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.8)
        ax.axhline(100, color=TEXT_SECONDARY, linewidth=0.8, linestyle=(0, (2, 2)))
        ax.set_xticks(x, DATASET_NAMES, fontsize=9)
        ax.set_ylabel("normalized final return", fontsize=9, color=TEXT_SECONDARY)
        ax.set_title(f"{env_name}{' (wind)' if WIND else ''}: final return (0 = random, 100 = expert; mean, 95% bootstrap CI)",
                     fontsize=10)
        ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper center",
                  bbox_to_anchor=(0.5, -0.12))
        style_axes(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "figures", f"final_normalized_{env_name}.png"), dpi=150)
        plt.close(fig)


# ======================================================================================
# SECTION 6: MAIN
# ======================================================================================

def main():
    global WIND, O2O_DIR, REFERENCE_DIR, PURE_ONLINE_DIR, OUT, ENV_NAMES
    import argparse
    parser = argparse.ArgumentParser(description="Analyse O2O results.")
    parser.add_argument("--wind-power", type=float, default=None,
                        help="analyse the LunarLander wind experiment at this wind level")
    wind = parser.parse_args().wind_power
    if wind:
        tag = shared.wind_tag(wind)
        WIND, O2O_DIR, REFERENCE_DIR, PURE_ONLINE_DIR = True, f"o2o_{tag}", f"{tag.replace('wind', 'wind_reference')}", f"pure_online_{tag}"
        OUT, ENV_NAMES = os.path.join(ROOT, f"analysis_{tag}"), ["LunarLander-v3"]
        DATASET_NAMES[:] = [d for d in DATASET_NAMES        # only datasets run at this level
                            if os.path.isdir(os.path.join(ROOT, O2O_DIR, ARMS[0], ENV_NAMES[0], d))]
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    per_run = collect_per_run()
    if per_run.empty:
        print("No finished O2O runs yet.")
        return
    per_run.to_csv(os.path.join(OUT, "per_run_metrics.csv"), index=False)
    summary = summarize(per_run)
    summary.to_csv(os.path.join(OUT, "summary_by_arm.csv"), index=False)
    tests = t_tests(per_run)
    tests.to_csv(os.path.join(OUT, "t_tests.csv"), index=False)
    baselines().to_csv(os.path.join(OUT, "baselines.csv"), index=False)

    plot_curves("eval_return_mean", "greedy eval return", "eval_return", offline_reference=True)
    plot_curves("q_error_mean", "Q-estimation error (pred − MC)", "q_error")
    plot_final_scores(summary)

    # Console overview: normalized final return per arm (mean, bootstrap CI, n).
    print("\nNormalized final return, mean, 95% bootstrap CI (n seeds):")
    for env_name in ENV_NAMES:
        print(f"  {env_name}")
        for dataset in DATASET_NAMES:
            parts = []
            for arm in ARMS:
                row = summary.query("env == @env_name and dataset == @dataset and arm == @arm")
                if len(row):
                    r = row.iloc[0]
                    parts.append(f"{ARM_LABELS[arm]} {r['normalized_final_mean']:6.1f} "
                                 f"[{r['normalized_final_ci_low']:6.1f}, "
                                 f"{r['normalized_final_ci_high']:6.1f}] (n={r['n_seeds']})")
            print(f"    {dataset:14s} " + " | ".join(parts))
    if not tests.empty:
        sig = tests[tests["significant"]]
        print(f"\nWelch t-tests: {len(tests)} comparisons, {len(sig)} significant after Holm "
              f"(alpha {ALPHA}).")
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
