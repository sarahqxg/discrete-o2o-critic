"""
Figures and tables for the Task 3 paper (report/paper_plan.md). Reads finished runs only; trains nothing.

Outputs: code/runs/paper_figures/   (PDF figures, LaTeX tables, CSVs)
         and a copy of the PDFs / .tex tables in report/paper/figures/ (if that folder exists)

  fig_rq1_early.pdf         RQ1: first 50k (LL) / 75k (Acrobot) env steps, 4 O2O arms, calm
  fig_wind_levels.pdf       RQ2: mean return vs wind level, 4 arms + pure online, 3 datasets (LL)
  fig_rq3_gain.pdf          RQ3: paired gain over OPT-style (95% CI) per variant, by wind group (5 seeds)
  fig_full_curves_<env>.pdf Appendix C: full eval curves, 4 arms + end-of-offline reference, 5 datasets
  fig_rq3_cells.pdf         Appendix D: paired gain over OPT per (wind, dataset) cell, 5-seed variants
  fig_pure_online.pdf       Appendix E: pure online learning curves (calm LL / Acrobot, LL in wind 5/10/15/20)
  table_calm.tex / .csv     Table IV: calm mean return [95% CI], LL over 300k, Acrobot over the first 75k
  table_calm_acrobot_full.tex  Appendix C: Acrobot over the full 100k
  table_rq1_early_drop.tex / .csv  Appendix C: RQ1 start return and early drop, LL / Acrobot calm, LL wind 5-20

Statistics (CLAUDE.md §9): 5 seeds, 95% percentile bootstrap CI over seeds (10,000 resamples, rng seed 0);
Welch t-tests with Holm-Bonferroni. RQ3 gains are paired by seed (variant seed s and OPT seed s start from the same
offline model); they are recomputed here from the eval.csv files (same numbers as runs/robustness_5seed_analysis/five_seed.py);
RQ3 also reports a Wilcoxon signed-rank p-value per group (scipy.stats.wilcoxon).

Mean return = area under the greedy eval-return curve / window length (trapezoid over online_step).

Pure online "mean return" in the wind figure: pure online stops at convergence, so a converged run has no evals after
that step. Its last eval is carried forward to 300k (stated in the figure caption). Non-converged runs reach 500k.

Run:  python make_paper_figures.py   (from any folder)
"""

import os
import shutil

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# ======================================================================================
# SECTION 1: PARAMETERS
# ======================================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
OUT = os.path.join(RUNS, "paper_figures")
PAPER_FIG_DIR = os.path.join(HERE, "..", "report", "paper", "figures")

ENVS = ["LunarLander-v3", "Acrobot-v1"]
ENV_SHORT = {"LunarLander-v3": "LunarLander", "Acrobot-v1": "Acrobot"}
DATASETS = ["random", "medium", "expert", "medium-expert", "medium-replay"]
WIND_DATASETS = ["medium", "expert", "medium-replay"]
WIND_LEVELS = [0, 5, 10, 15, 20]
SEEDS = range(5)

BUDGET = {"LunarLander-v3": 300_000, "Acrobot-v1": 100_000}
TABLE_WINDOW = {"LunarLander-v3": 300_000, "Acrobot-v1": 75_000}    # owner 2026-12-10: Acrobot first 75k
EARLY_WINDOW = {"LunarLander-v3": 50_000, "Acrobot-v1": 75_000}     # RQ1 figure x-range
THRESHOLD = {"LunarLander-v3": 200, "Acrobot-v1": -100}

ARMS = ["std_no_warmup", "std_warmup", "wsrl_style", "opt_style"]
ARM_LABEL = {"std_no_warmup": "Std O2O (no warm-up)", "std_warmup": "Std O2O + warm-up",
             "wsrl_style": "WSRL-style", "opt_style": "OPT-style"}
ARM_SHORT = {"std_no_warmup": "Std no-WU", "std_warmup": "Std + WU", "wsrl_style": "WSRL", "opt_style": "OPT"}
# Okabe-Ito palette (colour-blind safe) + line styles / markers, so identity never relies on colour alone
ARM_COLOR = {"std_no_warmup": "#999999", "std_warmup": "#0072B2", "wsrl_style": "#E69F00", "opt_style": "#009E73"}
ARM_STYLE = {"std_no_warmup": ":", "std_warmup": "--", "wsrl_style": "-.", "opt_style": "-"}
ARM_MARKER = {"std_no_warmup": "v", "std_warmup": "s", "wsrl_style": "^", "opt_style": "o"}
PURE_ONLINE_COLOR = "#000000"

VARIANTS = ["opt_kappa_fixed", "opt_kappa_bandit", "opt_dynamics_weight"]
VARIANT_LABEL = {"opt_kappa_fixed": r"fixed $\kappa$ = 0.5", "opt_kappa_bandit": r"bandit $\kappa$",
                 "opt_dynamics_weight": "dynamics weight"}
WIND_GROUPS = {"calm": (0,), "wind 5–10": (5, 10), "wind 15–20": (15, 20)}
GROUP_COLOR = {"calm": "#56B4E9", "wind 5–10": "#0072B2", "wind 15–20": "#D55E00"}

N_BOOT = 10_000
BOOT_SEED = 0

# figure geometry (inches); saved with bbox_inches="tight", then scaled to the column / text width in LaTeX
COL_W = 3.3
FULL_W = 6.8
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5",
                     "grid.linewidth": 0.5, "lines.linewidth": 1.4, "savefig.bbox": "tight",
                     "pdf.fonttype": 42})


# ======================================================================================
# SECTION 2: LOADING AND STATISTICS
# ======================================================================================

def o2o_root(wind):
    return os.path.join(RUNS, "o2o" if wind == 0 else f"o2o_wind_{wind}")


def eval_csv(arm, env, dataset, seed, wind=0):
    return os.path.join(o2o_root(wind), arm, env, dataset, f"seed_{seed}", "eval.csv")


def load_eval(path, step_col="online_step"):
    frame = pd.read_csv(path)
    return frame[step_col].to_numpy(float), frame["eval_return_mean"].to_numpy(float)


def mean_return(steps, returns, window):
    """Area under the eval curve over [0, window] / window. Carries the last eval forward if the run stopped early."""
    if steps[-1] < window:
        steps = np.append(steps, window)
        returns = np.append(returns, returns[-1])
    keep = steps <= window
    return np.trapezoid(returns[keep], steps[keep]) / window


def bootstrap_ci(values, rng=None):
    values = np.asarray(values, float)
    rng = rng or np.random.default_rng(BOOT_SEED)
    means = rng.choice(values, (N_BOOT, len(values))).mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def curve_stats(curves):
    """curves: (seeds, steps) -> mean, ci_low, ci_high per step (percentile bootstrap over seeds)."""
    curves = np.asarray(curves, float)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, curves.shape[0], (N_BOOT, curves.shape[0]))
    boot = curves[idx].mean(axis=1)
    return curves.mean(0), np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)


def holm(pvalues):
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def arm_curves(arm, env, dataset, wind=0):
    steps, curves = None, []
    for seed in SEEDS:
        s, r = load_eval(eval_csv(arm, env, dataset, seed, wind))
        steps = s if steps is None else steps
        curves.append(r[:len(steps)])
    return steps, np.array(curves)


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"), dpi=200)     # preview copy
    plt.close(fig)
    print("wrote", path)


# ======================================================================================
# SECTION 3: RQ1 — EARLY PHASE
# ======================================================================================

def fig_rq1_early():
    panels = [("LunarLander-v3", "expert"), ("LunarLander-v3", "medium-expert"),
              ("LunarLander-v3", "random"), ("Acrobot-v1", "expert")]
    fig, axes = plt.subplots(2, 2, figsize=(COL_W, 3.0))
    for ax, (env, dataset) in zip(axes.flat, panels):
        window = EARLY_WINDOW[env]
        for arm in ARMS:
            steps, curves = arm_curves(arm, env, dataset)
            keep = steps <= window
            mean, low, high = curve_stats(curves[:, keep])
            ax.plot(steps[keep] / 1000, mean, color=ARM_COLOR[arm], linestyle=ARM_STYLE[arm],
                    marker=ARM_MARKER[arm], markersize=3, label=ARM_LABEL[arm])
            ax.fill_between(steps[keep] / 1000, low, high, color=ARM_COLOR[arm], alpha=0.15, linewidth=0)
        start = arm_curves("opt_style", env, dataset)[1][:, 0].mean()      # step-0 eval = end of offline
        ax.axhline(start, color="#555555", linewidth=0.8, linestyle=(0, (4, 2)))
        ax.axvline(5, color="#bbbbbb", linewidth=0.6)                          # end of warm-up (5k)
        ax.set_title(f"{ENV_SHORT[env]}, {dataset}")
        ax.set_xlim(0, window / 1000)
    for ax in axes[1]:
        ax.set_xlabel("online env steps (k)")
    for ax in axes[:, 0]:
        ax.set_ylabel("eval return")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), frameon=False)
    save(fig, "fig_rq1_early.pdf")


# ======================================================================================
# SECTION 4: RQ2 — WIND LEVELS
# ======================================================================================

def pure_online_mean_return(wind, seed, window=300_000):
    root = os.path.join(RUNS, "pure_online" if wind == 0 else f"pure_online_wind_{wind}")
    steps, returns = load_eval(os.path.join(root, "LunarLander-v3", f"seed_{seed}", "eval.csv"), "env_step")
    return mean_return(steps, returns, window)


def fig_wind_levels():
    env, window = "LunarLander-v3", BUDGET["LunarLander-v3"]
    rows = []
    for wind in WIND_LEVELS:
        for dataset in WIND_DATASETS:
            for arm in ARMS:
                for seed in SEEDS:
                    s, r = load_eval(eval_csv(arm, env, dataset, seed, wind))
                    rows.append(dict(wind=wind, dataset=dataset, arm=arm, seed=seed, mean_return=mean_return(s, r, window)))
        for seed in SEEDS:
            rows.append(dict(wind=wind, dataset="-", arm="pure_online", seed=seed,
                             mean_return=pure_online_mean_return(wind, seed)))
    data = pd.DataFrame(rows)
    data.to_csv(os.path.join(OUT, "wind_levels_per_run.csv"), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.2), sharey=True)
    pure = data[data.arm == "pure_online"].groupby("wind").mean_return
    for ax, dataset in zip(axes, WIND_DATASETS):
        for arm in ARMS:
            sub = data[(data.arm == arm) & (data.dataset == dataset)]
            means = sub.groupby("wind").mean_return.mean()
            cis = np.array([bootstrap_ci(sub[sub.wind == w].mean_return) for w in WIND_LEVELS])
            ax.errorbar(np.array(WIND_LEVELS) + (ARMS.index(arm) - 1.5) * 0.35, means.values,
                        yerr=[means.values - cis[:, 0], cis[:, 1] - means.values], color=ARM_COLOR[arm],
                        linestyle=ARM_STYLE[arm], marker=ARM_MARKER[arm], markersize=3.5, capsize=1.5,
                        label=ARM_LABEL[arm])
        pm = pure.mean()
        pci = np.array([bootstrap_ci(data[(data.arm == "pure_online") & (data.wind == w)].mean_return)
                        for w in WIND_LEVELS])
        ax.errorbar(WIND_LEVELS, pm.values, yerr=[pm.values - pci[:, 0], pci[:, 1] - pm.values],
                    color=PURE_ONLINE_COLOR, linestyle=(0, (1, 1)), marker="x", markersize=3.5, capsize=1.5,
                    label="pure online (from scratch)")
        ax.set_title(dataset)
        ax.set_xticks(WIND_LEVELS)
        ax.set_xlabel("online wind power (0 = calm)")
    axes[0].set_ylabel("mean return over 300k steps")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.1), frameon=False)
    fig.tight_layout()
    save(fig, "fig_wind_levels.pdf")


# ======================================================================================
# SECTION 5: RQ3 — ROBUSTNESS OF OPT (PAIRED GAIN, 5 SEEDS)
# ======================================================================================

def paired_gains():
    env, window = "LunarLander-v3", BUDGET["LunarLander-v3"]
    rows = []
    for variant in VARIANTS:
        for wind in WIND_LEVELS:
            for dataset in WIND_DATASETS:
                for seed in SEEDS:
                    v = mean_return(*load_eval(eval_csv(variant, env, dataset, seed, wind)), window)
                    o = mean_return(*load_eval(eval_csv("opt_style", env, dataset, seed, wind)), window)
                    rows.append(dict(variant=variant, wind=wind, dataset=dataset, seed=seed, gain=v - o))
    return pd.DataFrame(rows)


def fig_rq3(gains):
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    summary = []
    for i, variant in enumerate(VARIANTS):
        for j, (group, winds) in enumerate(WIND_GROUPS.items()):
            g = gains[(gains.variant == variant) & gains.wind.isin(winds)].gain
            low, high = bootstrap_ci(g)
            y = i * 4 + j
            ax.errorbar(g.mean(), -y, xerr=[[g.mean() - low], [high - g.mean()]], color=GROUP_COLOR[group],
                        marker="o", markersize=4, capsize=2, label=group if i == 0 else None)
            summary.append(dict(variant=variant, group=group, n=len(g), mean_gain=g.mean(), ci_low=low, ci_high=high,
                                frac_better=(g > 0).mean(), wilcoxon_p=stats.wilcoxon(g).pvalue))
        g = gains[gains.variant == variant].gain
        low, high = bootstrap_ci(g)
        summary.append(dict(variant=variant, group="all", n=len(g), mean_gain=g.mean(), ci_low=low, ci_high=high,
                            frac_better=(g > 0).mean(), wilcoxon_p=stats.wilcoxon(g).pvalue))
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set_yticks([-(i * 4 + 1) for i in range(len(VARIANTS))])
    ax.set_yticklabels([VARIANT_LABEL[v] for v in VARIANTS])
    ax.set_xlabel("paired gain in mean return over OPT-style")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    save(fig, "fig_rq3_gain.pdf")
    pd.DataFrame(summary).to_csv(os.path.join(OUT, "rq3_gain_summary.csv"), index=False)


def fig_rq3_cells(gains):
    cells = gains.groupby(["variant", "wind", "dataset"]).gain.mean().unstack(["wind", "dataset"])
    cells = cells.reindex(index=VARIANTS, columns=pd.MultiIndex.from_product([WIND_LEVELS, WIND_DATASETS]))
    values = cells.to_numpy()
    limit = np.nanmax(np.abs(values))
    fig, ax = plt.subplots(figsize=(FULL_W, 1.7))
    image = ax.imshow(values, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    for (r, c), v in np.ndenumerate(values):
        ax.text(c, r, f"{v:+.0f}", ha="center", va="center", fontsize=6.5,
                color="white" if abs(v) > 0.6 * limit else "#222222")
    ax.set_yticks(range(len(VARIANTS)))
    ax.set_yticklabels([VARIANT_LABEL[v] for v in VARIANTS])
    short = {"medium": "M", "expert": "E", "medium-replay": "MR"}
    ax.set_xticks(range(values.shape[1]))
    ax.set_xticklabels([f"w{w}\n{short[d]}" for w, d in cells.columns])
    ax.grid(False)
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.01, label="gain over OPT")
    fig.tight_layout()
    save(fig, "fig_rq3_cells.pdf")


# ======================================================================================
# SECTION 6: APPENDIX FIGURES — FULL CURVES AND PURE ONLINE
# ======================================================================================

def fig_full_curves(env):
    fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 3.6))
    for ax, dataset in zip(axes.flat, DATASETS):
        for arm in ARMS:
            steps, curves = arm_curves(arm, env, dataset)
            mean, low, high = curve_stats(curves)
            ax.plot(steps / 1000, mean, color=ARM_COLOR[arm], linestyle=ARM_STYLE[arm], label=ARM_LABEL[arm])
            ax.fill_between(steps / 1000, low, high, color=ARM_COLOR[arm], alpha=0.15, linewidth=0)
        start = arm_curves("opt_style", env, dataset)[1][:, 0].mean()
        ax.axhline(start, color="#555555", linewidth=0.8, linestyle=(0, (4, 2)), label="end of offline (pure offline)")
        ax.axhline(THRESHOLD[env], color="#bbbbbb", linewidth=0.6, label="solved threshold")
        ax.set_title(dataset)
        ax.set_xlabel("online env steps (k)")
    for ax in axes[:, 0]:
        ax.set_ylabel("eval return")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
    fig.suptitle(ENV_SHORT[env], y=1.0)
    fig.tight_layout()
    save(fig, f"fig_full_curves_{ENV_SHORT[env]}.pdf")


def fig_pure_online():
    panels = [("pure_online", "LunarLander-v3", "LunarLander, calm"), ("pure_online", "Acrobot-v1", "Acrobot, calm")]
    panels += [(f"pure_online_wind_{w}", "LunarLander-v3", f"LunarLander, wind {w}") for w in (5, 10, 15, 20)]
    fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 3.4))
    seed_colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
    for ax, (root, env, title) in zip(axes.flat, panels):
        for seed in SEEDS:
            steps, returns = load_eval(os.path.join(RUNS, root, env, f"seed_{seed}", "eval.csv"), "env_step")
            ax.plot(steps / 1000, returns, color=seed_colors[seed], linewidth=0.9, label=f"seed {seed}")
        ax.axhline(THRESHOLD[env], color="#555555", linewidth=0.8, linestyle=(0, (4, 2)), label="solved threshold")
        ax.set_title(title)
        ax.set_xlabel("env steps (k)")
    for ax in axes[:, 0]:
        ax.set_ylabel("greedy eval return")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.05), frameon=False)
    fig.tight_layout()
    save(fig, "fig_pure_online.pdf")


# ======================================================================================
# SECTION 7: TABLE IV — CALM MEAN RETURN
# ======================================================================================

def calm_table(windows, filename, caption, label, envs=ENVS):
    """Mean-return table; `envs` limits which environments are listed (e.g. only Acrobot for the full window)."""
    rows = []
    for env in envs:
        for dataset in DATASETS:
            values = {arm: np.array([mean_return(*load_eval(eval_csv(arm, env, dataset, s)), windows[env])
                                     for s in SEEDS]) for arm in ARMS}
            best = max(ARMS, key=lambda a: values[a].mean())
            others = [a for a in ARMS if a != best]
            p = [stats.ttest_ind(values[best], values[a], equal_var=False).pvalue for a in others]
            p_holm = dict(zip(others, holm(p)))
            for arm in ARMS:
                low, high = bootstrap_ci(values[arm])
                rows.append(dict(env=env, window=windows[env], dataset=dataset, arm=arm, mean=values[arm].mean(),
                                 ci_low=low, ci_high=high, best=arm == best,
                                 p_holm_vs_best=p_holm.get(arm, np.nan)))
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT, filename + ".csv"), index=False)

    lines = [r"\begin{table*}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{5pt}",
             rf"\caption{{{caption}}}\label{{{label}}}",
             r"\begin{tabular}{ll" + "c" * len(ARMS) + "}", r"\toprule",
             "Env & Dataset & " + " & ".join(ARM_SHORT[a] for a in ARMS) + r" \\", r"\midrule"]
    for env in envs:
        for k, dataset in enumerate(DATASETS):
            cells = []
            for arm in ARMS:
                r = table[(table.env == env) & (table.dataset == dataset) & (table.arm == arm)].iloc[0]
                text = f"{r['mean']:.0f} [{r.ci_low:.0f}, {r.ci_high:.0f}]"
                if r.best:
                    text = rf"\textbf{{{text}}}"
                elif r.p_holm_vs_best < 0.05:
                    text += r"$^\dagger$"
                cells.append(text)
            env_cell = ENV_SHORT[env] if k == 0 else ""
            lines.append(f"{env_cell} & {dataset} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if env != envs[-1] else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table*}"]
    with open(os.path.join(OUT, filename + ".tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", os.path.join(OUT, filename + ".tex"))
    return table


# ======================================================================================
# SECTION 7b: RQ1 TABLE — START RETURN AND EARLY DROP
# ======================================================================================
# Same definitions as analyze_early_drop.py: start = eval return at online step 0 (the offline model);
# early drop = start minus the lowest eval return in (0, budget/6]. Blocks: LunarLander calm, Acrobot calm,
# LunarLander wind 5/10/15/20 on the three wind datasets. Welch NoWU vs WU on the early drop, Holm over the datasets
# of each block (as in analyze_early_drop.py, which covers calm and wind 15 only).
RQ1_BLOCKS = ([(0, "LunarLander-v3", DATASETS), (0, "Acrobot-v1", DATASETS)]
              + [(wind, "LunarLander-v3", WIND_DATASETS) for wind in WIND_LEVELS if wind > 0])


def fmt0(x):
    """Round to an integer; avoid printing "-0" for small negative values."""
    text = f"{x:.0f}"
    return "0" if text == "-0" else text


def start_and_early_drop(env, wind, arm, dataset, seed):
    steps, returns = load_eval(eval_csv(arm, env, dataset, seed, wind))
    early = returns[0] - returns[(steps > 0) & (steps <= BUDGET[env] // 6)].min()
    return returns[0], early


def rq1_table():
    rows = []
    for wind, env, datasets in RQ1_BLOCKS:
        p_values = []
        for dataset in datasets:
            starts, drops = {}, {}
            for arm in ARMS:
                pairs = np.array([start_and_early_drop(env, wind, arm, dataset, s) for s in SEEDS])
                starts[arm], drops[arm] = pairs[:, 0], pairs[:, 1]
            p_values.append(stats.ttest_ind(drops["std_no_warmup"], drops["std_warmup"], equal_var=False).pvalue)
            for arm in ARMS:
                low, high = bootstrap_ci(drops[arm])
                rows.append(dict(wind=wind, env=env, dataset=dataset, arm=arm, start=starts[arm].mean(),
                                 early_drop=drops[arm].mean(), ci_low=low, ci_high=high))
        for dataset, q in zip(datasets, holm(p_values)):
            for row in rows:
                if (row["wind"], row["env"], row["dataset"]) == (wind, env, dataset):
                    row["p_holm_nowu_vs_wu"] = q
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT, "table_rq1_early_drop.csv"), index=False)

    lines = [r"\begin{table*}[!htbp]", r"\centering\footnotesize\setlength{\tabcolsep}{5pt}",
             r"\caption{RQ1: start return (end of offline training) and early drop (start minus the lowest "
             r"evaluation in the first sixth of the online phase; positive = the return fell), mean [95\% CI], "
             r"5 seeds. $\dagger$: early drop of Std no-WU and Std + WU differs (Welch, Holm over the datasets "
             r"of a block, $p<0.05$).}\label{tab:rq1}",
             r"\begin{tabular}{llr" + "c" * len(ARMS) + "}", r"\toprule",
             r"Setting & Dataset & Start & \multicolumn{4}{c}{Early drop} \\",
             r"\cmidrule(lr){4-7}",
             " & & & " + " & ".join(ARM_SHORT[a] for a in ARMS) + r" \\", r"\midrule"]
    for b, (wind, env, datasets) in enumerate(RQ1_BLOCKS):
        name = ENV_SHORT[env] + (" calm" if wind == 0 else f" wind {wind}")
        for k, dataset in enumerate(datasets):
            sub = table[(table.wind == wind) & (table.env == env) & (table.dataset == dataset)].set_index("arm")
            cells = []
            for arm in ARMS:
                r = sub.loc[arm]
                text = f"{fmt0(r.early_drop)} [{fmt0(r.ci_low)}, {fmt0(r.ci_high)}]"
                if arm == "std_warmup" and r.p_holm_nowu_vs_wu < 0.05:
                    text += r"$^\dagger$"
                cells.append(text)
            lines.append(f"{name if k == 0 else ''} & {dataset} & {sub.start.iloc[0]:.0f} & "
                         + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if b < len(RQ1_BLOCKS) - 1 else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table*}"]
    with open(os.path.join(OUT, "table_rq1_early_drop.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", os.path.join(OUT, "table_rq1_early_drop.tex"))
    return table


# ======================================================================================
# SECTION 8: MAIN
# ======================================================================================

def main():
    os.makedirs(OUT, exist_ok=True)
    fig_rq1_early()
    fig_wind_levels()
    gains = paired_gains()
    gains.to_csv(os.path.join(OUT, "rq3_paired_gains.csv"), index=False)
    fig_rq3(gains)
    fig_rq3_cells(gains)
    for env in ENVS:
        fig_full_curves(env)
    fig_pure_online()
    calm_table(TABLE_WINDOW, "table_calm",
               r"Calm mean return [95\% CI], 5 seeds. LunarLander: 300k steps; Acrobot: first 75k steps. "
               r"Bold: best arm; $\dagger$: worse than best (Welch, Holm, $p<0.05$).", "tab:calm")
    calm_table(BUDGET, "table_calm_acrobot_full",
               r"As Table~\ref{tab:calm}, Acrobot over the full 100k steps.", "tab:calm_full",
               envs=[e for e in ENVS if e.startswith("Acrobot")])
    rq1_table()
    if os.path.isdir(PAPER_FIG_DIR):
        for name in os.listdir(OUT):
            if name.endswith((".pdf", ".tex")):
                shutil.copy(os.path.join(OUT, name), PAPER_FIG_DIR)
        print("copied figures/tables to", PAPER_FIG_DIR)


if __name__ == "__main__":
    main()
