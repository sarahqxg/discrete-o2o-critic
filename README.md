# Critic handling in offline-to-online RL with discrete actions

This repository holds the code for a controlled study of what to do with the critic (Q-function) after offline
pre-training, when an agent continues to learn online. Everything uses discrete actions, on **LunarLander-v3** and
**Acrobot-v1**.

All O2O arms start from the same offline model and share one Double-DQN backbone. They differ only in what happens to
the Q-function after the offline phase:

| Arm | Script | Offline data kept online? | Critic after offline phase |
|---|---|---|---|
| Std O2O, no warm-up | `o2o_std_no_warmup.py` | yes (50/50 batches) | keep training the offline Q |
| Std O2O + warm-up | `o2o_std_warmup.py` | yes (50/50 batches) | keep training the offline Q |
| WSRL-style (Zhou et al., ICLR 2025) | `o2o_wsrl_style.py` | no | recalibrate the offline Q on online data only |
| OPT-style (Shin et al., ICML 2025) | `o2o_opt_style.py` | yes (50/50 batches) | add a new Q_on; act on (1 − κ)·Q_off + κ·Q_on |

There is also a dynamics-shift extension for LunarLander only, where the offline phase is calm and the online phase is
windy. Several robustness variants of OPT-style were run under that shift.

Everything is pure PyTorch on CPU. A single script needs no GPU and runs on a laptop.

---

## 1. Set-up

Tested on macOS (Apple silicon) with **Python 3.12.7**, CPU only.

```bash
git clone https://github.com/sarahqxg/discrete-o2o-critic.git
cd discrete-o2o-critic/code
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install swig                                   # needed to build Box2D (LunarLander)
pip install "torch==2.15.0" "gymnasium[box2d]==1.4.0" "numpy==2.5.4" \
            "pandas==3.1.2" "scipy==1.18.1" "matplotlib==3.11.2" "pillow==13.0.0"
```

Versions used for the paper: torch 2.15.0, gymnasium 1.4.0, Box2D 2.3.10, numpy 2.5.4, pandas 3.1.2, scipy 1.18.1,
matplotlib 3.11.2, Pillow 13.0.0.

**Run every command below from inside `code/`, with the venv active.** All outputs go to `code/runs/`, which is not
in git. Each run writes its own `config.json`, which records the settings and seed that produced it.

---

## 2. Presettings (already in the code, nothing to edit)

All shared hyperparameters live at the top of `ddqn_shared.py`. Script-specific ones live at the top of each script.

**Backbone (every phase and arm):** the Double DQN with RL Baselines3 Zoo's tuned DQN settings (`hyperparams/dqn.yml`,
the same for both envs).

| Setting | Value |
|---|---|
| Optimizer / learning rate | Adam, 6.3e-4 |
| Batch size | 128 |
| Replay buffer (online training) | 50,000 |
| γ | 0.99 |
| Target network | hard copy every 250 env steps (offline: every 250 gradient steps) |
| Training | every 4 env steps, 4 gradient steps (update-to-data ratio 1) |
| Q-network | MLP [256, 256], ReLU, LayerNorm after each hidden layer (pure offline and all O2O arms; pure online has no LayerNorm) |
| TD loss | Huber (δ = 1); max gradient norm 10 |
| Exploration | pure online: ε 1.0 → 0.1 over the first 12k env steps; warm-up and O2O: ε = 0.1 constant |
| Evaluation | greedy, every 5k env steps, 10 episodes |
| Offline penalty | CQL, α = 1.0 (offline phase only) |
| Device | CPU |

**Phase lengths:**

| | LunarLander-v3 | Acrobot-v1 |
|---|---|---|
| Pure online: stop at convergence (mean of last 10 greedy evals ≥ threshold), cap 500k | threshold 200 | threshold −100 |
| Dataset size = offline gradient steps | 300,000 | 100,000 |
| Online budget (warm-up included) | 300,000 env steps | 100,000 env steps |
| Warm-up K (frozen offline policy fills the online buffer) | 5,000 | 5,000 |
| OPT: Q_on pre-training (meta-adaptation) | 2K = 10,000 gradient steps | 10,000 |
| OPT: κ linear 0.1 → 0.9 over | 150,000 env steps | 50,000 env steps |

**Seeds:** 5 seeds (0–4) for every condition. Each run seeds `random`, `numpy`, `torch` and `env.reset`. All datasets
of an env come from **pure-online seed 0**. The collection env seeds are fixed in `generate_offline_datasets.py`
(random 20000, medium 20001, expert 20002).

**Datasets** (`generate_offline_datasets.py`):

| Dataset | Content |
|---|---|
| `random` | uniform random actions |
| `medium` | pure-online checkpoint whose ε-greedy (0.1) normalized score is nearest 50 |
| `expert` | converged pure-online checkpoint, ε-greedy (0.1) |
| `medium-expert` | first half of medium + first half of expert |
| `medium-replay` | every transition pure online saw up to the medium checkpoint |

**Wind** (LunarLander online phase only): Gymnasium's built-in wind with `wind_power = P` and
`turbulence_power = 0.1·P`, for P ∈ {5, 10, 15, 20}. Datasets and offline models stay calm.

---

## 3. Reproduce the experiments, step by step

The steps must run in this order: each one reads the outputs of the one before. Wall-clock times are from one run on
an Apple-silicon laptop (CPU); independent runs can go in parallel terminals.

### Step 1: pure online (behaviour policies + online baseline)

```bash
python train_pure_online.py                       # both envs, seeds 0-4, stops at convergence
```
Output: `runs/pure_online/<env>/seed_<n>/` (eval curve, checkpoints every 5k env steps, every transition logged).
Seed 0 is used to build the datasets.

### Step 2: offline datasets (one size per env)

```bash
python generate_offline_datasets.py --envs LunarLander-v3 --size 300000
python generate_offline_datasets.py --envs Acrobot-v1      --size 100000
```
Output: `runs/datasets/<env>/<dataset>.npz` + `.json`, `medium_selection.csv` and `reference_returns.json`
(J_random and J_expert for the normalized score).

### Step 3: pure offline (DDQN + CQL) — also the starting model of every O2O arm

```bash
python train_pure_offline.py --envs LunarLander-v3 --offline-steps 300000
python train_pure_offline.py --envs Acrobot-v1      --offline-steps 100000
```
5 datasets × 5 seeds per env. Output: `runs/pure_offline/<env>/<dataset>/seed_<n>/offline_final.pt` (Q, target
and Adam state). About 8 min per LunarLander run.

### Step 4: O2O arms, calm (both envs, 5 datasets, 5 seeds)

```bash
python o2o_std_no_warmup.py
python o2o_std_warmup.py
python o2o_wsrl_style.py
python o2o_opt_style.py
```
Each script runs both envs × 5 datasets × seeds 0–4 by default. You can split a script across terminals with
`--envs`, `--datasets` and `--seeds`, for example:
```bash
python o2o_opt_style.py --envs LunarLander-v3 --datasets expert --seeds 0 1 2
```
Output: `runs/o2o/<arm>/<env>/<dataset>/seed_<n>/` (`eval.csv`, `train_episodes.csv`, `summary.json`, checkpoints).
Times per LunarLander run: Std / WSRL about 8 min, OPT about 33 min. Acrobot OPT about 6 min.

### Step 5: wind extension (LunarLander only)

Windy reference returns, used for normalized scores in wind (one per level):
```bash
for P in 5 10 15 20; do python compute_wind_reference_returns.py --wind-power $P; done
```

Pure online from scratch in wind (baseline at each level):
```bash
for P in 5 10 15 20; do
  python train_pure_online.py --envs LunarLander-v3 --wind-power $P --tag pure_online_wind_$P
done
```

O2O arms in wind. Level 15 uses all 5 datasets; levels 5, 10 and 20 use medium, expert and medium-replay:
```bash
for ARM in o2o_std_no_warmup o2o_std_warmup o2o_wsrl_style o2o_opt_style; do
  python $ARM.py --envs LunarLander-v3 --wind-power 15
  for P in 5 10 20; do
    python $ARM.py --envs LunarLander-v3 --datasets medium expert medium-replay --wind-power $P
  done
done
```
Output: `runs/o2o_wind_<P>/<arm>/...` and `runs/pure_online_wind_<P>/...`.

### Step 6: robustness variants of OPT-style (RQ3, LunarLander)

The three main variants use calm + wind 5/10/15/20 × {medium, expert, medium-replay} × seeds 0–4. Omit
`--wind-power` for calm:
```bash
for P in "" 5 10 15 20; do
  W=""; [ -n "$P" ] && W="--wind-power $P"
  python o2o_opt_adaptive_kappa.py --kappa-mode fixed  --envs LunarLander-v3 --datasets medium expert medium-replay $W
  python o2o_opt_adaptive_kappa.py --kappa-mode bandit --envs LunarLander-v3 --datasets medium expert medium-replay $W
  python o2o_opt_dynamics_weight.py                    --envs LunarLander-v3 --datasets medium expert medium-replay $W
done
```

Exploratory variants (seed 0 only, reported as exploratory in the paper), on calm + the four wind levels:
```bash
for P in "" 5 10 15 20; do
  W=""; [ -n "$P" ] && W="--wind-power $P"
  python o2o_opt_adaptive_kappa.py --kappa-mode error --envs LunarLander-v3 --datasets medium expert medium-replay --seeds 0 $W
  python o2o_opt_shift_kappa.py       --envs LunarLander-v3 --datasets medium expert medium-replay --seeds 0 $W
  python o2o_opt_shared_min_target.py --envs LunarLander-v3 --datasets medium expert medium-replay --seeds 0 $W
done
# history input: wind 15, seed 0; delta input: wind 15, seeds 0-4
python o2o_opt_history.py                 --envs LunarLander-v3 --datasets medium expert medium-replay --seeds 0 --wind-power 15
python o2o_opt_history.py --context delta --envs LunarLander-v3 --datasets medium expert medium-replay --wind-power 15
```
Output: `runs/o2o[_wind_<P>]/opt_kappa_{fixed,bandit,error}/`, `opt_dynamics_weight/`, `opt_shift_kappa/`,
`opt_shared_min/`, `opt_history/`, `opt_delta/`.

### Step 7: analysis, figures and tables

```bash
python analyze_results.py                          # calm: metrics, bootstrap CIs, Welch + Holm, figures
for P in 5 10 15 20; do python analyze_results.py --wind-power $P; done
python make_paper_figures.py                       # paper figures + calm table (reads runs/ only)
```
- `analyze_results.py` writes `runs/analysis[_wind_<P>]/`: `per_run_metrics.csv`, `summary_by_arm.csv`,
  `t_tests.csv`, `baselines.csv`, `figures/`.
- `make_paper_figures.py` writes `runs/paper_figures/` (PDF + PNG + the CSV behind each figure). It needs every run
  from steps 1–6.

Extra analyses behind numbers quoted in the paper text:
```bash
python analyze_early_drop.py          # RQ1: early drop per arm; Welch NoWU vs WU with Holm (45 tests)
python analyze_robustness_5seed.py    # RQ3: 5-seed variants vs OPT, paired by seed (per cell, Holm, pooled bootstrap CI)
python analyze_variants_seed0.py      # RQ3: all variants on seed 0 vs OPT (exploratory table)
```
Outputs: `runs/o2o_no_warmup_logs/analysis/`, `runs/robustness_5seed_analysis/`, `runs/own_method_analysis/`.

Statistics: mean over 5 seeds with a 95% percentile-bootstrap CI (10,000 resamples, seed 0), and Welch t-tests with
Holm–Bonferroni correction. RQ3 compares each variant with OPT-style paired by seed, since both start from the same
offline model.

### Optional: visual check

```bash
python record_agent_videos.py --envs LunarLander-v3 --datasets expert --seeds 0
```
For each arm, this records one greedy episode as a GIF at three moments (end of offline training, end of warm-up,
final). Output: `runs/videos/`.

---

## 4. Quick smoke test (about 10 seconds)

To check the set-up without the full budget:
```bash
python train_pure_online.py --envs Acrobot-v1 --seeds 0 --max-steps 20000 --tag smoke
```
It prints progress every 5k steps and ends with "NOT converged within 20000 steps" (expected at this short cap). It
writes `runs/smoke/Acrobot-v1/seed_0/` (`eval.csv`, `config.json`, checkpoints).

---

## 5. File map

| File | What it does |
|---|---|
| `ddqn_shared.py` | Shared module: hyperparameters, env/wind, seeding, Q-network, replay buffer, Double-DQN/CQL update, evaluation, the common O2O loop |
| `train_pure_online.py` | Pure online DDQN; checkpoints = behaviour policies |
| `generate_offline_datasets.py` | Builds the 5 datasets from pure-online seed 0 |
| `train_pure_offline.py` | DDQN + CQL on each dataset |
| `o2o_std_no_warmup.py`, `o2o_std_warmup.py`, `o2o_wsrl_style.py`, `o2o_opt_style.py` | The four O2O arms |
| `o2o_opt_adaptive_kappa.py` | OPT variants: fixed κ = 0.5, bandit κ (sliding-window UCB), error-based κ |
| `o2o_opt_dynamics_weight.py` | OPT variant: DARC-style dynamics weighting of the offline TD loss |
| `o2o_opt_shift_kappa.py`, `o2o_opt_shared_min_target.py`, `o2o_opt_history.py` | Exploratory OPT variants |
| `compute_wind_reference_returns.py` | Random / expert reference returns in wind |
| `analyze_results.py` | Metrics, statistics, figures |
| `make_paper_figures.py` | Figures and tables for the paper |
| `analyze_early_drop.py` | RQ1 early-drop metrics and NoWU vs WU tests |
| `analyze_robustness_5seed.py` | RQ3 5-seed variants vs OPT-style (paired by seed) |
| `analyze_variants_seed0.py` | RQ3 exploratory seed-0 comparison of all variants |
| `record_agent_videos.py` | GIFs for the visual check |

The module docstring of each script states the method it implements and the paper or repository it follows.
