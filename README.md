# Reward Shaping in Deep Q-Network Trading

Code, derived data and results for a study of how reward design affects Deep
Q-Network (DQN) trading agents. The repository has two parts:

| Part | What it is | Status of its headline claim |
|---|---|---|
| `expansion/` | **Main study.** 6 ETFs, 87 out-of-sample asset-years (2010–2025), 7 reward specifications, 10 seeds each — 6,090 agents | Current |
| `DQN_Momentum_Strategy.ipynb` | Original single-window study on 0050.TW (one 122-day test window) | **Superseded** — its performance claim does not generalize (see below) |

## Main findings (`expansion/`)

- **Momentum shaping cures policy collapse.** Under raw-return reward, 22.2% of
  agents never trade in their test year; under momentum shaping, 2.3%; with the
  momentum bonus alone, 0.7%.
- **It is not a reward-scale effect.** A raw-return control rescaled to match the
  shaped reward's per-step dispersion (×4.3) collapses as often as raw return (23.0%).
- **Collapse is a learning failure, not optimal inaction.** It is inconsistent across
  seeds trained on the same data (mixed outcomes in 49 of 87 asset-years), unrelated
  to the profitability of the training window, nearly as frequent with zero
  transaction costs (20.7%), and less frequent with four times as many gradient
  steps (14.1%).
- **Shaping does not improve out-of-sample performance.** Across 87 asset-years,
  shaping raises neither total return nor Sharpe ratio (Wilcoxon signed-rank,
  Holm-adjusted) and deepens maximum drawdown. This holds under four alternative
  hyperparameter settings (zero cost, 4× gradient steps, learning rate 1e-4, γ = 0.99).
- **Mechanism: the agent learns the rule written into the reward.** Shaped agents hold
  the same position as a 10-day momentum rule on 77% of days (raw-return agents: 42%),
  and their test-year returns track that rule's returns across asset-years
  (Spearman ρ = 0.87; raw-return agents ρ = 0.24).
- **A single window can mislead.** On 0050.TW over 2019–2025 alone, shaped agents beat
  raw-return agents by +4.7 percentage points a year — the kind of result the original
  notebook reported. Across the other markets and periods the difference is zero or
  negative.

Full tables: `expansion/results/analysis/analysis_report.md`.

## Reproducing the main study

Requirements: see `requirements.txt` (Python 3.11, PyTorch with CUDA). Run from
`expansion/`:

```bash
python data_fetch.py          # download prices for 2004-01-02 .. 2026-06-22 and build the cleaned panel
python data_fingerprint.py    # verify the download against data/price_data_fingerprint.csv
python folds.py               # build the 87 walk-forward asset-years
python validate_env.py        # step-by-step check of the GPU environment against the notebook's
python validate_env_numpy.py  # same check for the CPU environment used in training
python calibrate_scale.py     # reward-scale calibration for the scale-matched control (k = 4.3)
python run_grid.py            # train 6,090 agents; checkpoints after each batch (~2.4 h on a GTX 1060)
python analyze.py             # statistics (fold-level unit, Wilcoxon + Holm, cluster bootstrap)
python mechanism.py           # rule-imitation and collapse-vs-market analyses
python make_figures_v2.py     # figures
```

Robustness checks added after a simulated peer review (2026-12-02):

```bash
python review_extras.py       # collapsed seeds per cell, collapse vs training window,
                              # calendar-year cluster bootstrap, mechanism regression, seed dispersion
python sharpe_zero_rf.py      # Sharpe ratio with a zero risk-free rate
python robustness.py          # RAW, SCALED, SHAPED under kappa = 0, 4x steps, lr 1e-4, gamma 0.99
                              # (4 seeds per cell, 4,176 agents, ~102 min on a GTX 1060)
python robustness_analyze.py  # tables in results_robustness/
python shaped_vs_scaled.py    # momentum-shaped minus scale-matched collapse in each of the five settings
python trading_only.py        # supplementary comparison among agents that traded (Section 5.3)
```

One result of the robustness run qualifies the scale-control finding: with a learning
rate of 1e-4 the scale-matched control collapses more often than raw return
(30.5% vs 22.7%) and earns more. It is one of 16 unadjusted scale-control comparisons
with four seeds per cell; it does not affect the effect of momentum shaping on collapse.

`validate_replication.py` re-runs the original single-window setting with the new
engine; it needs the checkpoint file produced by the notebook's Section 8.

## Teaching notebook and independent reproduction (`teaching/`)

`teaching/DQN_reward_shaping_skilltree.ipynb` is a bilingual (Traditional Chinese and
English) tutorial built on the study's own data. It walks a skill tree from the data
audit and the walk-forward split through state features, the trading environment, the
seven rewards, batched DQN training, metrics, asset-year inference, and each result of
the paper, explaining every step as principle, formulas, algorithm and program logic.

It also re-derives every number in the manuscript. The trained agents' greedy test-year
actions are stored in `expansion/results/agent_actions.npz` and
`expansion/results_robustness/robustness_actions.npz` (written by
`expansion/export_actions.py`); replaying them through the trading environment rebuilds
every agent's portfolio and metrics without retraining, and the notebook then replays
the analysis scripts' random streams in their original order. Each manuscript number is
registered in `teaching/findings.csv`; the last two units print the reproduction report
and the items that differ.

```bash
cd teaching
python build_notebook.py --execute                              # about 5 minutes with a GPU
python check_reproduction.py findings.csv repro_results.json    # the same comparison outside the notebook
```

The first cell clones this repository, installs missing packages at the versions in
`requirements.txt`, and downloads the prices when they are absent, so the notebook also
runs on Colab or Binder as it is.

### Implementation

`engine.py` trains thousands of independent DQN agents at once. Each agent has its own
network, Adam state, replay buffer and gradient-norm clipping; parameters are stacked
along an agent dimension so that one batched matrix multiplication on the GPU serves
all agents, while the trading environment is vectorized across agents on the CPU. The
environment reproduces the notebook's `MomentumEnvironment` exactly (states, portfolio
values and termination flags identical; rewards within 1e-12), and the learning
algorithm reproduces `MomentumDQNAgent`, including its quirk of leaving the target
network in training mode.

## Data

Prices are daily adjusted closes from Yahoo Finance for 0050.TW, SPY, EWA, EZA, EWJ and
GLD. **Raw price files are not included**, in keeping with the data provider's terms.
`data_fetch.py` downloads them for the fixed date range; `data_fingerprint.py` compares
the download with `data/price_data_fingerprint.csv` (SHA-256 of each file, plus row
counts, dates, first/last close and the sum of closes, which do not depend on CSV
formatting). Yahoo Finance may revise back-adjusted prices after new dividends, so a
later download can differ slightly; the fingerprint shows whether it does.

Data cleaning: in the source series for 0050.TW, the adjustment for the fund's 2025
four-for-one split is applied only from 2014-01-02, and 2009 contains moves beyond
Taiwan's ±7% price limit. 0050.TW is therefore used only from 2014-01-02
(`data/data_quality_report.csv`).

`data_audit_twse.py` checks that period against the Taiwan Stock Exchange's unadjusted closes and ex-dividend records
(TWSE open data; derived files `data/twse_0050_exdividend.csv` and `data/twse_0050_sessions.csv`). The adjusted series
matches the dividend-inclusive return to within 0.1 percentage points on 21 of the 22 ex-dividend dates; on
2014-10-24 it rises 7.1% where the dividend-inclusive return is −0.7%. `data_fetch.py` corrects
it by multiplying all earlier 0050.TW prices by the ratio of the two gross returns (1.079), so that the return on
that day equals the dividend-inclusive one and later prices, including every test year, are unchanged; the day lies
only in the training window of the 0050.TW 2019 asset-year. All results in this repository were computed on the
corrected series (2026-12-03 rerun). The series also repeats the previous price on 11 days without a
session (typhoon closures; the June 2025 split halt, in the 2025 test year) and omits 11 sessions, mostly Saturday
make-up days; neither changes cumulative returns.

Included derived data and results:

| Path | Contents |
|---|---|
| `expansion/data/fold_definitions.csv` | Train/test dates of the 87 asset-years |
| `expansion/data/data_quality_report.csv` | Data audit |
| `expansion/results/analysis/agent_level_metrics.csv` | Metrics for every one of the 6,090 agents |
| `expansion/results/analysis/fold_level_means.csv` | Cell means used for inference |
| `expansion/results/analysis/benchmark_metrics.csv` | Buy-and-hold and momentum-rule benchmarks (50% and 100% exposure) |
| `expansion/results/analysis/table1_summary.csv`, `table2_paired_tests.csv` | Summary and paired tests |
| `expansion/results/analysis/training_curves_every10.csv` | Episode reward every 10 episodes, every agent |

## The original notebook

`DQN_Momentum_Strategy.ipynb` is the first, single-window version of this study
(0050.TW, 2021-06-22 to 2026-06-22, 90/10 split, 10 seeds). Its finding that shaping
significantly raised total return and Sharpe ratio held in that window but does not
hold across the 87 asset-years of the main study, for the reason given above. It is
kept as a teaching companion and as the replication target for
`expansion/validate_replication.py`.

Two corrections to descriptions that accompanied the original version: the drawdown
penalty in the code is `20 × DD × 1{DD > 0.1}` (not `20 × max(0, DD − 0.1)`), and its
buy-and-hold benchmark invests 50% of capital, not 100%.
