# -*- coding: utf-8 -*-
"""Write findings.csv: every checkable claim in the manuscript (body.tex of the Computational Economics
submission, version of 2026-12-02), transcribed by hand. The values below are copied from the manuscript,
never computed; the notebook computes them independently and compares.

Order follows the manuscript: abstract, introduction, Sections 3-4 (model, design), Section 5 (results,
tables), Section 6 (discussion), Section 7 (conclusion), figure captions.

    python make_findings.py        # writes findings.csv next to this file
"""
import csv
from pathlib import Path

ROWS = []


def R(fid, loc, kind, reported, unit, note=""):
    ROWS.append(dict(id=fid, location=loc, kind=kind, reported=reported, decimals="", scale="", unit=unit, note=note))


# ---------------------------------------------------------------- abstract
R("A_n_rewards", "Abstract", "count", "7", "R0")
R("A_n_etfs", "Abstract", "count", "6", "F1")
R("A_n_assetyears", "Abstract", "count", "87", "F2")
R("A_period", "Abstract: out-of-sample asset-years 2010-2025", "text", "2010-2025", "F2")
R("A_seeds", "Abstract: ten independent seeds per cell", "count", "10", "Q1")
R("A_agents", "Abstract", "count", "6090", "Q1")
R("A_coll_shaped", "Abstract: SHAPED collapse", "value", "2.3", "K1", "percent of agents")
R("A_coll_raw", "Abstract: RAW collapse", "value", "22.4", "K1", "percent of agents")
R("A_coll_scaled", "Abstract: SCALED collapse", "value", "23.0", "K1", "percent of agents")
R("A_fail_seeds", "Abstract: collapse varies across seeds", "text", "mixed cells exist", "K2")
R("A_fail_cost", "Abstract: collapse persists without transaction costs", "text", "kappa=0 RAW collapse not lower", "K2")
R("A_fail_long", "Abstract: collapse falls with longer training", "text", "long RAW collapse lower", "K2")
R("A_no_ret", "Abstract: shaping raises neither total return ...", "text", "SHAPED-RAW return not positive", "K3")
R("A_no_sharpe", "Abstract: ... nor Sharpe ratio", "text", "SHAPED-RAW Sharpe not positive", "K3")
R("A_deeper_dd", "Abstract: deepens maximum drawdown", "text", "SHAPED-RAW maxDD negative, Holm p<0.05", "K3")
R("A_four_variants", "Abstract: also under four alternative hyperparameter settings", "text",
  "in every variant: return and Sharpe not significantly positive, maxDD CI below zero", "X3")
R("A_agree", "Abstract: same position as the rule on 77% of days", "value", "77", "K4", "percent")
R("A_rho", "Abstract: Spearman rho", "value", "0.87", "K4")
R("A_single_window", "Abstract: single-window evaluation would have reported a significant gain", "text",
  "0050.TW CI above zero", "X1")

# ---------------------------------------------------------------- introduction
R("I_train_days", "Sec. 1: 1,200 trading days used for training", "count", "1200", "F2")
R("I_coll_raw", "Sec. 1 findings: 22.4%", "value", "22.4", "K1")
R("I_coll_shaped", "Sec. 1 findings: 2.3%", "value", "2.3", "K1")
R("I_coll_mom", "Sec. 1 findings: momentum bonus alone 0.7%", "value", "0.7", "K1")
R("I_coll_scaled", "Sec. 1 findings: scale-matched control 23.0%", "value", "23.0", "K1")
R("I_fail_train", "Sec. 1: collapse unrelated to profitability of the training window", "text",
  "training-window return: p>0.05", "K2")
R("I_fail_cost", "Sec. 1: nearly as frequent without transaction costs", "text", "kappa=0 CI includes zero", "K2")
R("I_fail_long", "Sec. 1: less frequent with longer training", "text", "long CI below zero", "K2")
R("I_no_bh50", "Sec. 1: no specification beats an exposure-matched buy-and-hold", "text",
  "every reward mean return < 50% buy-and-hold", "K3")
R("I_four_changes", "Sec. 1: these results hold under four changes to the training hyperparameters", "text",
  "same as A_four_variants", "X3")
R("I_agree_shaped", "Sec. 1: 77% of days", "value", "77", "K4")
R("I_agree_raw", "Sec. 1: against 42% for raw-return agents", "value", "42", "K4")
R("I_rho", "Sec. 1: Spearman rho = 0.87", "value", "0.87", "K4")
R("I_rule_zero", "Sec. 1: the rule's record over 2010-2025 is close to zero", "text", "|mom50| < 1 pp", "K4")
R("I_tw_gain", "Sec. 1: Taiwan ETF +4.9 pp per year", "value", "4.9", "X1")
R("I_only_one", "Sec. 1: only one of eight subsamples with a significant positive difference", "text",
  "exactly one of 8 CIs above zero (0050.TW)", "X1")
R("I_others_neg_or_zero", "Sec. 1: in the two periods and five other markets negative or indistinguishable", "text",
  "7 subsamples: CI includes zero or lies below", "X1")

# ---------------------------------------------------------------- Section 3: model
R("M_state_dim", "Sec. 3.1: state in R^10", "count", "10", "S1")
R("M_kappa", "Sec. 3.1: kappa = 0.001", "value", "0.001", "S2")
R("M_exposure_half", "Sec. 3.1: exposure never exceeds about half of the portfolio", "text",
  "max asset share over all test replays <= 0.6", "S2")
R("M_start_day", "Sec. 3.1: episode starts on the 31st day (first 30 for indicators)", "count", "30", "S2",
  "index of first trading step")
R("M_bonus_future", "Sec. 3.2: bonus uses M10(t+1), state uses information up to t", "text",
  "reward uses F[t+1], state uses F[t]", "R0")
R("M_k", "Sec. 3.2: k = 4.3", "value", "4.3", "R0")
R("M_k_median", "Sec. 3.2: median ratio SHAPED/RAW 4.32", "value", "4.32", "R0")
R("M_k_iqr_lo", "Sec. 3.2: IQR 3.81-5.03 (low)", "value", "3.81", "R0")
R("M_k_iqr_hi", "Sec. 3.2: IQR 3.81-5.03 (high)", "value", "5.03", "R0")
R("M_dsr_eta", "Sec. 3.2: eta = 0.01", "value", "0.01", "R0")

# ---------------------------------------------------------------- Section 4: design
R("D_n_etfs", "Sec. 4.1: six ETFs", "count", "6", "F1")
R("D_first", "Sec. 4.1: window starts 2 January 2004", "text", "2004-01-02", "F1")
R("D_last", "Sec. 4.1: window ends 22 June 2026", "text", "2026-06-22", "F1")
R("D_gld_first", "Sec. 4.1: GLD from 18 November 2004", "text", "2004-11-18", "F1")
R("D_split_date", "Sec. 4.1: 0050.TW split adjustment applied only from 2 January 2014", "text", "2014-01-02", "F1")
R("D_price_before", "Sec. 4.1: price falls from 37.19 ...", "value", "37.19", "F1")
R("D_price_after", "Sec. 4.1: ... to 9.27", "value", "9.27", "F1")
R("D_volume_x4", "Sec. 4.1: volume rises roughly fourfold", "text", "volume ratio between 3 and 5", "F1")
R("D_2009_moves", "Sec. 4.1: 2009 contains eleven daily moves beyond +-7%", "count", "11", "F1")
R("D_0050_days", "Sec. 4.1: 0050.TW from 2014 has 3,035 trading days", "count", "3035", "F1")
R("D_0050_clean", "Sec. 4.1: after 2014-01-02 no daily move breaches the price limit", "text", "max |ret| <= 0.07", "F1")
R("D_others_clean", "Sec. 4.1: other five series: no duplicates, gaps > 5 days or non-positive prices", "text",
  "dup=0, max gap<=5, nonpos=0", "F1")
R("D_oct2008", "Sec. 4.1: their largest daily moves fall in October 2008", "text", "all five in 2008-10", "F1")
R("W_train_len", "Sec. 4.2: training window 1,200 trading days", "count", "1200", "F2")
R("W_warmup", "Sec. 4.2: test series prefixed by last 30 training days", "count", "30", "F2")
R("W_years", "Sec. 4.2: test years 2010-2025 (five ETFs), 2019-2025 (0050.TW)", "text", "as stated", "F2")
R("W_n", "Sec. 4.2: 87 asset-years", "count", "87", "F2")
R("W_days_min", "Sec. 4.2: 239 test days (min)", "count", "239", "F2")
R("W_days_max", "Sec. 4.2: 253 test days (max)", "count", "253", "F2")
R("W_no_overlap", "Sec. 4.2: training and test windows never overlap", "text", "train_end < test_start", "F2")
R("W_no_lookahead", "Sec. 4.2: indicator inputs at day t use prices up to t only", "text",
  "features unchanged when later prices are altered", "S1")
R("Q_hparams", "Sec. 4.3: network and training hyperparameters", "text", "engine.py matches Sec. 4.3", "Q1")
R("Q_cells", "Sec. 4.3: 87 x 7 = 609 cells", "count", "609", "Q1")
R("Q_agents", "Sec. 4.3: 6,090 agents", "count", "6090", "Q1")
R("Q_batch_size", "Sec. 4.4: batches of 1,218 agents (two per cell)", "count", "1218", "Q1")
R("Q_batch_minutes", "Sec. 4.4: 25-35 minutes each", "text", "every batch in [25, 35] min", "Q1")
R("Q_total_minutes", "Sec. 4.4: 141 minutes in total", "count", "141", "Q1")
R("Q_peak_mib", "Sec. 4.4: peak GPU memory 1,831 MiB", "count", "1831", "Q1")
R("Q_batched_equiv", "Sec. 4.4: one batched matmul serves all agents (separate parameters per agent)", "text",
  "batched forward == per-agent nn.Sequential", "Q1")
R("Q_env_exact", "Sec. 4.4: states, values and termination flags agree exactly; rewards within 1e-12", "text",
  "max diffs 0 / 0 / 0 / <=1e-12", "S2")
R("Q_rep_shaped_new", "Sec. 4.4: new implementation, shaped total return 9.78%", "value", "9.78", "Q1")
R("Q_rep_shaped_new_sd", "Sec. 4.4: +- 3.40%", "value", "3.40", "Q1")
R("Q_rep_shaped_orig", "Sec. 4.4: original code 10.64%", "value", "10.64", "Q1")
R("Q_rep_shaped_orig_sd", "Sec. 4.4: +- 1.83%", "value", "1.83", "Q1")
R("Q_rep_mwu_p", "Sec. 4.4: Mann-Whitney p = 0.54", "value", "0.54", "Q1")
R("Q_rep_raw_new", "Sec. 4.4: 12 of 30 raw-return agents collapsed", "count", "12", "Q1")
R("Q_rep_raw_orig", "Sec. 4.4: against 7 of 10", "count", "7", "Q1")
R("Q_rep_fisher_p", "Sec. 4.4: Fisher exact p ~ 0.15", "value", "0.15", "Q1")
R("B_rule", "Sec. 4.5: 50% momentum rule buys when M10(t) > 0, sells otherwise", "text", "as stated", "M1")
R("I_rf", "Sec. 4.6: Sharpe ratio with 2% annual risk-free rate", "value", "0.02", "M1")
R("I_nboot", "Sec. 4.6: 5,000 bootstrap resamples", "count", "5000", "I1")
R("I_nclusters", "Sec. 4.6: 16 calendar-year clusters", "count", "16", "I1")
R("I_holm_six", "Sec. 4.6: six comparisons per metric, Holm-adjusted", "count", "6", "I1")

# ---------------------------------------------------------------- 5.1 collapse
R("C_raw", "Sec. 5.1: raw return 22.4%", "value", "22.4", "K1")
R("C_scaled", "Sec. 5.1: rescaled 23.0%", "value", "23.0", "K1")
R("C_scaled_diff", "Sec. 5.1: difference +0.6 pp", "value", "0.6", "K1")
R("C_scaled_holm", "Sec. 5.1: Holm p = 0.81", "value", "0.81", "K1")
R("C_mom", "Sec. 5.1: momentum bonus 0.7%", "value", "0.7", "K1")
R("C_shaped", "Sec. 5.1: momentum-shaped 2.3%", "value", "2.3", "K1")
R("C_shaped_diff", "Sec. 5.1: difference from raw -20.1 pp", "value", "-20.1", "K1")
R("C_shaped_lo", "Sec. 5.1: 95% CI -26.0", "value", "-26.0", "K1")
R("C_shaped_hi", "Sec. 5.1: 95% CI -14.6", "value", "-14.6", "K1")
R("C_shaped_holm", "Sec. 5.1: Holm p < 0.001", "text", "p_holm < 0.001", "K1")
R("C_dd", "Sec. 5.1: drawdown penalty 41.1%", "value", "41.1", "K1")
R("C_pbrs", "Sec. 5.1: potential-based 18.4%", "value", "18.4", "K1")
R("C_every_market", "Sec. 5.1: reduction holds in every market and both sub-periods; 0050.TW interval includes zero",
  "text", "8 subsample means < 0; CI below zero except 0050.TW", "X1")

# ---------------------------------------------------------------- 5.2 collapse a learning failure?
R("L_down_rate", "Sec. 5.2: 16.2% in years with negative market return", "value", "16.2", "K2")
R("L_up_rate", "Sec. 5.2: 24.8% in the other years", "value", "24.8", "K2")
R("L_n_down", "Sec. 5.2: 24 asset-years with negative market return", "count", "24", "K2")
R("L_n_up", "Sec. 5.2: the other 63", "count", "63", "K2")
R("L_mkt_rho", "Sec. 5.2: rho with test-year market return 0.12", "value", "0.12", "K2")
R("L_mkt_p", "Sec. 5.2: p = 0.26", "value", "0.26", "K2")
R("L_tr_ret_rho", "Sec. 5.2: training-window annualized return rho 0.17", "value", "0.17", "K2")
R("L_tr_ret_p", "Sec. 5.2: p = 0.11", "value", "0.11", "K2")
R("L_tr_vol_rho", "Sec. 5.2: volatility rho -0.01", "value", "-0.01", "K2")
R("L_tr_vol_p", "Sec. 5.2: p = 0.96", "value", "0.96", "K2")
R("L_tr_sh_rho", "Sec. 5.2: Sharpe rho 0.13", "value", "0.13", "K2")
R("L_tr_sh_p", "Sec. 5.2: p = 0.23", "value", "0.23", "K2")
R("L_tr_ac_rho", "Sec. 5.2: rank corr. of M10 and next-day return, rho 0.12", "value", "0.12", "K2")
R("L_tr_ac_p", "Sec. 5.2: p = 0.26", "value", "0.26", "K2")
R("L_tr_mom_rho", "Sec. 5.2: momentum rule's training return rho 0.23", "value", "0.23", "K2")
R("L_tr_mom_p", "Sec. 5.2: p = 0.032", "value", "0.032", "K2")
R("L_n_tests", "Sec. 5.2: unadjusted for the five tests", "count", "5", "K2")
R("L_mixed", "Sec. 5.2: in 50 of the 87 asset-years some agents collapse and others trade", "count", "50", "K2")
R("L_all10", "Sec. 5.2: all ten collapse in only one", "count", "1", "K2")
R("L_cost0_raw", "Sec. 5.2: kappa = 0, raw collapse 21.0%", "value", "21.0", "K2")
R("L_cost0_base", "Sec. 5.2: against 22.4% with costs", "value", "22.4", "K2")
R("L_cost0_diff", "Sec. 5.2: difference -1.4", "value", "-1.4", "K2")
R("L_cost0_lo", "Sec. 5.2: CI -5.5", "value", "-5.5", "K2")
R("L_cost0_hi", "Sec. 5.2: CI 2.6", "value", "2.6", "K2")
R("L_g99_raw", "Sec. 5.2: gamma = 0.99, rate 23.0%", "value", "23.0", "K2")
R("L_long_raw", "Sec. 5.2: four times the steps, 14.1%", "value", "14.1", "K2")
R("L_long_diff", "Sec. 5.2: difference -8.3", "value", "-8.3", "K2")
R("L_long_lo", "Sec. 5.2: CI -13.7", "value", "-13.7", "K2")
R("L_long_hi", "Sec. 5.2: CI -2.9", "value", "-2.9", "K2")
R("L_long_p", "Sec. 5.2: Wilcoxon p = 0.002", "value", "0.002", "K2")
R("L_long_scaled_same", "Sec. 5.2: the scale control falls by the same amount", "text", "|diff SCALED - diff RAW| < 1 pp", "K2")
R("L_long_shaped", "Sec. 5.2: under momentum shaping 1.7% collapse", "value", "1.7", "K2")

# ---------------------------------------------------------------- Table 2 (summary)
T1 = {  # reward: (ret, lo, hi, sharpe, lo, hi, mdd, lo, hi, coll, lo, hi, exposure, agree)
    "RAW": ("1.61", "0.74", "2.47", "-0.25", "-0.42", "-0.09", "-4.85", "-5.82", "-4.02", "22.4", "16.8", "28.7", "31.4", "42.0"),
    "SCALED": ("1.72", "0.82", "2.60", "-0.26", "-0.44", "-0.08", "-4.88", "-5.86", "-3.95", "23.0", "17.1", "29.2", "31.9", "40.9"),
    "DD": ("2.04", "1.18", "2.92", "0.00", "-0.12", "0.12", "-4.09", "-4.86", "-3.39", "41.1", "35.6", "46.6", "34.5", "46.8"),
    "DSR": ("2.55", "1.58", "3.61", "0.10", "-0.02", "0.24", "-4.27", "-5.06", "-3.54", "37.4", "33.0", "42.0", "33.1", "43.1"),
    "PBRS": ("1.66", "0.78", "2.56", "-0.29", "-0.46", "-0.12", "-5.12", "-5.95", "-4.31", "18.4", "13.6", "23.7", "36.2", "50.0"),
    "SHAPED": ("0.33", "-0.89", "1.47", "-0.32", "-0.50", "-0.14", "-6.17", "-6.94", "-5.45", "2.3", "0.6", "4.6", "45.7", "76.6"),
    "MOM": ("0.12", "-1.10", "1.33", "-0.36", "-0.55", "-0.17", "-6.30", "-7.14", "-5.53", "0.7", "0.1", "1.5", "44.7", "77.9"),
}
COLS = ["ret", "ret_lo", "ret_hi", "sh", "sh_lo", "sh_hi", "mdd", "mdd_lo", "mdd_hi", "coll", "coll_lo", "coll_hi",
        "expo", "agree"]
for rw, vals in T1.items():
    for c, v in zip(COLS, vals):
        R(f"T2_{rw}_{c}", f"Table 2, {rw}, {c}", "value", v, "I1", "percent" if c[:2] in ("re", "md", "co", "ex", "ag") else "")
for b, (m, lo, hi) in {"bh50": ("5.04", "3.14", "7.03"), "bh100": ("10.08", "6.33", "13.88"),
                       "mom50": ("0.16", "-1.36", "1.67"), "mom100": ("0.51", "-2.38", "3.35")}.items():
    R(f"T2_{b}", f"Table 2, benchmarks, {b}", "value", m, "M1")
    R(f"T2_{b}_lo", f"Table 2, benchmarks, {b} CI low", "value", lo, "I1")
    R(f"T2_{b}_hi", f"Table 2, benchmarks, {b} CI high", "value", hi, "I1")

# ---------------------------------------------------------------- 5.3 performance
R("P_ret_diff", "Sec. 5.3: SHAPED total return 1.28 pp lower", "value", "-1.28", "K3")
R("P_ret_lo", "Sec. 5.3: asset-year CI -2.58", "value", "-2.58", "K3")
R("P_ret_hi", "Sec. 5.3: asset-year CI -0.05", "value", "-0.05", "K3")
R("P_ret_holm", "Sec. 5.3: Holm p = 0.26", "value", "0.26", "K3")
R("P_ret_ylo", "Sec. 5.3: calendar-year CI -2.88", "value", "-2.88", "K3")
R("P_ret_yhi", "Sec. 5.3: calendar-year CI 0.18", "value", "0.18", "K3")
R("P_sh_diff", "Sec. 5.3: Sharpe -0.07", "value", "-0.07", "K3")
R("P_sh_lo", "Sec. 5.3: Sharpe CI -0.28", "value", "-0.28", "K3")
R("P_sh_hi", "Sec. 5.3: Sharpe CI 0.14", "value", "0.14", "K3")
R("P_dd_diff", "Sec. 5.3: maximum drawdown 1.31 points deeper", "value", "-1.31", "K3")
R("P_dd_holm", "Sec. 5.3: Holm p < 0.001", "text", "p_holm < 0.001", "K3")
R("P_dd_yearp", "Sec. 5.3: Wilcoxon on the 16 calendar-year means p = 0.009", "value", "0.009", "K3")
R("P_dd_ylo", "Sec. 5.3: year-clustered interval -2.40", "value", "-2.40", "K3")
R("P_dd_yhi", "Sec. 5.3: year-clustered interval 0.08", "value", "0.08", "K3")
R("P_mom_same", "Sec. 5.3: the momentum bonus alone behaves the same way", "text",
  "MOM-RAW: return and Sharpe Holm p>=0.05, maxDD negative Holm p<0.05", "K3")
R("P_scaled_pbrs_null", "Sec. 5.3: scale control and PBRS indistinguishable from raw on every metric", "text",
  "Holm p >= 0.05 for return, Sharpe, maxDD", "K3")
R("P_no_bh50", "Sec. 5.3: no specification reaches the 50% buy-and-hold", "text", "all reward means < bh50", "K3")
R("P_dsr_sh", "Sec. 5.3: DSR Sharpe +0.35", "value", "0.35", "K3")
R("P_dd_sh", "Sec. 5.3: DD Sharpe +0.25", "value", "0.25", "K3")
R("P_dsr_sh_holm", "Sec. 5.3: DSR Holm p < 0.001", "text", "p_holm < 0.001", "K3")
R("P_dd_sh_holm", "Sec. 5.3: DD Holm p = 0.03", "value", "0.03", "K3")
R("P_dsr_ret", "Sec. 5.3: DSR total return +0.95 pp", "value", "0.95", "K3")
R("P_dsr_ret_lo", "Sec. 5.3: CI 0.24", "value", "0.24", "K3")
R("P_dsr_ret_hi", "Sec. 5.3: CI 1.64", "value", "1.64", "K3")
R("P_dsr_ret_holm", "Sec. 5.3: Holm p = 0.016", "value", "0.016", "K3")
R("P_trading_neg_sharpe", "Sec. 5.3: trading agents average a negative Sharpe at 2% rf", "sign", "-", "K3")
R("P_trading_pos_sharpe0", "Sec. 5.3: with zero rf trading agents average a positive Sharpe", "sign", "+", "K3")
R("P_rf0_dd", "Sec. 5.3: zero rf: DD Sharpe advantage +0.02", "value", "0.02", "K3")
R("P_rf0_dd_p", "Sec. 5.3: p = 0.95", "value", "0.95", "K3")
R("P_rf0_dsr", "Sec. 5.3: zero rf: DSR +0.14", "value", "0.14", "K3")
R("P_rf0_dsr_holm", "Sec. 5.3: Holm p = 0.044", "value", "0.044", "K3")
R("P_tr_dsr", "Sec. 5.3: trading agents, DSR Sharpe gain 0.57", "value", "0.57", "K3")
R("P_tr_dsr_lo", "Sec. 5.3: CI 0.36", "value", "0.36", "K3")
R("P_tr_dsr_hi", "Sec. 5.3: CI 0.79", "value", "0.79", "K3")
R("P_tr_dd", "Sec. 5.3: trading agents, DD Sharpe gain 0.44", "value", "0.44", "K3")
R("P_tr_dd_lo", "Sec. 5.3: CI 0.19", "value", "0.19", "K3")
R("P_tr_dd_hi", "Sec. 5.3: CI 0.71", "value", "0.71", "K3")
R("P_tr_shaped", "Sec. 5.3: trading SHAPED agents earn 1.5 pp less", "value", "-1.5", "K3")
R("P_tr_shaped_lo", "Sec. 5.3: CI -2.9", "value", "-2.9", "K3")
R("P_tr_shaped_hi", "Sec. 5.3: CI -0.2", "value", "-0.2", "K3")

# ---------------------------------------------------------------- 5.4 mechanism
R("K_expo_shaped", "Sec. 5.4: SHAPED in the asset on 45.7% of days", "value", "45.7", "K4")
R("K_expo_raw", "Sec. 5.4: RAW 31.4%", "value", "31.4", "K4")
R("K_agree_shaped", "Sec. 5.4: agreement 76.6%", "value", "76.6", "K4")
R("K_agree_raw", "Sec. 5.4: against 42.0%", "value", "42.0", "K4")
R("K_rho", "Sec. 5.4: Spearman rho = 0.87", "value", "0.87", "K4")
R("K_rho_p", "Sec. 5.4: p < 1e-27", "text", "p < 1e-27", "K4")
R("K_rho_raw", "Sec. 5.4: raw-return agents rho = 0.22", "value", "0.22", "K4")
R("K_slope", "Sec. 5.4: slope 0.68", "value", "0.68", "K4")
R("K_slope_lo", "Sec. 5.4: CI 0.60 (calendar years)", "value", "0.60", "K4")
R("K_slope_hi", "Sec. 5.4: CI 0.75", "value", "0.75", "K4")
R("K_icpt", "Sec. 5.4: intercept 0.22 pp", "value", "0.22", "K4")
R("K_icpt_lo", "Sec. 5.4: CI -0.18", "value", "-0.18", "K4")
R("K_icpt_hi", "Sec. 5.4: CI 0.73", "value", "0.73", "K4")
R("K_r2", "Sec. 5.4: R^2 0.79", "value", "0.79", "K4")
R("K_raw_slope", "Sec. 5.4: raw slope 0.07", "value", "0.07", "K4")
R("K_raw_r2", "Sec. 5.4: raw R^2 0.02", "value", "0.02", "K4")
R("K_adv_slope", "Sec. 5.4: advantage on rule's excess return, slope 0.31", "value", "0.31", "K4")
R("K_adv_lo", "Sec. 5.4: 95% CI 0.06", "value", "0.06", "K4")
R("K_adv_hi", "Sec. 5.4: 95% CI 0.57", "value", "0.57", "K4")
R("K_adv_rho", "Sec. 5.4: Spearman rho = 0.27", "value", "0.27", "K4")
R("K_adv_p", "Sec. 5.4: p = 0.012", "value", "0.012", "K4")
R("K_sd_shaped", "Sec. 5.4: within-cell SD 2.88 under shaping", "value", "2.88", "K4")
R("K_sd_raw", "Sec. 5.4: 3.38 under raw return", "value", "3.38", "K4")
R("K_sd_p", "Sec. 5.4: Wilcoxon p = 0.012", "value", "0.012", "K4")
R("K_rule", "Sec. 5.4: the rule earns 0.16% a year at 50% exposure", "value", "0.16", "K4")
R("K_pbrs_agree", "Sec. 5.4: PBRS agree on 50.0% of days", "value", "50.0", "K4")
R("K_pbrs_slope", "Sec. 5.4: PBRS slope 0.26", "value", "0.26", "K4")

# ---------------------------------------------------------------- 5.5 subsamples
R("X_eza", "Sec. 5.5: South Africa -7.5", "value", "-7.5", "X1")
R("X_ewj", "Sec. 5.5: Japan -2.0", "value", "-2.0", "X1")
R("X_us_au_gld", "Sec. 5.5: US, Australia, gold indistinguishable from zero", "text", "CIs include zero", "X1")
R("X_p1", "Sec. 5.5: 2010-2018 -3.1", "value", "-3.1", "X1")
R("X_p2_zero", "Sec. 5.5: 2019-2025 indistinguishable from zero", "text", "CI includes zero", "X1")
R("X_tw", "Sec. 5.5: 0050.TW +4.9", "value", "4.9", "X1")
R("X_tw_lo", "Sec. 5.5: CI 0.9", "value", "0.9", "X1")
R("X_tw_hi", "Sec. 5.5: CI 9.5", "value", "9.5", "X1")
R("X_tw_n", "Sec. 5.5: seven asset-years", "count", "7", "X1")
R("X_n_sub", "Sec. 5.5: eight subsamples", "count", "8", "X1")

# ---------------------------------------------------------------- Table 3 durations
T3 = {"RAW": ("48.4", "67.3", "112.4", "144.5"), "SCALED": ("49.3", "68.2", "110.5", "142.1"),
      "DD": ("31.6", "53.9", "79.0", "132.3"), "DSR": ("30.9", "53.7", "84.5", "136.6"),
      "PBRS": ("50.8", "64.5", "123.1", "151.3"), "SHAPED": ("53.7", "54.9", "157.7", "161.7"),
      "MOM": ("56.7", "57.1", "161.2", "162.4")}
for rw, vals in T3.items():
    for c, v in zip(["avg_all", "avg_trading", "max_all", "max_trading"], vals):
        R(f"T3_{rw}_{c}", f"Table 3, {rw}, {c}", "value", v, "X2")
R("Du_text", "Sec. 5.6: trading SHAPED shorter average (54.9 vs 67.3) but longer maximum (161.7 vs 144.5)", "text",
  "as stated", "X2")

# ---------------------------------------------------------------- 5.7 robustness, Table 4
T4 = {"baseline": ("22.4", "23.0", "2.3", "-1.28", "-2.58", "-0.05", "-1.31", "-2.17", "-0.46"),
      "cost0": ("21.0", "18.4", "0.9", "-0.61", "-1.95", "0.74", "-1.25", "-2.09", "-0.37"),
      "long": ("14.1", "14.9", "1.7", "-1.07", "-2.39", "0.18", "-0.98", "-1.87", "-0.07"),
      "lr1e4": ("23.0", "30.7", "2.0", "-2.01", "-3.63", "-0.46", "-1.40", "-2.37", "-0.40"),
      "gamma99": ("23.0", "20.4", "2.3", "-1.06", "-2.55", "0.37", "-1.32", "-2.24", "-0.34")}
for v, vals in T4.items():
    for c, x in zip(["coll_raw", "coll_scaled", "coll_shaped", "ret", "ret_lo", "ret_hi", "mdd", "mdd_lo", "mdd_hi"], vals):
        R(f"T4_{v}_{c}", f"Table 4, {v}, {c}", "value", x, "X3")
R("Rb_agents_variant", "Sec. 5.7: 1,044 agents per variant", "count", "1044", "X3")
R("Rb_agents_total", "Sec. 5.7: 4,176 in total", "count", "4176", "X3")
R("Rb_minutes", "Sec. 5.7: 103 minutes", "count", "103", "X3")
R("Rb_peak", "Sec. 5.7: peak memory 1,573 MiB", "count", "1573", "X3")
R("Rb_cut_range", "Sec. 5.7: shaping cuts collapse by 12 to 21 pp", "text", "SHAPED-RAW collapse in [-21.5, -11.5]", "X3")
R("Rb_cut_p", "Sec. 5.7: Wilcoxon p < 0.001 in each variant", "text", "all p < 0.001", "X3")
R("Rb_ret_never_pos", "Sec. 5.7: total-return difference never positive, -0.61 to -2.01", "text", "all means < 0", "X3")
R("Rb_dd_range", "Sec. 5.7: maxDD deeper in every variant by 0.98-1.40, every interval excludes zero", "text",
  "all CIs below zero", "X3")
R("Rb_agree_shaped", "Sec. 5.7: shaped agree 74%-77% in every variant", "text", "all in [73.5, 77.5)", "X3")
R("Rb_agree_raw", "Sec. 5.7: raw agree 41%-43%", "text", "all in [40.5, 43.5)", "X3")
R("Rb_cost_least", "Sec. 5.7: shaping costs least when trading is free", "text", "cost0 has the largest return diff", "X3")
R("Rb_scaled_three", "Sec. 5.7: under three of the four variants the scale control behaves like raw return", "text",
  "3 variants with no SCALED-RAW difference (CI includes zero) on all four metrics", "X3")
R("Rb_lr_coll_scaled", "Sec. 5.7: lr 1e-4, SCALED collapse 30.7%", "value", "30.7", "X3")
R("Rb_lr_coll_raw", "Sec. 5.7: against 23.0%", "value", "23.0", "X3")
R("Rb_lr_coll_diff", "Sec. 5.7: difference +7.8", "value", "7.8", "X3")
R("Rb_lr_coll_lo", "Sec. 5.7: CI 2.3", "value", "2.3", "X3")
R("Rb_lr_coll_hi", "Sec. 5.7: CI 13.5", "value", "13.5", "X3")
R("Rb_lr_ret", "Sec. 5.7: total return +0.83", "value", "0.83", "X3")
R("Rb_lr_ret_lo", "Sec. 5.7: CI 0.22", "value", "0.22", "X3")
R("Rb_lr_ret_hi", "Sec. 5.7: CI 1.45", "value", "1.45", "X3")
R("Rb_lr_sh", "Sec. 5.7: Sharpe +0.44", "value", "0.44", "X3")
R("Rb_lr_sh_lo", "Sec. 5.7: CI 0.23", "value", "0.23", "X3")
R("Rb_lr_sh_hi", "Sec. 5.7: CI 0.67", "value", "0.67", "X3")
R("Rb_16", "Sec. 5.7: one of 16 scale-control comparisons", "count", "16", "X3")
R("Rb_shaped_vs_scale", "Sec. 5.7: shaping's effect on collapse does not depend on scale in any of five settings", "text",
  "SHAPED-SCALED collapse CI below zero in all five", "X3")
R("Rb_year_cluster", "Sec. 5.7: year resampling changes no conclusion about collapse or mechanism", "text",
  "year-cluster CIs exclude zero for SHAPED/MOM collapse and the shaped slope", "X3")
R("Rb_rf0", "Sec. 5.7: zero rf removes DD advantage but not DSR's", "text", "DD p>0.05, DSR Holm p<0.05", "K3")

# ---------------------------------------------------------------- discussion / conclusion / captions
R("Dc_fifth", "Sec. 6: affects more than a fifth of raw-return agents", "text", "RAW collapse > 20%", "K1")
R("Dc_diag", "Sec. 6: 77% and slope 0.68 with intercept indistinguishable from zero", "text",
  "agree rounds to 77, slope to 0.68, intercept CI includes zero", "K4")
R("Dc_scale_baseline", "Sec. 6: at baseline the scale control behaves exactly like raw return", "text",
  "SCALED-RAW Holm p >= 0.05 on all four metrics", "K3")
R("Dc_870", "Sec. 6: 870 agent-runs", "count", "870", "I1")
R("Cn_agents", "Sec. 7: 6,090 agents", "count", "6090", "Q1")
R("Cn_raw", "Sec. 7: 22.4%", "value", "22.4", "K1")
R("Cn_shaped", "Sec. 7: 2.3%", "value", "2.3", "K1")
R("Fg2_caption", "Fig. 2 caption: 6,090 agents, 87 asset-years", "text", "as stated", "K1")
R("Fg4_caption", "Fig. 4 caption: mean of ten agents per asset-year", "count", "10", "K4")

if __name__ == "__main__":
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids)), "duplicate ids"
    out = Path(__file__).with_name("findings.csv")
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ROWS[0]))
        w.writeheader()
        w.writerows(ROWS)
    print(f"{out.name}: {len(ROWS)} findings")
