# -*- coding: utf-8 -*-
"""Unit 13 [X1] Subsamples; Unit 14 [X2] Drawdown duration; Unit 15 [X3] Robustness to hyperparameters."""
from parts._helpers import bi, code, unit

F_DUR = r"$\ell_k$"

CELLS = [
    unit(13, "X1", "子樣本與單一窗口", "Subsamples and the single-window view", "`analyze.py` (Table 3 of the script)",
         "Bailey et al. (2014) on backtest overfitting", "I1", "I1"),
    bi(
        "## 原理\n\n"
        "I1 的推論把 87 個資產-年度合在一起。合併可能掩蓋異質性：某個市場或某段期間塑形確實有用，被其他市場抵銷。"
        "反過來，只看單一市場或單一窗口，可能看到合併後不存在的效果。原始研究正是只用了 0050.TW 的一個窗口。\n\n"
        "## 公式\n\n"
        "子樣本 $G$ 的平均差 $\\bar d_G = \\frac{1}{\\lvert G \\rvert} \\sum_{f \\in G} d_f$，區間為 $G$ 內資產-年度拔靴 2,000 次。"
        "子樣本有 8 個：6 個市場與兩個子期間（2010–2018、2019–2025）。\n\n"
        "## 演算法\n\n"
        "取 I1 重播 `analyze.py` 子樣本表的結果（該表的拔靴在表 2 之後、用同一個亂數流）。\n\n"
        "## 程式設計邏輯\n\n"
        "0050.TW 只有 7 個資產-年度，區間會很寬；在 8 個子樣本中找到一個顯著的結果，本身就接近多重比較下的預期。"
        "下一格把 8 個區間畫在一起。",
        "## Principle\n\n"
        "I1's inference pools the 87 asset-years. Pooling can hide heterogeneity: shaping might help in one "
        "market or period and be offset elsewhere. Conversely, a single market or window can show an effect that "
        "does not exist in the pool. The original study used exactly one 0050.TW window.\n\n"
        "## Formulas\n\n"
        "The mean difference in subsample $G$ is $\\bar d_G = \\frac{1}{\\lvert G \\rvert} \\sum_{f \\in G} d_f$, with an "
        "interval from 2,000 asset-year bootstrap draws within $G$. There are 8 subsamples: 6 markets and two "
        "sub-periods (2010-2018, 2019-2025).\n\n"
        "## Algorithm\n\n"
        "Take the I1 replay of the subsample table of `analyze.py` (its bootstrap runs after Table 2 on the same "
        "random stream).\n\n"
        "## Program logic\n\n"
        "0050.TW has only 7 asset-years, so its interval is wide; one significant result among eight subsamples is "
        "close to what multiple comparisons alone would produce. The next cell plots the eight intervals together."
    ),
    code(
        r'''
        sr = t3[(t3["mode"] == "SHAPED") & (t3.metric == "total_return")].set_index("group")
        print(sr[["n", "mean", "lo", "hi"]].round(2))
        subs = sr.drop(index="All")
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ypos_ = np.arange(len(subs))[::-1]
        ax.errorbar(subs["mean"], ypos_, xerr=[subs["mean"] - subs.lo, subs.hi - subs["mean"]], fmt="o", color="k", capsize=3)
        ax.axvline(0, color="0.5", lw=0.8)
        ax.set_yticks(ypos_); ax.set_yticklabels([f"{g} (n={n})" for g, n in zip(subs.index, subs.n)])
        ax.set_xlabel("SHAPED minus RAW, total return (pp), 95% CI")
        ax.set_title("Subsamples")
        plt.tight_layout(); plt.show()
        '''
    ),
    code(
        r'''
        reg.check("X_eza", subs.loc["EZA", "mean"]); reg.check("X_ewj", subs.loc["EWJ", "mean"])
        reg.check_text("X_us_au_gld", all(subs.loc[g, "lo"] <= 0 <= subs.loc[g, "hi"] for g in ("SPY", "EWA", "GLD")))
        reg.check("X_p1", subs.loc["2010-2018", "mean"])
        reg.check_text("X_p2_zero", subs.loc["2019-2025", "lo"] <= 0 <= subs.loc["2019-2025", "hi"],
                       detail=f"[{subs.loc['2019-2025', 'lo']:.2f}, {subs.loc['2019-2025', 'hi']:.2f}]")
        tw = subs.loc["0050.TW"]
        for fid in ("X_tw", "I_tw_gain"):
            reg.check(fid, tw["mean"])
        reg.check("X_tw_lo", tw.lo); reg.check("X_tw_hi", tw.hi)
        reg.check_count("X_tw_n", tw.n); reg.check_count("X_n_sub", len(subs))
        pos = subs.index[subs.lo > 0].tolist()
        reg.check_text("I_only_one", pos == ["0050.TW"], detail=f"subsamples with CI above zero: {pos}")
        reg.check_text("I_others_neg_or_zero", not (subs.drop(index="0050.TW").lo > 0).any())
        reg.check_text("A_single_window", tw.lo > 0, detail=f"0050.TW [{tw.lo:.1f}, {tw.hi:.1f}]")
        '''
    ),
    # ------------------------------------------------------------------ X2
    unit(14, "X2", "回撤持續期間", "Drawdown duration", "`analyze.py` (Table 4 of the script), `calculate_drawdown_durations`",
         "Magdon-Ismail and Atiya (2004)", "I1", "I1"),
    bi(
        "## 原理\n\n"
        "最大回撤只量深度，不量時間。投資人同樣在意要等多久才回到前高。崩潰的代理人沒有回撤，"
        "所以若把它們與有交易的代理人一起平均，崩潰率高的獎勵函數會看起來回撤期間較短。"
        "稿件因此同時報告全部代理人與只看有交易代理人的平均。\n\n"
        "## 公式\n\n"
        f"一段回撤期間 {F_DUR} 是累積淨值低於先前最高點的連續天數；每個代理人取平均 $\\bar\\ell$ 與最大 $\\max_k \\ell_k$，"
        "測試年度結束時仍未回到前高的那一段也計入。\n\n"
        "## 演算法\n\n"
        "全部代理人：先在資產-年度內平均、再跨資產-年度平均。只看有交易的：只在沒有崩潰的種子之間平均、"
        "再跨有交易代理人的資產-年度平均。\n\n"
        "## 程式設計邏輯\n\n"
        "持續期間由 M1 重播時呼叫原始筆記本的 `calculate_metrics` 算出，這裡只做彙總。",
        "## Principle\n\n"
        "Maximum drawdown measures depth, not time. Investors also care how long it takes to regain the previous "
        "peak. Collapsed agents have no drawdowns, so averaging them with trading agents makes rewards with high "
        "collapse rates look as if their drawdowns were short. The manuscript therefore reports both the mean over "
        "all agents and the mean over trading agents.\n\n"
        "## Formulas\n\n"
        f"A drawdown spell {F_DUR} is a run of consecutive days with cumulative value below its earlier peak; each "
        "agent gets the mean $\\bar\\ell$ and the maximum $\\max_k \\ell_k$, and a spell still open at the end "
        "of the test year counts.\n\n"
        "## Algorithm\n\n"
        "All agents: average within each asset-year, then across asset-years. Trading agents: average only over "
        "seeds that did not collapse, then across the asset-years that have one.\n\n"
        "## Program logic\n\n"
        "Durations were computed during the M1 replay by the original notebook's `calculate_metrics`; this unit "
        "only aggregates."
    ),
    code(
        r'''
        traded = ag[ag.collapsed == 0].groupby(["fold", "mode"])[["avg_drawdown_duration", "max_drawdown_duration"]].mean().reset_index()
        dur = pd.DataFrame({SHORT[m]: dict(avg_all=wide["avg_drawdown_duration"][m].mean(),
                                            avg_trading=traded[traded["mode"] == m].avg_drawdown_duration.mean(),
                                            max_all=wide["max_drawdown_duration"][m].mean(),
                                            max_trading=traded[traded["mode"] == m].max_drawdown_duration.mean())
                            for m in MODES}).T
        print(dur.round(1))
        for rw, r_ in dur.iterrows():
            for c in dur.columns:
                reg.check(f"T3_{rw}_{c}", r_[c])
        du = dur.round(1)
        reg.check_text("Du_text", du.loc["SHAPED", "avg_trading"] < du.loc["RAW", "avg_trading"]
                       and du.loc["SHAPED", "max_trading"] > du.loc["RAW", "max_trading"]
                       and (du.loc["SHAPED", "avg_trading"], du.loc["RAW", "avg_trading"], du.loc["SHAPED", "max_trading"],
                            du.loc["RAW", "max_trading"]) == (54.9, 67.0, 161.6, 144.4))
        '''
    ),
    # ------------------------------------------------------------------ X3
    unit(15, "X3", "超參數穩健性", "Robustness to hyperparameters", "`robustness.py`, `robustness_analyze.py`",
         "Henderson et al. (2018)", "I1、K2", "I1, K2"),
    bi(
        "## 原理\n\n"
        "I1 之後的結論都來自同一組超參數。K2 已經用穩健性實驗回答崩潰的問題；這裡用同樣的四個變體回答績效的問題："
        "換一組合理的超參數，「塑形減少崩潰、但不提高報酬、加深回撤」是否仍成立？"
        "以及尺度對照組 SCALED 是否在每個設定下都與 RAW 無異。\n\n"
        "## 公式\n\n"
        "每個變體內的配對差 $d^{v}_f = \\bar x^{v}_{f,\\mathrm{SHAPED}} - \\bar x^{v}_{f,\\mathrm{RAW}}$，"
        "區間為資產-年度拔靴、檢定為 Wilcoxon（scipy 預設零處理）。\n\n"
        "## 演算法\n\n"
        "取 K2 重播的 `robustness_analyze.py` 亂數流前兩段：摘要表與各變體內的配對差。"
        "訓練耗時與記憶體由 `results_robustness/robustness.log` 讀出。\n\n"
        "## 程式設計邏輯\n\n"
        "稿件表 4 的主實驗那一列，兩個區間都取自圖 3（`analyze.py` 的亂數流），表註寫明了這一點；"
        "`robustness_analyze.py` 對同一比較另做的拔靴區間略有不同，下一格一併印出供對照。",
        "## Principle\n\n"
        "Every conclusion since I1 rests on one set of hyperparameters. K2 has already used the robustness "
        "experiment for collapse; here the same four variants answer the performance question: under another "
        "reasonable set of hyperparameters, does \"shaping reduces collapse but raises no return and deepens "
        "drawdowns\" still hold? And does the scale control SCALED behave like RAW in every setting?\n\n"
        "## Formulas\n\n"
        "Within each variant, the paired difference "
        "$d^{v}_f = \\bar x^{v}_{f,\\mathrm{SHAPED}} - \\bar x^{v}_{f,\\mathrm{RAW}}$, with an asset-year "
        "bootstrap interval and a Wilcoxon test (scipy's default zero handling).\n\n"
        "## Algorithm\n\n"
        "Take the first two blocks of the `robustness_analyze.py` stream that K2 replayed: the summary table and "
        "the paired differences within each variant. Run time and memory come from "
        "`results_robustness/robustness.log`.\n\n"
        "## Program logic\n\n"
        "In the main-experiment row of manuscript Table 4 both intervals are those of Fig. 3 (the `analyze.py` "
        "stream), as the table note says; the bootstrap that `robustness_analyze.py` runs for the same comparison "
        "gives slightly different intervals, which the next cell prints for comparison."
    ),
    code(
        r'''
        rblog = (EXP / "results_robustness" / "robustness.log").read_text(encoding="utf-8")
        rb_runs = [(v, float(m_), int(p_)) for v, m_, p_ in re.findall(r"(\w+) \S+?(\d+\.\d+) \S+ VRAM (\d+) MiB", rblog)]
        print("variant runs (minutes, peak MiB):", rb_runs)
        per_var = ag_rb.groupby("variant").size()
        reg.check_count("Rb_agents_variant", per_var.min() if per_var.min() == per_var.max() else -1)
        reg.check_count("Rb_agents_total", len(ag_rb))
        stamps = pd.to_datetime(["2026-" + s for s in re.findall(r"^\[(\d\d-\d\d \d\d:\d\d:\d\d)\]", rblog, re.M)])
        wall = (stamps.max() - stamps.min()).total_seconds() / 60
        print(f"sum of the four logged run times {sum(m_ for _, m_, _ in rb_runs):.1f} min; "
              f"wall clock from the first to the last log line {wall:.1f} min")
        reg.check("Rb_minutes", sum(m_ for _, m_, _ in rb_runs))
        reg.check_count("Rb_peak", max(p_ for _, _, p_ in rb_runs))

        tab4 = pd.DataFrame({v: {"coll_raw": rb_summ.loc[(v, "RAW"), "collapse"], "coll_scaled": rb_summ.loc[(v, "SCALED"), "collapse"],
                                 "coll_shaped": rb_summ.loc[(v, "SHAPED"), "collapse"],
                                 "ret": rb_pair.loc[(v, "SHAPED-RAW", "total_return"), "mean"],
                                 "ret_lo": rb_pair.loc[(v, "SHAPED-RAW", "total_return"), "lo"],
                                 "ret_hi": rb_pair.loc[(v, "SHAPED-RAW", "total_return"), "hi"],
                                 "mdd": rb_pair.loc[(v, "SHAPED-RAW", "max_drawdown"), "mean"],
                                 "mdd_lo": rb_pair.loc[(v, "SHAPED-RAW", "max_drawdown"), "lo"],
                                 "mdd_hi": rb_pair.loc[(v, "SHAPED-RAW", "max_drawdown"), "hi"]} for v in VAR5}).T
        print(tab4.round(2))
        # the baseline row takes its intervals from Fig. 3 (the analyze.py stream), as the caption of Table 4 says
        fig3 = {"ret_lo": sh_ret.lo * 100, "ret_hi": sh_ret.hi * 100, "mdd_lo": sh_dd.lo * 100, "mdd_hi": sh_dd.hi * 100}
        for v in VAR5:
            for c in tab4.columns:
                if v == "baseline" and c in fig3:
                    reg.check(f"T4_{v}_{c}", fig3[c])
                else:
                    reg.check(f"T4_{v}_{c}", tab4.loc[v, c])
        '''
    ),
    code(
        r'''
        P_ = lambda v, comp, k: rb_pair.loc[(v, comp, k)]
        cut = [P_(v, "SHAPED-RAW", "collapsed")["mean"] for v in VARIANTS]
        reg.check_text("Rb_cut_range", all(-21.5 <= c <= -11.5 for c in cut), detail=", ".join(f"{c:.1f}" for c in cut))
        reg.check_text("Rb_cut_p", all(P_(v, "SHAPED-RAW", "collapsed").p < 0.001 for v in VARIANTS))
        rets = {v: P_(v, "SHAPED-RAW", "total_return")["mean"] for v in VARIANTS}
        # "never positive, ranging from -0.62 points without transaction costs to -2.02 with the smaller learning rate"
        reg.check_text("Rb_ret_never_pos", all(r_ < 0 for r_ in rets.values())
                       and max(rets, key=rets.get) == "cost0" and min(rets, key=rets.get) == "lr1e4",
                       detail=", ".join(f"{v} {r_:.2f}" for v, r_ in rets.items()))
        # "deeper in every variant, by between 1.00 and 1.39 points, with every interval excluding zero"
        dds = {v: -P_(v, "SHAPED-RAW", "max_drawdown")["mean"] for v in VARIANTS}
        reg.check_text("Rb_dd_range", all(P_(v, "SHAPED-RAW", "max_drawdown").hi < 0 for v in VARIANTS)
                       and (round(min(dds.values()), 2), round(max(dds.values()), 2)) == (1.00, 1.39),
                       detail=", ".join(f"{v} {d:.2f}" for v, d in dds.items()))
        ag_sh = [rb_summ.loc[(v, "SHAPED"), "agree"] for v in VARIANTS]
        ag_raw = [rb_summ.loc[(v, "RAW"), "agree"] for v in VARIANTS]
        reg.check_text("Rb_agree_shaped", all(73.5 <= a < 77.5 for a in ag_sh), detail=", ".join(f"{a:.1f}" for a in ag_sh))
        reg.check_text("Rb_agree_raw", all(40.5 <= a < 43.5 for a in ag_raw), detail=", ".join(f"{a:.1f}" for a in ag_raw))
        reg.check_text("Rb_cost_least", max(rets, key=rets.get) == "cost0")
        both_ok = all((P_(v, "SHAPED-RAW", "total_return").lo <= 0) and (P_(v, "SHAPED-RAW", "sharpe_ratio").lo <= 0)
                      and P_(v, "SHAPED-RAW", "max_drawdown").hi < 0 for v in VARIANTS)
        reg.check_text("A_four_variants", both_ok); reg.check_text("I_four_changes", both_ok)

        # the scale control in each variant: does any of the four metrics differ from RAW?
        sc_tab = pd.DataFrame({v: {k: f"{P_(v, 'SCALED-RAW', k)['mean']:+.2f} [{P_(v, 'SCALED-RAW', k).lo:+.2f}, "
                                      f"{P_(v, 'SCALED-RAW', k).hi:+.2f}]"
                                   for k in ["collapsed", "total_return", "sharpe_ratio", "max_drawdown"]} for v in VARIANTS}).T
        print("SCALED minus RAW within each variant:\n", sc_tab)
        excl = {v: [k for k in ["collapsed", "total_return", "sharpe_ratio", "max_drawdown"]
                    if not (P_(v, "SCALED-RAW", k).lo <= 0 <= P_(v, "SCALED-RAW", k).hi)] for v in VARIANTS}
        # Sec. 5.7: in three variants collapse, return and Sharpe stay close to RAW (every interval includes zero)
        like_raw = [v for v in VARIANTS if not set(excl[v]) & {"collapsed", "total_return", "sharpe_ratio"}]
        reg.check_text("Rb_scaled_three", sorted(like_raw) == ["cost0", "gamma99", "long"],
                       detail="intervals excluding zero: " + "; ".join(f"{v}: {', '.join(k) or 'none'}" for v, k in excl.items()))
        for v, key in [("cost0", "cost0"), ("gamma99", "g99")]:
            r_ = P_(v, "SCALED-RAW", "max_drawdown")
            reg.check(f"Rb_sc_{key}_dd", r_["mean"]); reg.check(f"Rb_sc_{key}_dd_lo", r_.lo); reg.check(f"Rb_sc_{key}_dd_hi", r_.hi)
        reg.check_count("Rb_sc_five", sum(len(k) for k in excl.values()))
        reg.check_count("Rb_16", sum(1 for v in VARIANTS for _ in ["collapsed", "total_return", "sharpe_ratio", "max_drawdown"]))
        lr = lambda k: P_("lr1e4", "SCALED-RAW", k)
        reg.check("Rb_lr_coll_scaled", rb_summ.loc[("lr1e4", "SCALED"), "collapse"])
        reg.check("Rb_lr_coll_raw", rb_summ.loc[("lr1e4", "RAW"), "collapse"])
        reg.check("Rb_lr_coll_diff", lr("collapsed")["mean"]); reg.check("Rb_lr_coll_lo", lr("collapsed").lo)
        reg.check("Rb_lr_coll_hi", lr("collapsed").hi)
        reg.check("Rb_lr_ret", lr("total_return")["mean"]); reg.check("Rb_lr_ret_lo", lr("total_return").lo)
        reg.check("Rb_lr_ret_hi", lr("total_return").hi)
        reg.check("Rb_lr_sh", lr("sharpe_ratio")["mean"]); reg.check("Rb_lr_sh_lo", lr("sharpe_ratio").lo)
        reg.check("Rb_lr_sh_hi", lr("sharpe_ratio").hi)
        '''
    ),
    bi(
        "最後兩項主張。「塑形對崩潰的效果與尺度無關」需要 SHAPED 減 SCALED 的崩潰率區間：穩健性主程式只算了各自減 RAW，"
        "這個比較由 `expansion/shaped_vs_scaled.py` 計算（五個設定依序各做一次資產-年度拔靴，亂數 `default_rng(20261205)`）。"
        "下一格重播同一條亂數串流，並和它寫出的 `shaped_vs_scaled.csv` 比對。"
        "「以年度重抽不改變結論」則對照 K3 的年度群集結果。",
        "The last two claims. \"Shaping's effect on collapse does not depend on scale\" needs an interval for SHAPED "
        "minus SCALED collapse: the main robustness script computed each minus RAW only, and this comparison is "
        "computed by `expansion/shaped_vs_scaled.py` (one asset-year bootstrap per setting, in order, with "
        "`default_rng(20261205)`). The next cell replays the same random stream and compares it with the "
        "`shaped_vs_scaled.csv` it writes. \"Year resampling changes no conclusion\" is checked against the "
        "year-cluster results of K3."
    ),
    code(
        r'''
        rng_svs = np.random.default_rng(20261205)
        svs = {}
        for v in VAR5:
            w_ = fm_rb[fm_rb.variant == v].pivot(index="fold", columns="mode", values="collapsed")
            d = ((w_["momentum_shaped"] - w_["raw_scaled"]) * 100).values
            b = d[rng_svs.integers(0, len(d), (5000, len(d)))].mean(1)
            svs[v] = (d.mean(), *np.percentile(b, [2.5, 97.5]))
        svs = pd.DataFrame(svs, index=["mean", "lo", "hi"]).T
        ref_svs = pd.read_csv(EXP / "results_robustness" / "shaped_vs_scaled.csv").set_index("variant")
        print(svs.round(2))
        print("max |notebook - shaped_vs_scaled.csv|:",
              np.abs(svs.values - ref_svs.loc[svs.index, ["mean_diff", "ci_lo", "ci_hi"]].values).max())
        reg.check_text("Rb_shaped_vs_scale", (svs.hi < 0).all())
        reg.check("Rb_svs_min", -svs["mean"].max())
        reg.check("Rb_svs_max", -svs["mean"].min())
        yr_ok = yc.loc[("SHAPED", "collapsed"), "hi"] < 0 and yc.loc[("MOM", "collapsed"), "hi"] < 0 and mech.loc["SHAPED", "slope_lo"] > 0
        reg.check_text("Rb_year_cluster", yr_ok,
                       detail=f"SHAPED collapse hi {yc.loc[('SHAPED', 'collapsed'), 'hi']:.1f}, MOM collapse hi "
                              f"{yc.loc[('MOM', 'collapsed'), 'hi']:.1f}, SHAPED slope lo {mech.loc['SHAPED', 'slope_lo']:.2f}")
        '''
    ),
]
