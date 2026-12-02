# -*- coding: utf-8 -*-
"""Unit 9 [K1] Policy collapse; Unit 10 [K2] Is collapse a learning failure?"""
from parts._helpers import bi, code, unit

F_RHO = r"$\rho_S = \mathrm{corr}(\mathrm{rank}(x), \mathrm{rank}(y))$"

CELLS = [
    unit(9, "K1", "策略崩潰", "Policy collapse", "`analyze.py` (Tables 1-2), `make_figures_v2.py` (Fig. 2)",
         "Henderson et al. (2018) on seed variance in deep RL", "I1", "I1"),
    bi(
        "## 原理\n\n"
        "I1 提供了比較獎勵函數的統計工具，第一個要比的是「代理人到底有沒有在交易」。"
        "一個在測試年度一筆交易都沒有的代理人，學到的是「永遠不進場」：它的報酬是 0、回撤是 0，"
        "在某些指標上反而好看，但它不是一個交易策略。稿件把這稱為策略崩潰（policy collapse），"
        "並把崩潰率當成獎勵函數的第一個結果。\n\n"
        "## 公式\n\n"
        "代理人層級：$c_{f,r,s} = \\mathbf{1}[\\text{trades} = 0]$。資產-年度層級的崩潰率是 10 個種子的平均，"
        "獎勵函數的崩潰率是 87 個資產-年度的平均，區間與檢定沿用 I1。\n\n"
        "## 演算法\n\n"
        "1. 由 I1 的表 1 與配對檢定取出各獎勵的崩潰率、與 RAW 的差、Holm 校正 $p$ 值。\n"
        "2. 由子樣本表檢查塑形的效果是否在每個市場、每個子期間都成立。\n\n"
        "## 程式設計邏輯\n\n"
        "崩潰用交易次數判定，而不是用報酬為 0：一個有交易、但剛好賺賠相抵的代理人不算崩潰。"
        "交易次數是環境計數器 `env.trades`，M1 的重播已確認它與研究程式存的值完全相同。",
        "## Principle\n\n"
        "With I1's tools for comparing rewards, the first comparison is whether the agents trade at all. An "
        "agent that makes no trade in the test year has learned to stay out forever: its return and drawdown are "
        "zero, which even looks good on some metrics, but it is not a trading strategy. The manuscript calls this "
        "policy collapse and treats the collapse rate as the first result about each reward.\n\n"
        "## Formulas\n\n"
        "Agent level: $c_{f,r,s} = \\mathbf{1}[\\text{trades} = 0]$. The asset-year collapse rate averages the "
        "ten seeds, a reward's collapse rate averages the 87 asset-years, and intervals and tests are those of "
        "I1.\n\n"
        "## Algorithm\n\n"
        "1. Take each reward's collapse rate, its difference from RAW, and the Holm-adjusted $p$ value from "
        "I1's Table 1 and paired tests.\n"
        "2. Use the subsample table to check whether the effect of shaping holds in every market and both "
        "sub-periods.\n\n"
        "## Program logic\n\n"
        "Collapse is decided by the trade count, not by a zero return: an agent that trades and happens to break "
        "even has not collapsed. The trade count is the environment counter `env.trades`, which M1's replay showed "
        "to be identical to the value the research code stored."
    ),
    code(
        r'''
        def t1v(mode, metric, sc=100):
            r_ = t1[(t1["mode"] == mode) & (t1.metric == metric)].iloc[0]
            return r_["mean"] * sc, r_.lo * sc, r_.hi * sc


        def tt(mode, metric, ref="raw_return"):
            return T[(T.ref == ref) & (T.metric == metric) & (T["mode"] == mode)].iloc[0]


        coll_tab = pd.DataFrame([dict(reward=SHORT[m], collapse=t1v(m, "collapsed")[0], lo=t1v(m, "collapsed")[1],
                                      hi=t1v(m, "collapsed")[2],
                                      diff_vs_raw=(tt(m, "collapsed").mean_diff * 100 if m != "raw_return" else np.nan),
                                      p_holm=(tt(m, "collapsed").p_holm if m != "raw_return" else np.nan)) for m in MODES])
        print(coll_tab.round(3).to_string(index=False))

        fig, ax = plt.subplots(figsize=(6.5, 3))
        order = coll_tab.sort_values("collapse")
        ax.bar(order.reward, order.collapse, yerr=[order.collapse - order.lo, order.hi - order.collapse],
               color="0.6", capsize=3)
        ax.set_ylabel("collapsed agents (%)")
        ax.set_title(f"Policy collapse: {len(ag):,} agents, {len(folds)} asset-years (95% cluster bootstrap CI)")
        plt.tight_layout(); plt.show()
        '''
    ),
    code(
        r'''
        for fid, m in [("A_coll_shaped", "momentum_shaped"), ("A_coll_raw", "raw_return"), ("A_coll_scaled", "raw_scaled"),
                       ("I_coll_raw", "raw_return"), ("I_coll_shaped", "momentum_shaped"), ("I_coll_mom", "momentum_only"),
                       ("I_coll_scaled", "raw_scaled"), ("C_raw", "raw_return"), ("C_scaled", "raw_scaled"),
                       ("C_mom", "momentum_only"), ("C_shaped", "momentum_shaped"), ("C_dd", "drawdown_only"),
                       ("C_pbrs", "potential_based"), ("Cn_raw", "raw_return"), ("Cn_shaped", "momentum_shaped")]:
            reg.check(fid, t1v(m, "collapsed")[0])
        r_sc, r_sh = tt("raw_scaled", "collapsed"), tt("momentum_shaped", "collapsed")
        reg.check("C_scaled_diff", r_sc.mean_diff * 100)
        reg.check("C_scaled_holm", r_sc.p_holm)
        reg.check("C_shaped_diff", r_sh.mean_diff * 100)
        reg.check("C_shaped_lo", r_sh.lo * 100); reg.check("C_shaped_hi", r_sh.hi * 100)
        reg.check_text("C_shaped_holm", r_sh.p_holm < 0.001, detail=f"Holm p = {r_sh.p_holm:.2e}")
        shaped_agents = ag[ag["mode"] == "momentum_shaped"]
        reg.check_count("K_shaped_coll_n", int(shaped_agents.collapsed.sum()))
        reg.check_count("K_shaped_n", len(shaped_agents))
        reg.check_text("Dc_fifth", t1v("raw_return", "collapsed")[0] > 20)
        reg.check_text("Fg2_caption", len(ag) == 6090 and len(folds) == 87)

        sub = t3[(t3["mode"] == "SHAPED") & (t3.metric == "collapsed") & (t3.group != "All")].set_index("group")
        print(sub[["n", "mean", "lo", "hi"]].round(1))
        others = sub.drop(index="0050.TW")
        reg.check_text("C_every_market", (sub["mean"] < 0).all() and (others.hi < 0).all() and sub.loc["0050.TW", "hi"] >= 0,
                       detail=f"0050.TW interval [{sub.loc['0050.TW', 'lo']:.1f}, {sub.loc['0050.TW', 'hi']:.1f}]")
        '''
    ),
    # ------------------------------------------------------------------ K2
    unit(10, "K2", "崩潰是學習失敗嗎？", "Is collapse a learning failure?",
         "`mechanism.py` (part 2), `review_extras.py` (parts 1-2), `robustness.py`, `robustness_analyze.py`",
         "Spearman (1904); Moody and Saffell (2001)", "K1", "K1"),
    bi(
        "## 原理\n\n"
        "K1 只量出崩潰有多常見，沒有回答它是什麼。有兩種讀法。第一種：不交易是對的——"
        "若訓練窗口裡動能根本賺不到錢，或交易成本吃掉了所有利潤，那麼「不進場」就是理性的答案。"
        "第二種：不交易是學習失敗——同樣的資料、不同的種子，有的學會交易、有的沒學會。\n\n"
        "稿件用四組證據區分兩種讀法：(1) 同一個資產-年度內，10 個種子是否結果不一；"
        "(2) 崩潰是否與測試年度或訓練窗口的市場特性有關；(3) 拿掉交易成本後崩潰是否消失；"
        "(4) 給更多梯度步數後崩潰是否減少。第 (3)、(4) 項需要另外訓練：穩健性實驗的四個變體，"
        "每個變體 87 個資產-年度 × 3 種獎勵（RAW、SCALED、SHAPED）× 4 個種子。\n\n"
        "## 公式\n\n"
        f"Spearman 等級相關 {F_RHO}。變體與主實驗的差：$\\Delta_f = \\bar c^{{\\mathrm{{variant}}}}_{{f,r}} - \\bar c^{{\\mathrm{{base}}}}_{{f,r}}$，"
        "以資產-年度拔靴求區間、以 Wilcoxon 檢定（此處 scipy 預設的零處理，把零差異捨去）。\n\n"
        "## 演算法\n\n"
        "1. 每個資產-年度數 RAW 的 10 個種子中有幾個崩潰。\n"
        "2. 依 `review_extras.py` 的定義計算訓練窗口的五個特性，與 RAW 崩潰率做 Spearman 相關。\n"
        "3. 重播穩健性實驗 4,176 個代理人的動作（無交易成本的變體在 $\\kappa = 0$ 下重播），"
        "再依 `robustness_analyze.py` 的順序重播它的亂數流 `default_rng(20261203)`。\n\n"
        "## 程式設計邏輯\n\n"
        "穩健性的亂數流先用在摘要表的崩潰率區間，再用在各變體內的配對差異，最後才是「變體減主實驗」。"
        "第 5.2 節引用的是最後一段，所以前兩段也必須照順序先跑，即使這一單元用不到它們（第 15 單元會用）。",
        "## Principle\n\n"
        "K1 measures how common collapse is, not what it is. There are two readings. In the first, not trading "
        "is right: if momentum did not pay in the training window, or costs ate every profit, staying out is the "
        "rational answer. In the second, not trading is a learning failure: on the same data, some seeds learn to "
        "trade and others do not.\n\n"
        "The manuscript separates the two with four pieces of evidence: (1) whether the ten seeds of one "
        "asset-year disagree; (2) whether collapse is related to market conditions in the test year or in the "
        "training window; (3) whether collapse disappears without transaction costs; (4) whether it falls with "
        "more gradient steps. Items (3) and (4) need extra training: the four variants of the robustness "
        "experiment, each with 87 asset-years x 3 rewards (RAW, SCALED, SHAPED) x 4 seeds.\n\n"
        "## Formulas\n\n"
        f"Spearman rank correlation {F_RHO}. Variant minus main experiment: "
        "$\\Delta_f = \\bar c^{\\mathrm{variant}}_{f,r} - \\bar c^{\\mathrm{base}}_{f,r}$, with an asset-year "
        "bootstrap interval and a Wilcoxon test (here with scipy's default zero handling, which drops zero "
        "differences).\n\n"
        "## Algorithm\n\n"
        "1. For each asset-year, count how many of RAW's ten seeds collapsed.\n"
        "2. Compute five training-window characteristics as `review_extras.py` defines them and correlate each "
        "with RAW's collapse rate (Spearman).\n"
        "3. Replay the actions of the robustness experiment's 4,176 agents (the no-cost variant at "
        "$\\kappa = 0$), then replay the random stream of `robustness_analyze.py`, `default_rng(20261203)`, in "
        "its order.\n\n"
        "## Program logic\n\n"
        "The robustness stream is used first for the collapse intervals of the summary table, then for the paired "
        "differences within each variant, and only then for variant minus main experiment. Section 5.2 quotes the "
        "last block, so the first two have to run first, in order, even though this unit does not use them (Unit "
        "15 does)."
    ),
    code(
        r'''
        cnt = ag.groupby(["fold", "mode"]).collapsed.sum().unstack()
        seed_dist = pd.DataFrame({SHORT[m]: {"none of 10": (cnt[m] == 0).sum(), "1 to 9": ((cnt[m] > 0) & (cnt[m] < 10)).sum(),
                                             "all 10": (cnt[m] == 10).sum()} for m in MODES}).T
        print("asset-years by number of collapsed seeds:\n", seed_dist)
        reg.check_count("L_mixed", seed_dist.loc["RAW", "1 to 9"])
        reg.check_count("L_all10", seed_dist.loc["RAW", "all 10"])
        reg.check_text("A_fail_seeds", seed_dist.loc["RAW", "1 to 9"] > 0,
                       detail=f"{seed_dist.loc['RAW', '1 to 9']} asset-years with some but not all RAW seeds collapsed")

        # test-year market return (100% buy-and-hold) and RAW collapse
        raw_c = wide["collapsed"]["raw_return"]
        mkt = bw["bh100"].loc[raw_c.index]
        rho_m, p_m = stats.spearmanr(mkt, raw_c)
        print(f"RAW collapse: down years {raw_c[mkt < 0].mean():.1%} (n={(mkt < 0).sum()}), "
              f"other years {raw_c[mkt >= 0].mean():.1%} (n={(mkt >= 0).sum()}); Spearman rho {rho_m:.2f}, p {p_m:.2f}")
        reg.check("L_down_rate", raw_c[mkt < 0].mean() * 100); reg.check("L_up_rate", raw_c[mkt >= 0].mean() * 100)
        reg.check_count("L_n_down", (mkt < 0).sum()); reg.check_count("L_n_up", (mkt >= 0).sum())
        reg.check("L_mkt_rho", rho_m); reg.check("L_mkt_p", p_m)
        '''
    ),
    code(
        r'''
        # training-window characteristics, as review_extras.py defines them
        trc = []
        for fi, f in enumerate(folds):
            p = f["train"].astype(float)
            r = np.diff(p) / p[:-1]
            m10 = p[10:] / p[:-10] - 1                        # M10(t), t = 10 .. T-1
            sig = (m10[:-1] > 0).astype(float)                # position set at t earns the return t -> t+1
            mom_ret = np.prod(1 + 0.5 * sig * r[10:]) - 1
            trc.append(dict(fold=fi, tr_ret=(p[-1] / p[0]) ** (252 / (len(p) - 1)) - 1, tr_vol=r.std() * np.sqrt(252),
                            tr_sharpe=r.mean() / r.std() * np.sqrt(252),
                            tr_autocorr=stats.spearmanr(m10[:-1], r[10:])[0],
                            tr_mom50=(1 + mom_ret) ** (252 / len(sig)) - 1))
        trc = pd.DataFrame(trc).set_index("fold")
        corr_tr = pd.DataFrame({c: stats.spearmanr(trc.loc[raw_c.index, c], raw_c) for c in trc.columns},
                               index=["rho", "p"]).T
        print(corr_tr.round(3))
        for c, key in [("tr_ret", "ret"), ("tr_vol", "vol"), ("tr_sharpe", "sh"), ("tr_autocorr", "ac"), ("tr_mom50", "mom")]:
            reg.check(f"L_tr_{key}_rho", corr_tr.loc[c, "rho"]); reg.check(f"L_tr_{key}_p", corr_tr.loc[c, "p"])
        reg.check_count("L_n_tests", len(corr_tr))
        reg.check_text("I_fail_train", corr_tr.loc["tr_ret", "p"] > 0.05,
                       detail=f"training-window return: p = {corr_tr.loc['tr_ret', 'p']:.2f}")
        '''
    ),
    bi(
        "五個相關裡只有一個 $p < 0.05$（動能法則在訓練窗口的報酬），而且未經多重比較校正；"
        "稿件在 5.2 節也這樣註明。\n\n"
        "### 穩健性實驗：重播四個變體\n\n"
        "下一格載入穩健性實驗的動作檔，重播 4,176 個代理人。",
        "Only one of the five correlations has $p < 0.05$ (the momentum rule's return in the training window), "
        "unadjusted for multiple comparisons, as Section 5.2 also notes.\n\n"
        "### Robustness experiment: replaying the four variants\n\n"
        "The next cell loads the robustness action file and replays its 4,176 agents."
    ),
    code(
        r'''
        npz_rb = np.load(EXP / "results_robustness" / "robustness_actions.npz")
        meta_rb = pd.DataFrame(npz_rb["meta"])
        for c in ("variant", "ticker", "mode"):
            meta_rb[c] = meta_rb[c].astype(str)
        ACTS_RB = npz_rb["actions"]
        VARIANTS = ["cost0", "long", "lr1e4", "gamma99"]
        t0 = time.time()
        ag_rb = pd.concat([replay(meta_rb[meta_rb.variant == v].reset_index(drop=True),
                                  ACTS_RB[(meta_rb.variant == v).values], kappa=(0.0 if v == "cost0" else E.KAPPA))
                           for v in VARIANTS], ignore_index=True)
        print(f"replayed {len(ag_rb)} robustness agents in {time.time() - t0:.0f} s; trade counts equal to stored: "
              f"{(ag_rb.trades_replay == ag_rb.trades).all()}")
        print(ag_rb.groupby("variant").size().rename("agents per variant"))

        M3 = ["raw_return", "raw_scaled", "momentum_shaped"]
        k4 = ["total_return", "sharpe_ratio", "max_drawdown", "collapsed", "exposure", "agree"]
        fm_rb = ag_rb.rename(columns={"agree_mom50": "agree"}).groupby(["variant", "fold", "mode"])[k4].mean().reset_index()
        base = fm[fm["mode"].isin(M3)].rename(columns={"agree_mom50": "agree"}).assign(variant="baseline")
        fm_rb = pd.concat([base[fm_rb.columns], fm_rb], ignore_index=True)
        ref_rb = pd.read_csv(EXP / "results_robustness" / "robustness_fold_means.csv")
        print("fold means, max |notebook - research output|:",
              f"{np.abs(fm_rb[k4].values - ref_rb[k4].values).max():.1e}")
        '''
    ),
    code(
        r'''
        rng_rb = np.random.default_rng(20261203)


        def boot_ci(x, n=5000):
            x = np.asarray(x, float)
            return np.percentile(x[rng_rb.integers(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5])


        VAR5 = ["baseline"] + VARIANTS
        rb_summ = []
        for v in VAR5:                                      # block 1: summary table
            for m in M3:
                x = fm_rb[(fm_rb.variant == v) & (fm_rb["mode"] == m)]
                lo, hi = boot_ci(x.collapsed * 100)
                rb_summ.append(dict(variant=v, mode=SHORT[m], collapse=x.collapsed.mean() * 100, collapse_lo=lo,
                                    collapse_hi=hi, total_return=x.total_return.mean() * 100, sharpe=x.sharpe_ratio.mean(),
                                    max_drawdown=x.max_drawdown.mean() * 100, agree=x.agree.mean() * 100))
        rb_summ = pd.DataFrame(rb_summ).set_index(["variant", "mode"])
        rb_pair = []
        for v in VAR5:                                      # block 2: paired differences within each variant
            w_ = {k: fm_rb[fm_rb.variant == v].pivot(index="fold", columns="mode", values=k)
                  for k in ["collapsed", "total_return", "sharpe_ratio", "max_drawdown"]}
            for m in ["momentum_shaped", "raw_scaled"]:
                for k, sc in [("collapsed", 100), ("total_return", 100), ("sharpe_ratio", 1), ("max_drawdown", 100)]:
                    dd = (w_[k][m] - w_[k]["raw_return"]) * sc
                    lo, hi = boot_ci(dd)
                    p = stats.wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0
                    rb_pair.append(dict(variant=v, comp=f"{SHORT[m]}-RAW", metric=k, mean=dd.mean(), lo=lo, hi=hi, p=p))
        rb_pair = pd.DataFrame(rb_pair).set_index(["variant", "comp", "metric"])
        rb_vb = []
        for v in VARIANTS:                                  # block 3: variant minus main experiment, same reward
            for m in M3:
                a_ = fm_rb[(fm_rb.variant == v) & (fm_rb["mode"] == m)].set_index("fold").collapsed
                b_ = fm_rb[(fm_rb.variant == "baseline") & (fm_rb["mode"] == m)].set_index("fold").collapsed.loc[a_.index]
                dd = (a_ - b_) * 100
                lo, hi = boot_ci(dd)
                p = stats.wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0
                rb_vb.append(dict(variant=v, mode=SHORT[m], mean=dd.mean(), lo=lo, hi=hi, p=p))
        rb_vb = pd.DataFrame(rb_vb).set_index(["variant", "mode"])
        print(rb_vb.round(4))
        '''
    ),
    code(
        r'''
        reg.check("L_cost0_raw", rb_summ.loc[("cost0", "RAW"), "collapse"])
        reg.check("L_cost0_base", rb_summ.loc[("baseline", "RAW"), "collapse"])
        c0 = rb_vb.loc[("cost0", "RAW")]
        reg.check("L_cost0_diff", c0["mean"]); reg.check("L_cost0_lo", c0.lo); reg.check("L_cost0_hi", c0.hi)
        reg.check_text("A_fail_cost", c0.lo <= 0 <= c0.hi, detail=f"kappa = 0 minus baseline, RAW: [{c0.lo:.1f}, {c0.hi:.1f}]")
        reg.check_text("I_fail_cost", c0.lo <= 0 <= c0.hi, detail=f"[{c0.lo:.1f}, {c0.hi:.1f}]")
        reg.check("L_g99_raw", rb_summ.loc[("gamma99", "RAW"), "collapse"])
        reg.check("L_long_raw", rb_summ.loc[("long", "RAW"), "collapse"])
        lg = rb_vb.loc[("long", "RAW")]
        reg.check("L_long_diff", lg["mean"]); reg.check("L_long_lo", lg.lo); reg.check("L_long_hi", lg.hi)
        reg.check("L_long_p", lg.p)
        reg.check_text("A_fail_long", lg.hi < 0, detail=f"[{lg.lo:.1f}, {lg.hi:.1f}]")
        reg.check_text("I_fail_long", lg.hi < 0, detail=f"[{lg.lo:.1f}, {lg.hi:.1f}]")
        gap_sc = abs(rb_vb.loc[("long", "SCALED"), "mean"] - lg["mean"])
        reg.check_text("L_long_scaled_same", gap_sc < 1,
                       detail=f"SCALED {rb_vb.loc[('long', 'SCALED'), 'mean']:+.1f} vs RAW {lg['mean']:+.1f}")
        reg.check("L_long_shaped", rb_summ.loc[("long", "SHAPED"), "collapse"])
        '''
    ),
]
