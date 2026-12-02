# -*- coding: utf-8 -*-
"""Unit 7 [M1] Metrics, benchmarks and replay; Unit 8 [I1] Asset-year inference."""
from parts._helpers import bi, code, unit

F_TR = r"$R = V_T / V_0 - 1$"
F_AR = r"$R_a = (1 + R)^{252/n} - 1$"
F_SH = r"$S = (R_a - 0.02) / \sigma_a$"
F_MDD = r"$\mathrm{MDD} = \min_t (V_t - \max_{s \le t} V_s) / \max_{s \le t} V_s$"
F_EXPO = r"$\bar h = \frac{1}{n} \sum_t h_t$"
F_AGREE = r"$\frac{1}{n} \sum_t \mathbf{1}[h_t = h^{\mathrm{rule}}_t]$"
F_CELL = r"$\bar x_{f,r} = \frac{1}{10} \sum_{s=1}^{10} x_{f,r,s}$"
F_BOOT = r"$\bar x^{*b} = \frac{1}{87} \sum_{j=1}^{87} \bar x_{f^*_j}$"
F_W = r"$W^+ = \sum_{d_f > 0} \mathrm{rank}(\lvert d_f \rvert) + \frac{1}{2} \sum_{d_f = 0} \mathrm{rank}(\lvert d_f \rvert)$"
F_WZ = r"$z = (W^+ - n(n+1)/4) / \sqrt{n(n+1)(2n+1)/24 - \sum_g (t_g^3 - t_g)/48}$"
F_HOLM = r"$\tilde p_{(i)} = \max_{j \le i} \min(1, (m - j + 1) p_{(j)})$"

CELLS = [
    unit(7, "M1", "績效指標、基準與貪婪動作重播", "Metrics, benchmarks and replay of greedy actions",
         "`calculate_metrics`, `classic_momentum_strategy` (original notebook); `analyze.benchmarks`",
         "Sharpe (1966); Moskowitz, Ooi and Pedersen (2012)", "Q1", "Q1"),
    bi(
        "## 原理\n\n"
        "Q1 訓練出的代理人只是一組網路權重。要比較獎勵函數，得把每個代理人放到它沒見過的測試年度，"
        "以貪婪策略（$\\varepsilon = 0$）交易一次，把結果化成可比較的數字，再和不用學習的固定規則比。\n\n"
        "## 公式\n\n"
        f"總報酬 {F_TR}；年化報酬 {F_AR}（$n$ 為日報酬個數）；夏普比率 {F_SH}，$\\sigma_a$ 為日報酬標準差乘 $\\sqrt{{252}}$，"
        f"$\\sigma_a = 0$ 時記為 0；最大回撤 {F_MDD}。崩潰（collapse）指測試年度零交易。"
        f"曝險 {F_EXPO}，$h_t$ 表示第 $t$ 天結束時是否持有部位；與動能法則的一致率 {F_AGREE}。\n\n"
        "四個基準：50% 買入持有（在代理人的動作空間裡每天按「買入」）、100% 買入持有、"
        "50% 動能法則（$M_{10}(t) > 0$ 按買入、否則按賣出）、100% 動能法則（原始筆記本的 `classic_momentum_strategy`）。\n\n"
        "## 演算法\n\n"
        "1. 對每個資產-年度，把該年度全部 70 個代理人的動作一起送進 `NumpyEnv`，逐步記下投資組合價值。\n"
        "2. 依儲存的歷史長度截斷（停損的代理人歷史在停損那天結束），算指標。\n"
        "3. 由動作重建持倉序列 $h_t$，算曝險與一致率。\n\n"
        "## 程式設計邏輯\n\n"
        "貪婪策略下，動作完全決定交易，而交易與價格完全決定投資組合價值，所以只要有動作與價格就能重建一切。"
        "研究程式的結果檔存的是完整歷史，太大也含原始價格，不公開；儲存庫改存每個代理人的動作（int8），"
        "本單元以此重建，並與研究程式輸出的 `agent_level_metrics.csv` 逐一比對。\n\n"
        "要留意夏普比率的一個慣例：零交易的代理人波動度為 0，夏普比率記為 0，"
        "而不是 $(0 - 0.02)/0$。在無風險利率 2% 下，多數有交易的代理人夏普比率為負，所以這個慣例會讓崩潰的代理人"
        "在夏普比率上看起來比有交易的好。第 11 單元會回頭檢查這一點。",
        "## Principle\n\n"
        "A trained Q1 agent is only a set of network weights. Comparing reward functions requires putting every "
        "agent into a test year it has not seen, letting it trade once with the greedy policy "
        "($\\varepsilon = 0$), turning the outcome into comparable numbers, and comparing them with fixed rules "
        "that need no learning.\n\n"
        "## Formulas\n\n"
        f"Total return {F_TR}; annualized return {F_AR} ($n$ daily returns); Sharpe ratio {F_SH}, with "
        "$\\sigma_a$ the standard deviation of daily returns times $\\sqrt{252}$, and 0 when $\\sigma_a = 0$; "
        f"maximum drawdown {F_MDD}. An agent has collapsed if it makes no trade in the test year. Exposure is "
        f"{F_EXPO}, where $h_t$ says whether a position is held at the end of day $t$; agreement with the "
        f"momentum rule is {F_AGREE}.\n\n"
        "Four benchmarks: 50% buy-and-hold (press buy every day in the agent's action space), 100% "
        "buy-and-hold, the 50% momentum rule (buy when $M_{10}(t) > 0$, sell otherwise), and the 100% momentum "
        "rule (`classic_momentum_strategy` in the original notebook).\n\n"
        "## Algorithm\n\n"
        "1. For each asset-year, feed the actions of all 70 agents of that year through `NumpyEnv` together and "
        "record the portfolio value at every step.\n"
        "2. Truncate at the stored history length (an agent that hit the stop-loss ends there) and compute the "
        "metrics.\n"
        "3. Rebuild the holding sequence $h_t$ from the actions; compute exposure and agreement.\n\n"
        "## Program logic\n\n"
        "Under the greedy policy the actions fully determine the trades, and trades plus prices fully determine "
        "portfolio value, so actions and prices are enough to rebuild everything. The research code's result "
        "files hold full histories; they are large and embed raw prices, so they are not published. The "
        "repository stores each agent's actions (int8) instead, and this unit rebuilds from them and compares "
        "agent by agent with the research code's output `agent_level_metrics.csv`.\n\n"
        "Note one convention in the Sharpe ratio: an agent with no trades has zero volatility and is assigned a "
        "Sharpe ratio of 0, not $(0 - 0.02)/0$. At a 2% risk-free rate most trading agents have negative Sharpe "
        "ratios, so this convention makes collapsed agents look better than trading ones on Sharpe. Unit 11 "
        "returns to this."
    ),
    code(
        r'''
        def holding_from_actions(actions):
            """Position held at the end of each step: a buy fills only when flat, a sell only when holding."""
            h = np.zeros(len(actions), bool)
            pos = False
            for t, a in enumerate(actions):
                if a == 2 and not pos:
                    pos = True
                elif a == 0 and pos:
                    pos = False
                h[t] = pos
            return h


        def benchmarks(fold, feats):
            test = fold["test"].astype(float)
            P, F = test[None], feats[None]
            out = {}
            env = E.NumpyEnv(P, F, np.zeros(1, np.int64)); env.reset(); h = [E.INIT]
            while True:                                         # 50% buy-and-hold: press buy every day
                _, _, d, v = env.step(np.array([2])); h.append(v[0])
                if d[0]: break
            out["bh50"] = np.array(h)
            pos = E.INIT * (1 - E.KAPPA) / test[E.START]        # 100% buy-and-hold
            out["bh100"] = np.r_[E.INIT, pos * test[E.START + 1:]]
            env = E.NumpyEnv(P, F, np.zeros(1, np.int64)); env.reset(); h = [E.INIT]; acts = []
            while True:                                         # 50% momentum rule
                a = 2 if F[0, env.cs, 2] > 0 else 0
                acts.append(a)
                _, _, d, v = env.step(np.array([a])); h.append(v[0])
                if d[0]: break
            out["mom50"], out["mom50_hold"] = np.array(h), holding_from_actions(np.array(acts))
            out["mom100"] = ORIG["classic_momentum_strategy"](pd.Series(test))
            return out


        t0 = time.time()
        bench_rows, rule_hold = [], {}
        for fi, f in enumerate(folds):
            b = benchmarks(f, fte[fi])
            rule_hold[fi] = b["mom50_hold"]
            for k in ("bh50", "bh100", "mom50", "mom100"):
                bench_rows.append(dict(fold=fi, ticker=f["ticker"], year=f["year"], bench=k,
                                       **{kk: float(v) for kk, v in calc_metrics(b[k]).items()}))
        bench = pd.DataFrame(bench_rows)
        bw = bench.pivot(index="fold", columns="bench", values="total_return")
        ref_b = pd.read_csv(EXP / "results" / "analysis" / "benchmark_metrics.csv")
        print(f"benchmarks for 87 asset-years: {time.time() - t0:.1f} s; max |notebook - research output| = "
              f"{np.abs(bench.total_return.values - ref_b.total_return.values).max():.1e}")
        print((bw.mean() * 100).round(2).rename("mean total return, %"))
        '''
    ),
    code(
        r'''
        def replay(meta_df, acts_arr, kappa=E.KAPPA):
            """Rebuild every agent's test-year portfolio from its stored greedy actions."""
            k_old, E.KAPPA = E.KAPPA, kappa
            out = []
            try:
                for fi in range(len(folds)):
                    idx = np.where(meta_df.fold.values == fi)[0]
                    P = np.repeat(folds[fi]["test"][None].astype(float), len(idx), 0)
                    F = np.repeat(fte[fi][None], len(idx), 0)
                    env = E.NumpyEnv(P, F, np.zeros(len(idx), np.int64)); env.reset()
                    A_ = acts_arr[idx].astype(np.int64)
                    H, t, max_share = [np.full(len(idx), E.INIT)], 0, 0.0
                    while True:
                        alive = env.alive.copy()
                        _, _, d, v = env.step(A_[:, t]); H.append(v); t += 1
                        env.alive = alive & ~d
                        max_share = max(max_share, env._port_feats(env.cs)[0][alive].max())
                        if env.cs >= env.T - 1 or not env.alive.any():
                            break
                    H = np.stack(H, 1)
                    rh = rule_hold[fi]
                    for j, i in enumerate(idx):
                        hl, na = int(meta_df.hist_len.values[i]), int(meta_df.n_actions.values[i])
                        hold = holding_from_actions(acts_arr[i, :na])
                        n = min(len(hold), len(rh))
                        out.append(dict(i=i, trades_replay=int(env.trades[j]), max_share=max_share,
                                        exposure=float(hold.mean()), agree_mom50=float((hold[:n] == rh[:n]).mean()),
                                        **{k: float(v) for k, v in calc_metrics(H[j, :hl]).items()}))
            finally:
                E.KAPPA = k_old
            r = pd.DataFrame(out).set_index("i").sort_index()
            return pd.concat([meta_df, r], axis=1).assign(collapsed=lambda d: (d.trades == 0).astype(int))


        t0 = time.time()
        ag = replay(meta, ACTS)
        print(f"replayed {len(ag)} agents in {time.time() - t0:.0f} s; trade counts equal to the stored ones: "
              f"{(ag.trades_replay == ag.trades).all()}")
        ref_ag = pd.read_csv(EXP / "results" / "analysis" / "agent_level_metrics.csv")
        same_rows = (ref_ag[["fold", "mode", "batch"]].values == ag[["fold", "mode", "batch"]].values).all()
        gaps = {c: np.abs(ag[c].values - ref_ag[c].values).max() for c in
                ["total_return", "sharpe_ratio", "max_drawdown", "max_drawdown_duration", "exposure", "agree_mom50"]}
        print("same agent order as agent_level_metrics.csv:", same_rows)
        print(pd.Series(gaps).rename("max |replay - research output|"))
        '''
    ),
    code(
        r'''
        m_ = calc_metrics(np.array([1e5, 1.01e5, 0.995e5, 1.02e5]))
        reg.check("I_rf", m_["annual_return"] - m_["sharpe_ratio"] * m_["annual_volatility"])
        rule_ok = np.allclose(bench[bench.bench == "mom50"].total_return.values,
                              ref_b[ref_b.bench == "mom50"].total_return.values, atol=1e-12)
        reg.check_text("B_rule", rule_ok, detail="rule as coded (M10(t) > 0 -> buy, else sell) reproduces "
                                                 "benchmark_metrics.csv for all 87 asset-years")
        reg.check_text("M_exposure_half", ag.max_share.max() < 2 / 3,
                       detail=f"largest share of the portfolio in the asset on any test day: {ag.max_share.max():.3f}")
        for k in ("bh50", "bh100", "mom50", "mom100"):
            reg.check(f"T2_{k}", bw[k].mean() * 100)
        '''
    ),
    # ------------------------------------------------------------------ I1
    unit(8, "I1", "以資產-年度為單位的推論", "Inference with the asset-year as the unit",
         "`analyze.py` (`cluster_boot_mean`, `holm`, Tables 1-4)",
         "Efron and Tibshirani (1993); Wilcoxon (1945); Holm (1979)", "M1", "M1"),
    bi(
        "## 原理\n\n"
        "M1 給了 6,090 個代理人各自的指標，但它們不是 6,090 個獨立觀察值。"
        "同一個資產-年度的 10 個種子看的是同一段價格，結果高度相關；若把 870 個代理人當成獨立樣本，"
        "信賴區間會窄得不實。所以稿件先在每個資產-年度內把種子平均，再以 87 個資產-年度為推論單位。\n\n"
        "## 公式\n\n"
        f"資產-年度平均 {F_CELL}。群集拔靴（cluster bootstrap）：從 87 個資產-年度中抽出放回 87 個，"
        f"{F_BOOT}，重複 5,000 次，取 2.5 與 97.5 百分位數。"
        "配對比較 $d_f = \\bar x_{f,r} - \\bar x_{f,\\mathrm{RAW}}$ 用 Wilcoxon 符號等級檢定，"
        f"零差異以 zsplit 處理（零的等級一半算正、一半算負）：{F_W}，常態近似 {F_WZ}，$t_g$ 為同值組大小。"
        f"同一指標的 6 個比較以 Holm 校正：{F_HOLM}。\n\n"
        "## 演算法\n\n"
        "研究程式 `analyze.py` 只建立一個亂數產生器 `default_rng(20261015)`，依序用在表 1（7 種獎勵 × 6 個指標）、"
        "四個基準、表 2 的配對差異（2 個參照 × 4 個指標 × 6 個比較）與子樣本表（9 組 × 4，每組 2,000 次）。"
        "拔靴區間取決於抽到哪些資產-年度，所以要逐位重現，必須以同樣順序呼叫同一個產生器。\n\n"
        "## 程式設計邏輯\n\n"
        "下一格先寫 Wilcoxon（zsplit）與 Holm 的從頭實作，與 scipy 及研究程式的 `holm` 比對，"
        "再依 `analyze.py` 的順序重播整條亂數流。",
        "## Principle\n\n"
        "M1 gives metrics for each of 6,090 agents, but they are not 6,090 independent observations. The ten "
        "seeds of one asset-year see the same prices and their results are strongly correlated; treating the 870 "
        "agent-runs of a reward as independent would give falsely narrow intervals. The manuscript therefore "
        "averages the seeds within each asset-year first and uses the 87 asset-years as the unit of inference.\n\n"
        "## Formulas\n\n"
        f"Asset-year mean {F_CELL}. Cluster bootstrap: draw 87 asset-years with replacement, {F_BOOT}, repeat "
        "5,000 times, take the 2.5th and 97.5th percentiles. Paired comparisons "
        "$d_f = \\bar x_{f,r} - \\bar x_{f,\\mathrm{RAW}}$ use the Wilcoxon signed-rank test with zero "
        f"differences handled by zsplit (half of a zero's rank counts as positive, half as negative): {F_W}, with "
        f"the normal approximation {F_WZ}, $t_g$ the size of each tie group. The six comparisons for one metric "
        f"are Holm-adjusted: {F_HOLM}.\n\n"
        "## Algorithm\n\n"
        "The research script `analyze.py` creates one random generator, `default_rng(20261015)`, and uses it in "
        "turn for Table 1 (7 rewards x 6 metrics), the four benchmarks, the paired differences of Table 2 (2 "
        "references x 4 metrics x 6 comparisons) and the subsample table (9 groups x 4, 2,000 draws each). A "
        "bootstrap interval depends on which asset-years were drawn, so reproducing it digit for digit means "
        "calling the same generator in the same order.\n\n"
        "## Program logic\n\n"
        "The next cell writes Wilcoxon (zsplit) and Holm from scratch and reconciles them with scipy and with the "
        "research code's `holm`, then replays the whole random stream in the order of `analyze.py`."
    ),
    code(
        r'''
        def wilcoxon_zsplit(d):
            """Two-sided Wilcoxon signed-rank p value, zsplit zeros, normal approximation with tie correction."""
            d = np.asarray(d, float)
            n = len(d)
            r = stats.rankdata(np.abs(d))
            w_plus = r[d > 0].sum() + 0.5 * r[d == 0].sum()
            _, t = np.unique(np.abs(d), return_counts=True)
            var = n * (n + 1) * (2 * n + 1) / 24 - (t ** 3 - t).sum() / 48
            z = (w_plus - n * (n + 1) / 4) / np.sqrt(var)
            return 2 * stats.norm.sf(abs(z))


        def holm_scratch(p):
            p = np.asarray(p, float)
            order = np.argsort(p)
            adj = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
            out = np.empty_like(p); out[order] = adj
            return out


        an_src = (EXP / "analyze.py").read_text(encoding="utf-8")
        ns_an = {"np": np}
        exec(an_src[an_src.index("def holm"):an_src.index("def main")], ns_an)    # the research code's own holm
        holm = ns_an["holm"]

        # cell means: the unit of inference
        cols = ["total_return", "sharpe_ratio", "max_drawdown", "max_drawdown_duration", "avg_drawdown_duration",
                "collapsed", "trades", "exposure", "agree_mom50"]
        fm = ag.groupby(["fold", "ticker", "year", "mode"])[cols].mean().reset_index()
        wide = {c: fm.pivot(index="fold", columns="mode", values=c)[MODES] for c in cols}

        gaps_w, gaps_h = [], []
        for c in ["total_return", "sharpe_ratio", "max_drawdown", "collapsed"]:
            ps = []
            for mo in MODES[1:]:
                dd = (wide[c][mo] - wide[c]["raw_return"]).values
                p_lib = stats.wilcoxon(dd, zero_method="zsplit").pvalue
                gaps_w.append(abs(wilcoxon_zsplit(dd) - p_lib)); ps.append(p_lib)
            gaps_h.append(np.abs(holm_scratch(ps) - holm(ps)).max())
        print(f"Wilcoxon zsplit, scratch vs scipy: max gap {max(gaps_w):.1e} | Holm, scratch vs analyze.py: {max(gaps_h):.1e}")
        '''
    ),
    code(
        r'''
        RNG = np.random.default_rng(20261015)


        def cluster_boot_mean(x, n=5000):
            x = np.asarray(x, float)
            b = x[RNG.integers(0, len(x), (n, len(x)))].mean(1)
            return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


        # Table 1 of analyze.py = Table 2 of the manuscript
        t1 = []
        for mo in MODES:
            for c in ["total_return", "sharpe_ratio", "max_drawdown", "collapsed", "exposure", "agree_mom50"]:
                m, lo, hi = cluster_boot_mean(wide[c][mo].values)
                t1.append(dict(mode=mo, metric=c, mean=m, lo=lo, hi=hi))
        t1 = pd.DataFrame(t1)
        bench_ci = {k: cluster_boot_mean(bw[k].values) for k in ("bh50", "bh100", "mom50", "mom100")}

        # paired tests
        tests = []
        for ref in ("raw_return", "momentum_shaped"):
            for c in ["total_return", "sharpe_ratio", "max_drawdown", "collapsed"]:
                others = [m for m in MODES if m != ref]
                recs = []
                for mo in others:
                    dd = (wide[c][mo] - wide[c][ref]).values
                    p = 1.0 if np.allclose(dd, 0) else stats.wilcoxon(dd, zero_method="zsplit").pvalue
                    m, lo, hi = cluster_boot_mean(dd)
                    recs.append(dict(ref=ref, metric=c, mode=mo, mean_diff=m, lo=lo, hi=hi, p=p))
                for r_, pa in zip(recs, holm([r_["p"] for r_ in recs])):
                    r_["p_holm"] = pa
                tests += recs
        T = pd.DataFrame(tests)

        # subsamples (2,000 draws)
        fmeta = fm.drop_duplicates("fold").set_index("fold")[["ticker", "year"]]
        groups = [("All", fmeta.index)] + [(tk, fmeta.index[fmeta.ticker == tk]) for tk in Fd.TEST_YEARS] + \
                 [("2010-2018", fmeta.index[fmeta.year <= 2018]), ("2019-2025", fmeta.index[fmeta.year >= 2019])]
        t3 = []
        for name, ix in groups:
            for mo in ("momentum_shaped", "raw_scaled"):
                for c in ("total_return", "collapsed"):
                    dd = (wide[c].loc[ix, mo] - wide[c].loc[ix, "raw_return"]).values
                    m, lo, hi = cluster_boot_mean(dd, 2000)
                    t3.append(dict(group=name, n=len(ix), mode=SHORT[mo], metric=c, mean=m * 100, lo=lo * 100, hi=hi * 100))
        t3 = pd.DataFrame(t3)

        # compare with the research output
        ref_t1 = pd.read_csv(EXP / "results" / "analysis" / "table1_summary.csv")
        ref_t2 = pd.read_csv(EXP / "results" / "analysis" / "table2_paired_tests.csv")
        print("Table 1, max |notebook - research output| over mean, lo, hi:",
              f"{np.abs(t1[['mean', 'lo', 'hi']].values - ref_t1[['mean', 'lo', 'hi']].values).max():.1e}")
        print("paired tests, max gap over mean, lo, hi, p, p_holm:",
              f"{np.abs(T[['mean_diff', 'lo', 'hi', 'p', 'p_holm']].values - ref_t2[['mean_diff', 'lo', 'hi', 'p', 'p_holm']].values).max():.1e}")

        tab2 = t1.pivot(index="mode", columns="metric", values="mean").loc[MODES]
        tab2 = tab2.rename(index=SHORT)
        for c in ["total_return", "max_drawdown", "collapsed", "exposure", "agree_mom50"]:
            tab2[c] *= 100
        tab2.round(2)
        '''
    ),
    bi(
        "上表就是稿件表 2 的點估計（百分比）；區間在 `t1` 裡。下一格把表 2 的每一格登錄比對。",
        "The table above holds the point estimates of manuscript Table 2 (in percent); the intervals are in "
        "`t1`. The next cell checks every cell of Table 2 against the register."
    ),
    code(
        r'''
        COLS_T2 = {"total_return": ("ret", 100), "sharpe_ratio": ("sh", 1), "max_drawdown": ("mdd", 100),
                   "collapsed": ("coll", 100), "exposure": ("expo", 100), "agree_mom50": ("agree", 100)}
        for _, r_ in t1.iterrows():
            key, sc = COLS_T2[r_.metric]
            rw = SHORT[r_["mode"]]
            reg.check(f"T2_{rw}_{key}", r_["mean"] * sc)
            if key not in ("expo", "agree"):
                reg.check(f"T2_{rw}_{key}_lo", r_.lo * sc)
                reg.check(f"T2_{rw}_{key}_hi", r_.hi * sc)
        for k, (m, lo, hi) in bench_ci.items():
            reg.check(f"T2_{k}_lo", lo * 100); reg.check(f"T2_{k}_hi", hi * 100)
        reg.check_count("I_nboot", 5000)
        reg.check_count("I_nclusters", fmeta.year.nunique())
        reg.check_count("I_holm_six", len(MODES) - 1)
        reg.check_count("Dc_870", len(folds) * int(cells_n.min()))
        '''
    ),
]
