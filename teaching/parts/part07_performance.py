# -*- coding: utf-8 -*-
"""Unit 11 [K3] Out-of-sample performance; Unit 12 [K4] Mechanism: the agent learns the rule."""
from parts._helpers import bi, code, unit

F_YB = r"$\bar d^{*b} = \sum_{y \in Y^{*b}} S_y / \sum_{y \in Y^{*b}} N_y$"
F_SH0 = r"$S^0 = R_a / \sigma_a$"
F_REG = r"$R^{\mathrm{agent}}_f = \alpha + \beta R^{\mathrm{rule}}_f + \varepsilon_f$"
F_ADV = r"$R^{\mathrm{SHAPED}}_f - R^{\mathrm{RAW}}_f = a + b (R^{\mathrm{mom50}}_f - R^{\mathrm{bh50}}_f) + e_f$"

CELLS = [
    unit(11, "K3", "樣本外績效", "Out-of-sample performance",
         "`analyze.py` (Table 2), `review_extras.py` (part 3), `sharpe_zero_rf.py`", "Cameron, Gelbach and Miller (2008)",
         "I1", "I1"),
    bi(
        "## 原理\n\n"
        "K1 顯示塑形讓代理人幾乎都在交易。I1 的工具接著要回答真正的問題：有交易的代理人賺得比較多嗎？"
        "比較的是總報酬、夏普比率與最大回撤，每個都以 RAW 為參照、六個比較做 Holm 校正。\n\n"
        "以資產-年度為群集還有一個盲點：同一個日曆年的六個市場一起受全球事件影響（例如 2020 年），"
        "資產-年度之間並不完全獨立。稿件因此另做以日曆年為群集的拔靴（16 個群集），作為較保守的區間。\n\n"
        "## 公式\n\n"
        f"年度群集拔靴：令 $S_y$ 與 $N_y$ 為第 $y$ 年資產-年度差異的總和與個數，抽出放回 16 個年度 $Y^{{*b}}$，{F_YB}。"
        f"零無風險利率的夏普比率 {F_SH0}（$\\sigma_a = 0$ 時為 0）。\n\n"
        "## 演算法\n\n"
        "1. 配對差異與 Holm 校正取自 I1 的表 2 重播。\n"
        "2. 依 `review_extras.py` 的順序重播 `default_rng(20261202)`：先是 6 種獎勵 × 4 個指標的年度群集區間，"
        "再是第 12 單元要用的機制迴歸（5 種獎勵）。\n"
        "3. 零無風險利率的夏普比率：依 `sharpe_zero_rf.py`，Wilcoxon 用 scipy 預設的零處理。\n"
        "4. 只看有交易的代理人：每個資產-年度、每種獎勵只平均沒有崩潰的種子，再對兩邊都有值的資產-年度做配對。\n\n"
        "## 程式設計邏輯\n\n"
        "第 4 步沒有對應的研究程式：儲存庫裡找不到產生 5.3 節「只看有交易的代理人」那三個數字的腳本。"
        "下面的定義是從稿件文字推斷、能重現點估計的那一個，所以登錄時標為「設計推斷」；"
        "它們的信賴區間取決於一個沒有紀錄的亂數種子，無法驗證。",
        "## Principle\n\n"
        "K1 shows that shaping keeps almost every agent trading. I1's tools now answer the real question: do the "
        "trading agents earn more? The comparison covers total return, the Sharpe ratio and maximum drawdown, each "
        "against RAW, with the six comparisons Holm-adjusted.\n\n"
        "Clustering on asset-years has a blind spot: the six markets in one calendar year share global shocks (for "
        "example 2020), so asset-years are not fully independent. The manuscript therefore adds a bootstrap with "
        "calendar years as clusters (16 clusters), as a more conservative interval.\n\n"
        "## Formulas\n\n"
        f"Year-cluster bootstrap: with $S_y$ and $N_y$ the sum and count of asset-year differences in year $y$, "
        f"draw 16 years $Y^{{*b}}$ with replacement, {F_YB}. Sharpe ratio at a zero risk-free rate: {F_SH0} (0 when "
        "$\\sigma_a = 0$).\n\n"
        "## Algorithm\n\n"
        "1. Paired differences and Holm adjustment come from the I1 replay of Table 2.\n"
        "2. Replay `default_rng(20261202)` in the order of `review_extras.py`: first the year-cluster intervals for "
        "6 rewards x 4 metrics, then the mechanism regressions (5 rewards) used in Unit 12.\n"
        "3. Sharpe ratio at a zero risk-free rate, following `sharpe_zero_rf.py`, with scipy's default zero "
        "handling in the Wilcoxon test.\n"
        "4. Trading agents only: in each asset-year and reward, average only the seeds that did not collapse, then "
        "pair over the asset-years where both sides have a value.\n\n"
        "## Program logic\n\n"
        "Step 4 has no research script: the repository contains nothing that produces the three trading-only "
        "numbers of Section 5.3. The definition below is inferred from the manuscript's wording as the one that "
        "reproduces the point estimates, so the register marks it as design inferred; their confidence intervals "
        "depend on an unrecorded random seed and cannot be verified."
    ),
    code(
        r'''
        perf = []
        for m in MODES[1:]:
            row = dict(reward=SHORT[m])
            for c, sc in [("total_return", 100), ("sharpe_ratio", 1), ("max_drawdown", 100)]:
                r_ = tt(m, c)
                row[c] = f"{r_.mean_diff * sc:+.2f} [{r_.lo * sc:+.2f}, {r_.hi * sc:+.2f}] p={r_.p_holm:.3f}"
            perf.append(row)
        print("difference from RAW (mean [95% CI] Holm p):")
        print(pd.DataFrame(perf).to_string(index=False))
        rmeans = {SHORT[m]: t1v(m, "total_return")[0] for m in MODES}
        print("\nmean total return by reward (%):", {k: round(v, 2) for k, v in rmeans.items()},
              f"| 50% buy-and-hold {bw['bh50'].mean() * 100:.2f}")
        '''
    ),
    code(
        r'''
        sh_ret, sh_sh, sh_dd = tt("momentum_shaped", "total_return"), tt("momentum_shaped", "sharpe_ratio"), tt("momentum_shaped", "max_drawdown")
        reg.check("P_ret_diff", sh_ret.mean_diff * 100); reg.check("P_ret_lo", sh_ret.lo * 100); reg.check("P_ret_hi", sh_ret.hi * 100)
        reg.check("P_ret_holm", sh_ret.p_holm)
        reg.check("P_sh_diff", sh_sh.mean_diff); reg.check("P_sh_lo", sh_sh.lo); reg.check("P_sh_hi", sh_sh.hi)
        reg.check("P_dd_diff", sh_dd.mean_diff * 100)
        reg.check_text("P_dd_holm", sh_dd.p_holm < 0.001, detail=f"Holm p = {sh_dd.p_holm:.1e}")
        reg.check_text("A_no_ret", not sh_ret.lo > 0, detail=f"[{sh_ret.lo * 100:.2f}, {sh_ret.hi * 100:.2f}]")
        reg.check_text("A_no_sharpe", not sh_sh.lo > 0, detail=f"[{sh_sh.lo:.2f}, {sh_sh.hi:.2f}]")
        reg.check_text("A_deeper_dd", sh_dd.mean_diff < 0 and sh_dd.p_holm < 0.05)
        mo_r, mo_s, mo_d = tt("momentum_only", "total_return"), tt("momentum_only", "sharpe_ratio"), tt("momentum_only", "max_drawdown")
        reg.check_text("P_mom_same", mo_r.p_holm >= 0.05 and mo_s.p_holm >= 0.05 and mo_d.mean_diff < 0 and mo_d.p_holm < 0.05,
                       detail=f"Holm p: return {mo_r.p_holm:.2f}, Sharpe {mo_s.p_holm:.2f}, maxDD {mo_d.p_holm:.1e}")
        null_ = {(m, c): tt(m, c).p_holm for m in ("raw_scaled", "potential_based")
                 for c in ("total_return", "sharpe_ratio", "max_drawdown")}
        reg.check_text("P_scaled_pbrs_null", min(null_.values()) >= 0.05, detail=f"smallest Holm p {min(null_.values()):.2f}")
        reg.check_text("Dc_scale_baseline", all(tt("raw_scaled", c).p_holm >= 0.05 for c in
                                                ("total_return", "sharpe_ratio", "max_drawdown", "collapsed")))
        no_bh = max(rmeans.values()) < bw["bh50"].mean() * 100
        reg.check_text("P_no_bh50", no_bh, detail=f"best reward {max(rmeans.values()):.2f} vs {bw['bh50'].mean() * 100:.2f}")
        reg.check_text("I_no_bh50", no_bh)
        dsr_s, dd_s, dsr_r = tt("differential_sharpe", "sharpe_ratio"), tt("drawdown_only", "sharpe_ratio"), tt("differential_sharpe", "total_return")
        reg.check("P_dsr_sh", dsr_s.mean_diff); reg.check("P_dd_sh", dd_s.mean_diff)
        reg.check_text("P_dsr_sh_holm", dsr_s.p_holm < 0.001, detail=f"Holm p = {dsr_s.p_holm:.1e}")
        reg.check("P_dd_sh_holm", dd_s.p_holm)
        reg.check("P_dsr_ret", dsr_r.mean_diff * 100); reg.check("P_dsr_ret_lo", dsr_r.lo * 100)
        reg.check("P_dsr_ret_hi", dsr_r.hi * 100); reg.check("P_dsr_ret_holm", dsr_r.p_holm)
        '''
    ),
    bi(
        "### 以日曆年為群集\n\n"
        "下一格重播 `review_extras.py` 的亂數流。研究程式每次抽樣都呼叫一次 `rng.choice(years, 16)`，"
        "再用 pandas 的 `.loc` 取年度加總；這裡保留完全相同的 `rng.choice` 呼叫（所以抽到的年度一樣），"
        "加總改用 numpy 陣列索引，結果相同但快得多。",
        "### Calendar years as clusters\n\n"
        "The next cell replays the random stream of `review_extras.py`. The research code calls "
        "`rng.choice(years, 16)` once per draw and then sums the years with pandas `.loc`; here the `rng.choice` "
        "calls are kept exactly (so the same years are drawn) while the sums use numpy indexing, which gives the "
        "same result much faster."
    ),
    code(
        r'''
        rng_re = np.random.default_rng(20261202)
        year = fm.drop_duplicates("fold").set_index("fold")["year"]
        years = np.sort(year.unique())
        ypos = {y: i for i, y in enumerate(years)}
        yc = {}
        t0 = time.time()
        for m in ["momentum_shaped", "raw_scaled", "momentum_only", "drawdown_only", "potential_based", "differential_sharpe"]:
            for k in ["total_return", "sharpe_ratio", "max_drawdown", "collapsed"]:
                d = wide[k][m] - wide[k]["raw_return"]
                if k != "sharpe_ratio":
                    d = d * 100
                by = d.groupby(year).agg(["sum", "count"]).loc[years]
                s_, n_ = by["sum"].values, by["count"].values
                boots = np.empty(5000)
                for b in range(5000):
                    ii = [ypos[y] for y in rng_re.choice(years, len(years), replace=True)]
                    boots[b] = s_[ii].sum() / n_[ii].sum()
                lo, hi = np.percentile(boots, [2.5, 97.5])
                yc[(SHORT[m], k)] = dict(mean=d.mean(), lo=lo, hi=hi, p_years=stats.wilcoxon(d.groupby(year).mean()).pvalue)
        yc = pd.DataFrame(yc).T

        # part 4 of review_extras.py continues the same stream: mechanism regressions (used in Unit 12)
        mom50_pp = bw["mom50"] * 100
        mech = {}
        for m in ["momentum_shaped", "momentum_only", "raw_return", "raw_scaled", "potential_based"]:
            y_ = wide["total_return"][m] * 100
            x_ = mom50_pp.loc[y_.index]
            b1, b0 = np.polyfit(x_, y_, 1)
            bs = []
            for _ in range(5000):
                yy = rng_re.choice(years, len(years), replace=True)
                idx = np.concatenate([year.index[year == v].values for v in yy])
                bs.append(np.polyfit(x_.loc[idx], y_.loc[idx], 1))
            bs = np.array(bs)
            mech[SHORT[m]] = dict(slope=b1, slope_lo=np.percentile(bs[:, 0], 2.5), slope_hi=np.percentile(bs[:, 0], 97.5),
                                  icpt=b0, icpt_lo=np.percentile(bs[:, 1], 2.5), icpt_hi=np.percentile(bs[:, 1], 97.5),
                                  r2=np.corrcoef(x_, y_)[0, 1] ** 2)
        mech = pd.DataFrame(mech).T
        print(f"review_extras stream replayed in {time.time() - t0:.0f} s")
        ref_re = json.load(open(EXP / "results" / "analysis" / "review_extras.json"))
        gap_yc = max(abs(yc.loc[(r, k), f] - ref_re["year_cluster"][r][k][{"p_years": "wilcoxon_years_p"}.get(f, f)])
                     for r, k in yc.index for f in ("mean", "lo", "hi", "p_years"))
        print(f"year-cluster results, max |notebook - review_extras.json|: {gap_yc:.1e}")
        print(yc.loc["SHAPED"].astype(float).round(3))
        '''
    ),
    code(
        r'''
        y_ret, y_dd = yc.loc[("SHAPED", "total_return")], yc.loc[("SHAPED", "max_drawdown")]
        reg.check("P_ret_ylo", y_ret.lo); reg.check("P_ret_yhi", y_ret.hi)
        reg.check("P_dd_yearp", y_dd.p_years); reg.check("P_dd_ylo", y_dd.lo); reg.check("P_dd_yhi", y_dd.hi)

        # Sharpe ratio at a zero risk-free rate, as sharpe_zero_rf.py
        ag["sharpe0"] = np.where(ag.annual_volatility > 0, ag.annual_return / ag.annual_volatility.where(ag.annual_volatility > 0, 1), 0.0)
        w0 = ag.groupby(["fold", "mode"]).sharpe0.mean().unstack()
        z0 = pd.DataFrame([dict(mode=m, diff=(w0[m] - w0["raw_return"]).mean(),
                                p=stats.wilcoxon(w0[m] - w0["raw_return"]).pvalue) for m in w0.columns if m != "raw_return"])
        z0 = z0.sort_values("p").reset_index(drop=True)
        z0["p_holm"] = np.maximum.accumulate([min(1, p * (len(z0) - i)) for i, p in enumerate(z0.p)])
        z0 = z0.set_index("mode")
        print(z0.round(4))
        reg.check("P_rf0_dd", z0.loc["drawdown_only", "diff"]); reg.check("P_rf0_dd_p", z0.loc["drawdown_only", "p"])
        reg.check("P_rf0_dsr", z0.loc["differential_sharpe", "diff"])
        reg.check("P_rf0_dsr_holm", z0.loc["differential_sharpe", "p_holm"])
        reg.check("P_rf0_dsr_p", z0.loc["differential_sharpe", "p"])
        reg.check_text("Rb_rf0", z0.loc["drawdown_only", "p"] > 0.05 and z0.loc["differential_sharpe", "p"] < 0.05
                       and z0.loc["differential_sharpe", "p_holm"] >= 0.05,
                       detail=f"DD p {z0.loc['drawdown_only', 'p']:.3f}; DSR p {z0.loc['differential_sharpe', 'p']:.4f}, "
                              f"Holm {z0.loc['differential_sharpe', 'p_holm']:.4f}")
        trading = ag[ag.collapsed == 0]
        print(f"trading agents: mean Sharpe at 2% rf {trading.sharpe_ratio.mean():+.3f}, at zero rf {trading.sharpe0.mean():+.3f}")
        reg.check_sign("P_trading_neg_sharpe", trading.sharpe_ratio.mean(), detail="mean over all trading agents")
        reg.check_sign("P_trading_pos_sharpe0", trading.sharpe0.mean(), detail="mean over all trading agents")
        '''
    ),
    bi(
        "### 只看有交易的代理人\n\n"
        "定義寫在 `expansion/trading_only.py`：每個資產-年度與獎勵，對沒有崩潰的種子取平均；"
        "兩個獎勵在雙方都有交易種子的資產-年度上配對；區間是對資產-年度的 5,000 次拔靴，"
        "亂數為 `default_rng(20261204)`，依 DSR、DD、SHAPED 的順序抽。下一格照同樣順序重播這條亂數串流，"
        "再和該程式寫出的 `trading_only.csv` 比對。這是選擇過的樣本（只留下有交易的代理人），所以只是補充檢查。",
        "### Trading agents only\n\n"
        "The definition is in `expansion/trading_only.py`: for each asset-year and reward, average over the seeds "
        "that did not collapse; pair two rewards over the asset-years in which both have a trading seed; the "
        "interval is a 5,000-draw bootstrap over asset-years with `default_rng(20261204)`, drawn in the order DSR, "
        "DD, SHAPED. The next cell replays that random stream in the same order and compares the result with the "
        "`trading_only.csv` the script writes. This is a selected sample (only agents that traded), so it is a "
        "supplementary check only."
    ),
    code(
        r'''
        wt = trading.groupby(["fold", "mode"])[["sharpe_ratio", "total_return"]].mean()
        rng_tr = np.random.default_rng(20261204)
        tr_rows = {}
        for key, m, c, sc in [("dsr", "differential_sharpe", "sharpe_ratio", 1), ("dd", "drawdown_only", "sharpe_ratio", 1),
                              ("shaped", "momentum_shaped", "total_return", 100)]:
            w_ = wt[c].unstack()
            d = ((w_[m] - w_["raw_return"]) * sc).dropna()
            b = d.values[rng_tr.integers(0, len(d), (5000, len(d)))].mean(1)
            tr_rows[key] = dict(n_asset_years=len(d), mean=d.mean(), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5))
        tr_rows = pd.DataFrame(tr_rows).T
        ref_tr = pd.read_csv(EXP / "results" / "analysis" / "trading_only.csv").set_index("key")
        print(tr_rows.round(3))
        gap_tr = np.abs(tr_rows[["mean", "lo", "hi"]].values.astype(float)
                        - ref_tr.loc[tr_rows.index, ["mean_diff", "ci_lo", "ci_hi"]].values).max()
        print("max |notebook - trading_only.csv|:", gap_tr)
        for key in ("dsr", "dd", "shaped"):
            reg.check(f"P_tr_{key}", tr_rows.loc[key, "mean"])
            reg.check(f"P_tr_{key}_lo", tr_rows.loc[key, "lo"])
            reg.check(f"P_tr_{key}_hi", tr_rows.loc[key, "hi"])
        '''
    ),
    # ------------------------------------------------------------------ K4
    unit(12, "K4", "機制：代理人學到的是法則", "Mechanism: the agent learns the rule",
         "`mechanism.py`, `review_extras.py` (parts 4-5), `make_figures_v2.py` (Fig. 4)",
         "Moskowitz, Ooi and Pedersen (2012)", "K3", "K3"),
    bi(
        "## 原理\n\n"
        "K3 顯示塑形沒有帶來更高的報酬，但沒說為什麼。若塑形的代理人學到的其實就是 50% 動能法則本身，"
        "它的報酬就只會跟著法則走：法則好的年度好、法則差的年度差，而法則在 2010–2025 年平均幾乎不賺錢。"
        "本單元用三種方式檢查這個說法：持倉一致率、報酬的等級相關，以及報酬對法則報酬的迴歸。\n\n"
        "## 公式\n\n"
        f"每種獎勵在資產-年度上的迴歸 {F_REG}；若代理人等於法則，$\\beta = 1$、$\\alpha = 0$。"
        f"塑形相對 RAW 的優勢對動能擇時價值的迴歸 {F_ADV}。\n\n"
        "## 演算法\n\n"
        "1. 一致率與曝險取自 I1 的表 1。\n"
        "2. Spearman 相關與第二個迴歸照 `mechanism.py`：斜率區間用資產-年度拔靴，亂數 `default_rng(1)`。\n"
        "3. 第一個迴歸的區間是 K3 已重播的年度群集拔靴（`review_extras.py` 第 4 部分）。\n"
        "4. 種子間離散度：每個資產-年度內 10 個種子總報酬的標準差，再平均。\n\n"
        "## 程式設計邏輯\n\n"
        "迴歸用 `np.polyfit(x, y, 1)`，它回傳的順序是先斜率後截距；`np.linalg.lstsq` 則依設計矩陣欄位順序回傳。"
        "兩個研究腳本各用一種，下面照抄，以免把斜率與截距對調。",
        "## Principle\n\n"
        "K3 shows that shaping brings no higher return, but not why. If the shaped agents have in fact learned the "
        "50% momentum rule itself, their returns can only follow the rule: good in years the rule does well, bad "
        "when it does badly, and the rule earned almost nothing on average over 2010-2025. This unit checks that "
        "account three ways: agreement of positions, rank correlation of returns, and a regression of returns on "
        "the rule's return.\n\n"
        "## Formulas\n\n"
        f"For each reward, over asset-years, {F_REG}; an agent identical to the rule has $\\beta = 1$ and "
        f"$\\alpha = 0$. The advantage of shaping over RAW regressed on the value of momentum timing: {F_ADV}.\n\n"
        "## Algorithm\n\n"
        "1. Agreement and exposure come from I1's Table 1.\n"
        "2. The Spearman correlations and the second regression follow `mechanism.py`: the slope interval is an "
        "asset-year bootstrap with `default_rng(1)`.\n"
        "3. The intervals of the first regression are the year-cluster bootstrap already replayed in K3 (part 4 of "
        "`review_extras.py`).\n"
        "4. Seed dispersion: the standard deviation of total return across the ten seeds of each asset-year, "
        "averaged.\n\n"
        "## Program logic\n\n"
        "The regressions use `np.polyfit(x, y, 1)`, which returns the slope first and the intercept second, while "
        "`np.linalg.lstsq` returns coefficients in the order of the design-matrix columns. Each research script "
        "uses one of them; the code below copies each as written so slope and intercept are never swapped."
    ),
    code(
        r'''
        for fid, m, c in [("K_expo_shaped", "momentum_shaped", "exposure"), ("K_expo_raw", "raw_return", "exposure"),
                          ("K_agree_shaped", "momentum_shaped", "agree_mom50"), ("K_agree_raw", "raw_return", "agree_mom50"),
                          ("A_agree", "momentum_shaped", "agree_mom50"), ("I_agree_shaped", "momentum_shaped", "agree_mom50"),
                          ("I_agree_raw", "raw_return", "agree_mom50"), ("K_pbrs_agree", "potential_based", "agree_mom50")]:
            reg.check(fid, t1v(m, c)[0])

        wret = wide["total_return"]
        rho_s, p_s = stats.spearmanr(bw["mom50"].values, wret["momentum_shaped"].values)
        rho_r = stats.spearmanr(bw["mom50"].values, wret["raw_return"].values)[0]
        print(f"Spearman(rule return, SHAPED return) = {rho_s:.3f}, p = {p_s:.1e}; with RAW returns {rho_r:.3f}")
        for fid in ("K_rho", "A_rho", "I_rho"):
            reg.check(fid, rho_s)
        reg.check_text("K_rho_p", p_s < 1e-27, detail=f"p = {p_s:.2e}")
        reg.check("K_rho_raw", rho_r)
        print(mech.astype(float).round(3))
        s_ = mech.loc["SHAPED"]
        reg.check("K_slope", s_.slope); reg.check("K_slope_lo", s_.slope_lo); reg.check("K_slope_hi", s_.slope_hi)
        reg.check("K_icpt", s_.icpt); reg.check("K_icpt_lo", s_.icpt_lo); reg.check("K_icpt_hi", s_.icpt_hi)
        reg.check("K_r2", s_.r2)
        reg.check("K_raw_slope", mech.loc["RAW", "slope"]); reg.check("K_raw_r2", mech.loc["RAW", "r2"])
        reg.check("K_pbrs_slope", mech.loc["PBRS", "slope"])
        reg.check("K_rule", bw["mom50"].mean() * 100)
        reg.check_text("I_rule_zero", abs(bw["mom50"].mean() * 100) < 1, detail=f"{bw['mom50'].mean() * 100:.2f}%")
        reg.check_text("Dc_diag", round(t1v("momentum_shaped", "agree_mom50")[0]) == 77 and round(s_.slope, 2) == 0.69
                       and s_.icpt_lo <= 0 <= s_.icpt_hi)
        reg.check_count("Fg4_caption", cells_n.min())
        '''
    ),
    code(
        r'''
        # mechanism.py: advantage of shaping on the value of momentum timing, asset-year bootstrap with default_rng(1)
        rng_mech = np.random.default_rng(1)
        x_adv = (bw["mom50"] - bw["bh50"]).values
        y_adv = (wret["momentum_shaped"] - wret["raw_return"]).values
        X_ = np.c_[np.ones(len(x_adv)), x_adv]
        b_adv = np.linalg.lstsq(X_, y_adv, rcond=None)[0]
        bs_adv = []
        for _ in range(5000):
            i_ = rng_mech.integers(0, len(x_adv), len(x_adv))
            bs_adv.append(np.linalg.lstsq(X_[i_], y_adv[i_], rcond=None)[0][1])
        rho_a, p_a = stats.spearmanr(x_adv, y_adv)
        print(f"advantage slope {b_adv[1]:.3f} [{np.percentile(bs_adv, 2.5):.3f}, {np.percentile(bs_adv, 97.5):.3f}], "
              f"Spearman {rho_a:.3f}, p {p_a:.3f}")
        reg.check("K_adv_slope", b_adv[1]); reg.check("K_adv_lo", np.percentile(bs_adv, 2.5))
        reg.check("K_adv_hi", np.percentile(bs_adv, 97.5))
        reg.check("K_adv_rho", rho_a); reg.check("K_adv_p", p_a)

        sd_seed = ag.groupby(["fold", "mode"]).total_return.std().unstack() * 100
        d_sd = sd_seed["momentum_shaped"] - sd_seed["raw_return"]
        p_sd = stats.wilcoxon(d_sd).pvalue
        print(f"within-cell SD of total return: SHAPED {sd_seed['momentum_shaped'].mean():.2f}, RAW {sd_seed['raw_return'].mean():.2f}, "
              f"Wilcoxon p {p_sd:.4f}")
        reg.check("K_sd_shaped", sd_seed["momentum_shaped"].mean()); reg.check("K_sd_raw", sd_seed["raw_return"].mean())
        reg.check("K_sd_p", p_sd)

        fig, ax = plt.subplots(figsize=(5, 4))
        xr = bw["mom50"].values * 100
        for m, mk in (("momentum_shaped", "o"), ("raw_return", "x")):
            ax.scatter(xr, wret[m].values * 100, s=14, marker=mk, label=SHORT[m], alpha=0.8)
        xx = np.linspace(xr.min(), xr.max(), 2)
        ax.plot(xx, s_.icpt + s_.slope * xx, "k-", lw=1, label=f"SHAPED fit, slope {s_.slope:.2f}")
        ax.plot(xx, xx, "k:", lw=1, label="45-degree line")
        ax.set_xlabel("50% momentum rule, total return (%)")
        ax.set_ylabel("agent total return (%), mean of ten agents")
        ax.set_title("Per asset-year returns against the rule")
        ax.legend(fontsize=7); plt.tight_layout(); plt.show()
        '''
    ),
]
