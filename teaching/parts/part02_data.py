# -*- coding: utf-8 -*-
"""Unit 1 [F1] Data and audit; Unit 2 [F2] Walk-forward asset-years."""
from parts._helpers import bi, code, unit

CELLS = [
    unit(1, "F1", "資料與資料稽核", "Data and data audit", "`expansion/data_fetch.py`, `data_fingerprint.py`",
         "Yahoo Finance adjusted closes", "（根節點）", "(root)"),
    bi(
        "## 原理\n\n"
        "這是根節點：後面每個數字都從這六條價格序列算出。用免費資料做研究，第一件事不是建模，而是稽核資料，"
        "因為一個還原（adjustment）錯誤會被模型當成真實的市場訊號。稿件 4.1 節報告了一個這樣的缺陷："
        "0050 的 2025 年一拆四只往回還原到 2014-01-02，於是那一天的價格從約 37 跌到約 9；"
        "對一個看動能的代理人而言，這是一次 −75% 的「崩盤」。\n\n"
        "## 公式\n\n"
        "日報酬 $r_t = p_t / p_{t-1} - 1$。稽核規則：(1) 重複日期數為 0；(2) 相鄰交易日最大間隔 5 個日曆天以內；"
        "(3) 價格皆為正；(4) 臺股 ETF 的日報酬不得超過漲跌幅限制 $\\lvert r_t \\rvert \\le L$。"
        "臺灣證交所的漲跌幅限制在 2015-06-01 以前是 7%，之後是 10%；稿件只提到 7%。\n\n"
        "## 演算法\n\n"
        "1. 讀入下載的 CSV（完整精度），以 SHA-256 與數值指紋比對 `price_data_fingerprint.csv`。\n"
        "2. 逐檔計算稽核統計量。\n"
        "3. 依 `data_fetch.py` 的規則建立實驗用面板：0050 只用 2014-01-02 以後，其他五檔全期間。\n\n"
        "## 程式設計邏輯\n\n"
        "指紋同時記錄檔案雜湊與「與格式無關」的數值（列數、首末日、首末價、價格總和）。"
        "雜湊不同但數值相同，代表只是 CSV 格式不同；數值也不同，代表 Yahoo 修訂了還原價格，後面的數字可能隨之改變。",
        "## Principle\n\n"
        "This is the root: every later number is computed from these six price series. With free data the first "
        "job is not modelling but auditing, because an adjustment error is read by the model as a real market "
        "signal. Section 4.1 reports one such defect: the adjustment for 0050.TW's 2025 four-for-one split reaches "
        "back only to 2 January 2014, so on that day the price falls from about 37 to about 9 -- to a momentum "
        "agent, a -75% crash.\n\n"
        "## Formulas\n\n"
        "Daily return $r_t = p_t / p_{t-1} - 1$. Audit rules: (1) no duplicate dates; (2) consecutive trading days "
        "at most 5 calendar days apart; (3) all prices positive; (4) for the Taiwan ETF, no daily return beyond the "
        "price limit, $\\lvert r_t \\rvert \\le L$. The Taiwan Stock Exchange limit was 7% before 1 June 2015 and "
        "10% after; the manuscript mentions only 7%.\n\n"
        "## Algorithm\n\n"
        "1. Read the downloaded CSV files (full precision) and compare them with `price_data_fingerprint.csv`, "
        "both by SHA-256 and by numeric fingerprint.\n"
        "2. Compute the audit statistics for each file.\n"
        "3. Build the experimental panel with the rule of `data_fetch.py`: 0050.TW from 2014-01-02 only, the other "
        "five over the whole period.\n\n"
        "## Program logic\n\n"
        "The fingerprint records both a file hash and values that do not depend on formatting (row count, first and "
        "last date, first and last close, sum of closes). A different hash with identical values means only the CSV "
        "formatting differs; different values mean Yahoo has revised its adjusted prices, and later numbers may "
        "change with them."
    ),
    code(
        r'''
        import hashlib

        DATA = EXP / "data"
        TICKERS = ["0050.TW", "SPY", "EWA", "EZA", "EWJ", "GLD"]
        fname = lambda tk: f"{tk.replace('.', '_')}_2004-01-02_2026-06-23.csv"
        raw = {tk: pd.read_csv(DATA / fname(tk), parse_dates=["Date"], index_col="Date") for tk in TICKERS}

        fp = pd.read_csv(DATA / "price_data_fingerprint.csv").set_index("file")
        rows = []
        for tk in TICKERS:
            f, d = fname(tk), raw[tk]
            ref = fp.loc[f]
            rows.append(dict(ticker=tk, first=d.index[0].date(), last=d.index[-1].date(), rows=len(d),
                             sha256_same=hashlib.sha256((DATA / f).read_bytes()).hexdigest() == ref.sha256,
                             values_same=(len(d) == ref.rows) and abs(d.Close.sum() - ref.sum_close) < 1e-3
                                         and abs(d.Close.iloc[-1] - ref.last_close) < 1e-5))
        overview = pd.DataFrame(rows).set_index("ticker")
        overview
        '''
    ),
    code(
        r'''
        def audit(close):
            r = close.pct_change().dropna()
            gaps = close.index.to_series().diff().dt.days.dropna()
            return dict(dup_dates=int(close.index.duplicated().sum()), max_gap_days=int(gaps.max()),
                        nonpos=int((close <= 0).sum()), max_abs_ret=round(float(r.abs().max()), 4),
                        date_of_max=r.abs().idxmax().date())

        aud = pd.DataFrame({tk: audit(raw[tk].Close) for tk in TICKERS}).T
        aud
        '''
    ),
    bi(
        "### 0050 的分割還原缺陷\n\n"
        "下一格印出 2014-01-02 前後的收盤價與成交量、2009 年超過 ±7% 的日報酬，以及清理後（2014-01-02 起）仍超過當時漲跌幅限制的日子。"
        "成交量的倍數取決於比較窗口的長短，所以下一格把幾種窗口都列出來。",
        "### The 0050.TW split-adjustment defect\n\n"
        "The next cell prints the close and volume around 2 January 2014, the 2009 daily moves beyond +-7%, and any "
        "day after cleaning (from 2014-01-02) that still exceeds the limit in force at the time. The volume "
        "ratio depends on the comparison window, so the cell lists several windows."
    ),
    code(
        r'''
        tw = raw["0050.TW"]
        r_tw = tw.Close.pct_change()
        i = tw.index.get_loc(pd.Timestamp("2014-01-02"))
        print("close 2013-12-31 -> 2014-01-02:", round(tw.Close.iloc[i - 1], 2), "->", round(tw.Close.iloc[i], 2),
              f"({r_tw.iloc[i]:+.1%})")
        vol_ratio = {f"{w}d mean": tw.Volume.iloc[i:i + w].mean() / tw.Volume.iloc[i - w:i].mean() for w in (5, 20, 60, 250)}
        print("volume after / before:", {k: round(v, 2) for k, v in vol_ratio.items()})

        big09 = r_tw["2009"][r_tw["2009"].abs() > 0.07]
        print(f"\n2009 daily moves beyond +-7%: {len(big09)}")
        print(big09.round(4).to_string())

        # Taiwan's price limit: 7% until 2015-05-29, 10% from 2015-06-01
        limit = pd.Series(np.where(r_tw.index < pd.Timestamp("2015-06-01"), 0.07, 0.10), index=r_tw.index)
        after = r_tw["2014-01-03":]
        breach = after[after.abs() > limit["2014-01-03":] + 1e-9]
        print("\nafter 2014-01-02, moves beyond the limit in force that day:")
        print(breach.round(4).to_string() if len(breach) else "  none")
        print("after 2014-01-02, moves beyond 7% (any date):", int((after.abs() > 0.07).sum()))
        '''
    ),
    code(
        r'''
        # the experimental panel, exactly as data_fetch.py builds clean_close_panel.pkl:
        # 0050.TW from 2014-01-02, with Yahoo's adjustment break on an ex-dividend date corrected
        # (the TWSE ex-dividend table is examined in the next section)
        def fix_exdividend_breaks(c, ex, tol=0.001):
            r = c.pct_change(); fixes = []
            for d, row in ex.iterrows():
                if d in c.index and d > c.index[0] and abs(r.loc[d] - row.total_return) > tol:
                    k = (1 + r.loc[d]) / (1 + row.total_return)   # ratio of the two gross returns
                    c = c.where(c.index >= d, c * k)               # scale earlier prices; later ones unchanged
                    fixes.append((d, float(r.loc[d]), float(row.total_return), float(k)))
            return c, fixes

        ex_tw = pd.read_csv(EXP / "data" / "twse_0050_exdividend.csv", parse_dates=["date"]).set_index("date")
        panel = {tk: raw[tk].Close for tk in TICKERS}
        panel["0050.TW"], fixes = fix_exdividend_breaks(raw["0050.TW"].Close[raw["0050.TW"].index >= "2014-01-02"], ex_tw)
        for d, ry, rt, k in fixes:
            print(f"0050.TW {d.date()}: adjusted {ry:+.4f} vs dividend-inclusive {rt:+.4f}; earlier prices x {k:.6f}")
        print({tk: (str(c.index[0].date()), len(c)) for tk, c in panel.items()})
        '''
    ),
    bi(
        "### 重現檢查\n\n"
        "- 起始日：稿件說四檔 ETF 自 2004-01-02、GLD 自上市日（2004-11-18）起，0050 在 Yahoo 的資料自 2009-01-02 起。\n"
        "- 「2009 年有十三筆超過 ±7% 的日報酬」：依字面規則（$\\lvert r_t \\rvert > 0.07$）數到的筆數印在上一格。\n"
        "- 成交量：稿件寫的是 2014-01-02 之後 250 個交易日的平均成交量相對於之前 250 個交易日的倍數；上一格也列出其他窗口供對照。\n"
        "- 「2014-01-02 以後，除了一個除息日，沒有日報酬突破當日適用的漲跌幅」：上一格以當日適用的限制檢查；"
        "那個除息日在下一段與證交所資料核對。\n"
        "- 「其他五檔中，四檔的最大日變動落在 2008 年 10 月，GLD 落在 2008 年 9 月」：逐檔檢查。",
        "### Reproduction checks\n\n"
        "- Start dates: the manuscript says four ETFs start on 2 January 2004, GLD at its inception (18 November "
        "2004), and Yahoo's 0050.TW series on 2 January 2009.\n"
        "- \"2009 contains thirteen daily moves beyond +-7%\": the count under the literal rule "
        "($\\lvert r_t \\rvert > 0.07$) is printed in the cell above.\n"
        "- Volume: the manuscript gives the mean volume over the 250 trading days after 2 January 2014 relative to "
        "the 250 days before; the cell above also lists other windows for comparison.\n"
        "- \"After 2 January 2014, apart from one ex-dividend date, no daily move breaches the price limit in "
        "force\": the cell above checks each day against that day's limit; the ex-dividend date is checked "
        "against exchange data in the next section.\n"
        "- \"Four of the other five series have their largest daily move in October 2008, GLD in September "
        "2008\": checked file by file."
    ),
    code(
        r'''
        reg.check_count("D_n_etfs", len(TICKERS))
        reg.check_count("A_n_etfs", len(TICKERS))
        firsts = {tk: str(raw[tk].index[0].date()) for tk in TICKERS}
        reg.check_text("D_first", all(firsts[tk] == "2004-01-02" for tk in ["SPY", "EWA", "EZA", "EWJ"])
                       and firsts["0050.TW"] == "2009-01-02", detail=str(firsts))
        reg.check_text("D_last", all(str(raw[tk].index[-1].date()) == "2026-06-22" for tk in TICKERS))
        reg.check_text("D_gld_first", firsts["GLD"] == "2004-11-18")
        reg.check_text("D_split_date", str(r_tw.abs().idxmax().date()) == "2014-01-02",
                       detail="largest absolute 0050.TW return in the raw file")
        reg.check("D_price_before", tw.Close.iloc[i - 1])
        reg.check("D_price_after", tw.Close.iloc[i])
        reg.check("D_volume_x4", vol_ratio["250d mean"])
        reg.check_count("D_2009_moves", len(big09))
        reg.check_count("D_0050_days", len(panel["0050.TW"]))
        others = aud.loc[["SPY", "EWA", "EZA", "EWJ", "GLD"]]
        reg.check_text("D_others_clean", (others.dup_dates == 0).all() and (others.max_gap_days <= 5).all()
                       and (others.nonpos == 0).all())
        months = {tk: str(d)[:7] for tk, d in others.date_of_max.items()}
        reg.check_text("D_oct2008", months == {"SPY": "2008-10", "EWA": "2008-10", "EZA": "2008-10", "EWJ": "2008-10",
                                              "GLD": "2008-09"},
                       detail=", ".join(f"{k} {v}" for k, v in months.items()))
        '''
    ),
    bi(
        "### 與證交所資料核對：除息日與交易日曆\n\n"
        "還原價格把配息加回去，所以除息日的還原報酬應等於含息報酬："
        f"$r^{{\\mathrm{{tot}}}}_t = (P_t + D_t) / P_{{t-1}} - 1$，其中 $P$ 是證交所未還原收盤價、$D$ 是每單位現金股利。"
        "`expansion/data_audit_twse.py` 從證交所開放資料（政府資料開放授權）下載 0050 的每日收盤價與除權息紀錄，"
        "寫成兩個小檔：除息日表 `twse_0050_exdividend.csv` 與交易日清單 `twse_0050_sessions.csv`。"
        "下一格把它們和 Yahoo 檔比對：逐一除息日比較還原報酬與含息報酬，再比較兩邊的交易日。"
        "證交所的數字來自這兩個存檔，沒有在筆記本裡重新下載（證交所會限制自動化請求的頻率）。\n\n"
        "比對結果有一個除息日（2014-10-24）的還原報酬和含息報酬差了將近 8 個百分點，是 Yahoo 還原序列的斷點。"
        "實驗用的面板（上一節建立）已經修正它：把該日之前的所有價格乘上兩個總報酬的比值 "
        "$k = (1 + r^{\\mathrm{Yahoo}}_t) / (1 + r^{\\mathrm{tot}}_t)$，"
        "於是該日報酬等於含息報酬，該日及之後的價格不變。之所以調整較早的價格而不是較晚的，"
        "是因為狀態特徵含有價格水準 $\\log(p/100)$，保留近期價格可以讓所有測試年度的輸入完全不變。"
        "下一格同時檢查原始檔與修正後的面板。",
        "### Checking against the Taiwan Stock Exchange: ex-dividend dates and the trading calendar\n\n"
        "An adjusted price adds the dividend back, so on an ex-dividend date the adjusted return should equal the "
        "dividend-inclusive return "
        f"$r^{{\\mathrm{{tot}}}}_t = (P_t + D_t) / P_{{t-1}} - 1$, where $P$ is the exchange's unadjusted close and $D$ "
        "the cash dividend per unit. `expansion/data_audit_twse.py` downloads 0050's daily closes and ex-rights "
        "records from TWSE open data (Open Government Data License) and writes two small files: the ex-dividend "
        "table `twse_0050_exdividend.csv` and the list of sessions `twse_0050_sessions.csv`. The next cell compares "
        "them with the Yahoo file: the adjusted return against the dividend-inclusive return on each ex-dividend "
        "date, and the two sets of trading dates. The exchange's figures come from these two stored files and are "
        "not downloaded again in the notebook (TWSE throttles automated requests).\n\n"
        "On one ex-dividend date (24 October 2014) the adjusted and dividend-inclusive returns differ by almost "
        "eight percentage points, an adjustment break in Yahoo's series. The experimental panel (built in the "
        "previous section) corrects it: every earlier price is multiplied by the ratio of the two gross returns, "
        "$k = (1 + r^{\\mathrm{Yahoo}}_t) / (1 + r^{\\mathrm{tot}}_t)$, so that the return on that day equals the "
        "dividend-inclusive one and prices from that day on are unchanged. Earlier rather than later prices are "
        "scaled because the state includes the price level $\\log(p/100)$; keeping recent prices fixed leaves the "
        "inputs of every test year exactly as they were. The next cell checks both the raw file and the corrected "
        "panel."
    ),
    code(
        r'''
        ex = pd.read_csv(EXP / "data" / "twse_0050_exdividend.csv", parse_dates=["date"]).set_index("date")
        sessions = pd.DatetimeIndex(pd.read_csv(EXP / "data" / "twse_0050_sessions.csv", parse_dates=["date"]).date)
        ex["yahoo_return"] = r_tw.reindex(ex.index)
        ex["gap"] = ex.yahoo_return - ex.total_return
        print(ex.round(4).to_string())
        ok_ex = ex.gap.abs() <= 0.001
        brk = ex.index[~ok_ex]
        print("\nex-dividend dates matching within 0.1 pp:", int(ok_ex.sum()), "of", len(ex), "| break:", list(brk.date))

        yd = panel["0050.TW"].index
        extra, missing = yd.difference(sessions), sessions.difference(yd)
        print("Yahoo days without a TWSE session:", len(extra), list(extra.date))
        print("  their returns:", r_tw.reindex(extra).round(6).unique())
        print("TWSE sessions missing in Yahoo:", len(missing), [f"{d.date()} {d.day_name()[:3]}" for d in missing])

        fd = pd.read_csv(EXP / "data" / "fold_definitions.csv", parse_dates=["train_start", "train_end", "test_start", "test_end"])
        f50 = fd[fd.ticker == "0050.TW"]
        d0 = pd.Timestamp("2014-10-24")
        in_train = f50[(f50.train_start <= d0) & (f50.train_end >= d0)].year.tolist()
        in_test = f50[(f50.test_start <= d0) & (f50.test_end >= d0)].year.tolist()
        halt = extra[extra.year == 2025]
        print("2014-10-24 lies in training windows of", in_train, "and test windows of", in_test,
              "| 2025 flat days:", list(halt.date))

        # the corrected panel used in the experiment
        p50 = panel["0050.TW"]; rp = p50.pct_change()
        raw50 = raw["0050.TW"].Close.reindex(p50.index)
        fix_ok = (rp.reindex(ex.index) - ex.total_return).abs() <= 0.001
        lim50 = pd.Series(np.where(rp.index < pd.Timestamp("2015-06-01"), 0.07, 0.10), index=rp.index)
        breach_fixed = rp[1:][rp[1:].abs() > lim50[1:] + 1e-9]
        later_same = bool(np.allclose(p50[p50.index >= d0], raw50[raw50.index >= d0], rtol=0, atol=0))
        earlier_ratio = (p50[p50.index < d0] / raw50[raw50.index < d0])
        print("corrected panel: ex-dividend dates matching within 0.1 pp:", int(fix_ok.sum()), "of", len(ex),
              "| moves beyond the limit in force:", len(breach_fixed),
              "| prices from 2014-10-24 unchanged:", later_same,
              f"| earlier prices x {earlier_ratio.min():.6f}..{earlier_ratio.max():.6f}")
        '''
    ),
    code(
        r'''
        reg.check_count("D_exdiv_n", len(ex))
        reg.check_count("D_exdiv_match", int(ok_ex.sum()))
        reg.check("D_1024_yahoo", ex.loc[d0, "yahoo_return"] * 100)
        reg.check("D_1024_total", ex.loc[d0, "total_return"] * 100)
        reg.check_text("D_0050_clean", list(breach.index) == [d0],
                       detail="; ".join(f"{d.date()} {x:+.2%}" for d, x in breach.items()) or "none")
        reg.check_text("D_break_one_fold", in_train == [2019] and not in_test)
        reg.check("D_fix_k", fixes[0][3] if len(fixes) == 1 else np.nan)
        reg.check_text("D_fix_clean", len(fixes) == 1 and fixes[0][0] == d0 and bool(fix_ok.all())
                       and len(breach_fixed) == 0 and later_same,
                       detail=f"{int(fix_ok.sum())}/{len(ex)} ex-dividend dates match; {len(breach_fixed)} limit breaches")
        reg.check_count("D_flat_days", len(extra))
        reg.check_text("D_flat_zero", bool((r_tw.reindex(extra) == 0).all()))
        reg.check_count("D_halt_days", len(halt))
        reg.check_text("D_halt_test", len(halt) > 0 and all(
            ((f50.test_start <= d) & (f50.test_end >= d) & (f50.year == 2025)).any() for d in halt))
        reg.check_count("D_missing_sessions", len(missing))
        reg.check_text("D_missing_sat", (missing.dayofweek == 5).sum() > len(missing) / 2,
                       detail=f"{(missing.dayofweek == 5).sum()} of {len(missing)} are Saturdays")
        '''
    ),
    # ------------------------------------------------------------------ F2
    unit(2, "F2", "滾動前推資產-年度", "Walk-forward asset-years", "`expansion/folds.py`",
         "Bailey et al. (2014) on backtest overfitting", "F1", "F1"),
    bi(
        "## 原理\n\n"
        "F1 給的是六條長序列，但一次回測只是一個市場狀態的一次抽樣：在一段上漲期表現好的獎勵設計，"
        "換一段時間可能毫無用處。滾動前推把每個資產切成許多獨立的「訓練五年、測試一年」，"
        "讓同一個設計在 87 個不同的市場-年度上接受檢驗，而且訓練永遠只用測試之前的資料。\n\n"
        "## 公式\n\n"
        "對資產 $j$ 與測試年 $y$，令 $\\tau$ 為 $y$ 年第一個交易日的位置。訓練窗口為 $[\\tau - 1200, \\tau - 1]$，"
        "測試序列為 $[\\tau - 30, \\tau_{\\mathrm{end}}]$；前 30 天只用來計算指標，不交易。\n\n"
        "## 演算法\n\n"
        "1. 對每個資產與每個測試年，以 `searchsorted` 找出 $\\tau$ 與下一年的起點。\n"
        "2. 確認 $\\tau \\ge 1200$（有足夠的訓練資料）。\n"
        "3. 切出訓練與測試序列，記錄日期。\n\n"
        "## 程式設計邏輯\n\n"
        "`folds.make_folds` 接受面板作為參數。這裡傳入 F1 剛從 CSV 重建的面板，"
        "再把結果和儲存庫裡的 `fold_definitions.csv` 比對：兩者相同，代表後面每個單元用的切分與研究時完全一樣。",
        "## Principle\n\n"
        "F1 gives six long series, but a single backtest is one draw from the space of market conditions: a reward "
        "design that does well in one rising period can be useless in another. Walk-forward evaluation cuts each "
        "asset into many separate train-five-years, test-one-year windows, so that the same design is tested on 87 "
        "different market-years, and training only ever uses data from before the test.\n\n"
        "## Formulas\n\n"
        "For asset $j$ and test year $y$, let $\\tau$ be the position of the first trading day of $y$. The training "
        "window is $[\\tau - 1200, \\tau - 1]$ and the test series is $[\\tau - 30, \\tau_{\\mathrm{end}}]$; the first "
        "30 days only feed the indicators and are not traded.\n\n"
        "## Algorithm\n\n"
        "1. For each asset and test year, find $\\tau$ and the start of the next year with `searchsorted`.\n"
        "2. Check that $\\tau \\ge 1200$ (enough training data).\n"
        "3. Cut the training and test series and record their dates.\n\n"
        "## Program logic\n\n"
        "`folds.make_folds` takes the panel as an argument. Passing it the panel F1 just rebuilt from the CSV files, "
        "and comparing the result with the repository's `fold_definitions.csv`, shows that every later unit uses "
        "exactly the split the study used."
    ),
    code(
        r'''
        folds = Fd.make_folds(panel)
        fdef = pd.DataFrame([{k: v for k, v in f.items() if k not in ("train", "test")} for f in folds])
        stored = pd.read_csv(DATA / "fold_definitions.csv")
        same = (fdef.astype(str).values == stored.astype(str).values).all()
        print("asset-years:", len(folds), "| identical to fold_definitions.csv:", same)
        print(fdef.groupby("ticker").agg(n=("year", "size"), first=("year", "min"), last=("year", "max"),
                                         min_days=("n_test", "min"), max_days=("n_test", "max")))
        '''
    ),
    code(
        r'''
        assert same
        reg.check_count("W_n", len(folds))
        reg.check_count("A_n_assetyears", len(folds))
        reg.check_count("W_train_len", {len(f["train"]) for f in folds}.pop())
        reg.check_count("I_train_days", Fd.TRAIN_LEN)
        reg.check_count("W_warmup", {len(f["test"]) - f["n_test"] for f in folds}.pop())
        reg.check_count("W_days_min", fdef.n_test.min())
        reg.check_count("W_days_max", fdef.n_test.max())
        yrs = fdef.groupby("ticker").year.agg(["min", "max"])
        reg.check_text("W_years", all((yrs.loc[t, "min"], yrs.loc[t, "max"]) == (2010, 2025) for t in ["SPY", "EWA", "EZA", "EWJ", "GLD"])
                       and (yrs.loc["0050.TW", "min"], yrs.loc["0050.TW", "max"]) == (2019, 2025))
        reg.check_text("A_period", fdef.year.min() == 2010 and fdef.year.max() == 2025)
        reg.check_text("W_no_overlap", all(pd.Timestamp(f["train_end"]) < pd.Timestamp(f["test_start"]) for f in folds),
                       detail="the 30 warm-up days do overlap the training window by design; they are not traded")
        '''
    ),
]
