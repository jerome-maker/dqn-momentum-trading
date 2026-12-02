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
        "「成交量約放大四倍」的比率取決於比較窗口的長短，所以下一格把幾種窗口都列出來。",
        "### The 0050.TW split-adjustment defect\n\n"
        "The next cell prints the close and volume around 2 January 2014, the 2009 daily moves beyond +-7%, and any "
        "day after cleaning (from 2014-01-02) that still exceeds the limit in force at the time. The \"roughly "
        "fourfold\" volume ratio depends on the comparison window, so the cell lists several windows."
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
        # the experimental panel, exactly as data_fetch.py builds clean_close_panel.pkl
        panel = {tk: (raw[tk].Close[raw[tk].index >= "2014-01-02"] if tk == "0050.TW" else raw[tk].Close)
                 for tk in TICKERS}
        print({tk: (str(c.index[0].date()), len(c)) for tk, c in panel.items()})
        '''
    ),
    bi(
        "### 重現檢查\n\n"
        "幾個需要說明的地方：\n\n"
        "- 稿件說六條序列下載自 2004-01-02（GLD 自上市日起），但 0050 在 Yahoo 的資料從 2009-01-02 才開始，稿件沒有交代。\n"
        "- 「2009 年有十一筆超過 ±7% 的日報酬」：依字面規則（$\\lvert r_t \\rvert > 0.07$）數到的筆數印在上一格。\n"
        "- 「2014-01-02 以後沒有任何日報酬突破漲跌幅限制」：上一格以當日適用的限制檢查。\n"
        "- 「其他五檔的最大日變動都落在 2008 年 10 月」：逐檔檢查最大日變動的月份。",
        "### Reproduction checks\n\n"
        "Points that need a word:\n\n"
        "- The manuscript says the series were downloaded from 2 January 2004 (GLD from inception), but Yahoo's "
        "0050.TW series starts only on 2 January 2009, which the manuscript does not say.\n"
        "- \"2009 contains eleven daily moves beyond +-7%\": the count under the literal rule "
        "($\\lvert r_t \\rvert > 0.07$) is printed in the cell above.\n"
        "- \"After 2 January 2014 no daily move breaches the price limit\": the cell above checks each day against "
        "the limit in force on that day.\n"
        "- \"The other five series have their largest daily moves in October 2008\": checked file by file."
    ),
    code(
        r'''
        reg.check_count("D_n_etfs", len(TICKERS))
        reg.check_count("A_n_etfs", len(TICKERS))
        firsts = {tk: str(raw[tk].index[0].date()) for tk in TICKERS}
        reg.check_text("D_first", all(firsts[tk] == "2004-01-02" for tk in ["SPY", "EWA", "EZA", "EWJ"]),
                       note=f"0050.TW starts {firsts['0050.TW']} (Yahoo), not stated in the manuscript")
        reg.check_text("D_last", all(str(raw[tk].index[-1].date()) == "2026-06-22" for tk in TICKERS))
        reg.check_text("D_gld_first", firsts["GLD"] == "2004-11-18")
        reg.check_text("D_split_date", str(r_tw.abs().idxmax().date()) == "2014-01-02",
                       detail="largest absolute 0050.TW return in the raw file")
        reg.check("D_price_before", tw.Close.iloc[i - 1])
        reg.check("D_price_after", tw.Close.iloc[i])
        reg.check_text("D_volume_x4", 3 <= vol_ratio["250d mean"] <= 5,
                       note="design inferred: ratio depends on the window -- "
                            + ", ".join(f"{k} {v:.1f}" for k, v in vol_ratio.items()))
        reg.check_count("D_2009_moves", len(big09))
        reg.check_count("D_0050_days", len(panel["0050.TW"]))
        reg.check_text("D_0050_clean", len(breach) == 0,
                       detail="; ".join(f"{d.date()} {x:+.2%}" for d, x in breach.items()) or "none")
        others = aud.loc[["SPY", "EWA", "EZA", "EWJ", "GLD"]]
        reg.check_text("D_others_clean", (others.dup_dates == 0).all() and (others.max_gap_days <= 5).all()
                       and (others.nonpos == 0).all())
        months = {tk: str(d)[:7] for tk, d in others.date_of_max.items()}
        reg.check_text("D_oct2008", all(m == "2008-10" for m in months.values()),
                       detail=", ".join(f"{k} {v}" for k, v in months.items()))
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
