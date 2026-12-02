# -*- coding: utf-8 -*-
"""Unit 3 [S1] State features; Unit 4 [S2] Trading environment."""
from parts._helpers import bi, code, unit

F_MOM = r"$M_n(t) = (p_t - p_{t-n}) / p_{t-n}$"
F_RSI = r"$\mathrm{RSI}(t) = 1 - 1/(1 + \bar G_t / \bar L_t)$"
F_EWM = r"$\mathrm{EMA}_s = \sum_{k=0}^{25} (1-\alpha)^k p_{t-1-k} / \sum_{k=0}^{25} (1-\alpha)^k$"
F_ALPHA = r"$\alpha = 2/(s+1)$"
F_MACD = r"$\mathrm{MACD}(t) = \mathrm{clip}((\mathrm{EMA}_{12} - \mathrm{EMA}_{26}) / (0.1 \cdot \mathrm{EMA}_{26}), -1, 1)$"
F_VOL = r"$\sigma_t = \sqrt{252} \cdot \mathrm{sd}(r_{t-19}, \dots, r_{t-1})$"
F_V = r"$V_t = c_t + q_t p_t$"
F_BUY = r"$q = 0.5 c (1-\kappa) / p_t$"
F_SELL = r"$c \leftarrow c + q p_t (1-\kappa)$"

CELLS = [
    unit(3, "S1", "狀態特徵", "State features", "`engine.market_features`, `MomentumEnvironment._get_state`",
         "Wilder (1978) RSI; Appel MACD", "F2", "F2"),
    bi(
        "## 原理\n\n"
        "F2 給了每個資產-年度的價格序列，但神經網路需要的是每天一個固定長度、尺度相近的向量。"
        "狀態把價格歷史壓縮成十個數：價格水準、三個期間的動能、RSI、MACD、目前持股與現金的比例、"
        "本回合累積報酬，以及近期波動度。前六個與最後一個只看市場，第 7 到 9 個看代理人自己的投資組合。\n\n"
        "## 公式\n\n"
        f"動能 {F_MOM}，$n \\in (5, 10, 20)$。RSI 用 $t-14$ 到 $t-1$ 這 14 個價格的 13 個日變動，"
        f"$\\bar G_t$ 與 $\\bar L_t$ 為平均漲幅與平均跌幅，{F_RSI}。"
        f"MACD 用 $t-26$ 到 $t-1$ 這 26 個價格的指數移動平均 {F_EWM}，{F_ALPHA}，"
        f"再取 {F_MACD}。波動度 {F_VOL}，即 $t$ 之前 19 個日報酬的年化標準差。\n\n"
        "## 演算法\n\n"
        "研究程式（以及原始筆記本）逐日用迴圈計算，每一天都對最近 26 個價格呼叫一次 pandas 的 `ewm`。"
        "下一格寫一個向量化版本：動能用位移陣列，RSI 用累積和，MACD 把 `ewm(adjust=True)` 寫成上面那個加權平均，"
        "以 `sliding_window_view` 一次算完所有窗口。\n\n"
        "## 程式設計邏輯\n\n"
        "要注意的細節：RSI、MACD 與波動度的窗口都**不含**當天價格 $p_t$（`prices[t-14:t]`），"
        "動能則含 $p_t$。所以「14 日 RSI」實際上用 13 個日變動。向量化版本若照教科書寫成含當天、結束於 $t$ 的窗口，"
        "結果會不同；與迴圈版逐位比對，才能確定兩者是同一個定義。",
        "## Principle\n\n"
        "F2 provides a price series per asset-year, but the network needs one fixed-length vector per day with "
        "comparable scales. The state compresses the price history into ten numbers: the price level, momentum over "
        "three horizons, RSI, MACD, the shares of the portfolio in the asset and in cash, the cumulative return of "
        "the episode, and recent volatility. Six of them and the last describe the market; numbers 7 to 9 describe "
        "the agent's own portfolio.\n\n"
        "## Formulas\n\n"
        f"Momentum {F_MOM}, $n \\in (5, 10, 20)$. RSI uses the 13 daily changes of the 14 prices from $t-14$ to "
        f"$t-1$, with average gain $\\bar G_t$ and average loss $\\bar L_t$: {F_RSI}. MACD uses exponential moving "
        f"averages of the 26 prices from $t-26$ to $t-1$, {F_EWM}, {F_ALPHA}, and then "
        f"{F_MACD}. Volatility {F_VOL}, the annualized standard deviation of the 19 daily returns before $t$.\n\n"
        "## Algorithm\n\n"
        "The research code (like the original notebook) loops over days and calls pandas `ewm` on the last 26 "
        "prices once per day. The next cell writes a vectorized version: momentum from shifted arrays, RSI from "
        "cumulative sums, and MACD by writing `ewm(adjust=True)` as the weighted mean above, evaluated for every "
        "window at once with `sliding_window_view`.\n\n"
        "## Program logic\n\n"
        "One detail matters: the RSI, MACD and volatility windows **exclude** the current price $p_t$ "
        "(`prices[t-14:t]`), while momentum includes $p_t$. The \"14-day RSI\" therefore uses 13 daily changes. A "
        "vectorized version written from the textbook, with a window that ends at $t$, would differ; reconciling it "
        "with the loop digit for digit is what shows that both are the same definition."
    ),
    code(
        r'''
        from numpy.lib.stride_tricks import sliding_window_view


        def features_vectorized(prices):
            """Same output as engine.market_features, without the per-day loop. Written for clarity."""
            p = np.asarray(prices, dtype=np.float64)
            T = len(p)
            F = np.zeros((T, 7))
            F[:, 0] = np.log(p / 100)
            for col, n in ((1, 5), (2, 10), (3, 20)):                 # momentum includes p_t
                F[n:, col] = (p[n:] - p[:-n]) / p[:-n]
            d = np.diff(p)                                             # d[k] = p[k+1] - p[k]
            cg = np.r_[0, np.cumsum(np.where(d > 0, d, 0))]
            cl = np.r_[0, np.cumsum(np.where(d < 0, -d, 0))]
            t = np.arange(14, T)                                       # window p[t-14:t] -> changes d[t-14 .. t-2]
            ag, al = (cg[t - 1] - cg[t - 14]) / 13, (cl[t - 1] - cl[t - 14]) / 13
            with np.errstate(divide="ignore", invalid="ignore"):
                rsi = np.where(al == 0, np.where(ag > 0, 1.0, 0.5), np.clip(1 - 1 / (1 + ag / al), 0, 1))
            F[:14, 4], F[14:, 4] = 0.5, rsi
            W = sliding_window_view(p, 26)[: T - 26]                   # W[t-26] = p[t-26:t]
            def ema(span):
                w = (1 - 2 / (span + 1)) ** np.arange(25, -1, -1)      # oldest ... newest
                return W @ w / w.sum()
            e12, e26 = ema(12), ema(26)
            F[26:, 5] = np.clip((e12 - e26) / e26 / 0.1, -1, 1)
            V = sliding_window_view(p, 20)[: T - 20]                   # V[t-20] = p[t-20:t]
            F[20:, 6] = np.std(np.diff(V, axis=1) / V[:, :-1], axis=1) * np.sqrt(252)
            return F


        f0 = folds[0]
        for name, series in (("train window", f0["train"]), ("test series", f0["test"])):
            loop, vec = E.market_features(series), features_vectorized(series)
            print(f"{f0['ticker']} {f0['year']} {name}: max |loop - vectorized| = {np.abs(loop - vec).max():.1e}")
        '''
    ),
    bi(
        "兩者的差異在 $10^{-15}$ 左右，來自浮點數加總順序不同（`np.mean` 對 13 個數直接相加，累積和則是相減）。"
        "以下所有計算仍用研究程式的迴圈版，因為它才是訓練時真正用的；向量化版本只用來說明公式。\n\n"
        "下一格對 87 個訓練窗口與 87 個測試序列計算特徵（約一分鐘），並做一個前視偏誤（look-ahead）檢查："
        "把某一天之後的價格全部改掉，那一天以前的特徵必須完全不變。",
        "The two differ at around $10^{-15}$, from the order of floating-point summation (`np.mean` adds 13 numbers "
        "directly; the cumulative sum subtracts). Everything below still uses the research code's loop, because "
        "that is what training actually used; the vectorized version only explains the formulas.\n\n"
        "The next cell computes features for the 87 training windows and the 87 test series (about a minute) and "
        "runs a look-ahead check: change every price after some day, and the features up to that day must not "
        "change at all."
    ),
    code(
        r'''
        t0 = time.time()
        ftr = [E.market_features(f["train"]) for f in folds]
        fte = [E.market_features(f["test"]) for f in folds]
        print(f"features for {len(ftr)} training windows and {len(fte)} test series: {time.time() - t0:.0f} s")

        # look-ahead check on every test series: perturb prices after day k, features up to k must be identical
        lookahead_ok = True
        rng_la = np.random.default_rng(0)
        for f in folds:
            p = f["test"].astype(float).copy()
            k = int(rng_la.integers(40, len(p) - 5))
            q = p.copy()
            q[k + 1:] *= rng_la.uniform(0.5, 1.5, len(p) - k - 1)
            same = np.array_equal(E.market_features(p)[: k + 1], E.market_features(q)[: k + 1])
            lookahead_ok &= same
        print("features at day k unchanged when every later price is altered, in all 87 test series:", lookahead_ok)
        '''
    ),
    code(
        r'''
        reg.check_text("W_no_lookahead", lookahead_ok)
        env_demo = E.NumpyEnv(f0["test"][None].astype(float), fte[0][None], np.zeros(1, np.int64))
        reg.check_count("M_state_dim", env_demo.reset().shape[1])
        '''
    ),
    # ------------------------------------------------------------------ S2
    unit(4, "S2", "交易環境", "Trading environment", "`engine.NumpyEnv`, `MomentumEnvironment` (original notebook)",
         "Sutton and Barto (2018), ch. 3 (MDPs)", "S1", "S1"),
    bi(
        "## 原理\n\n"
        "S1 的狀態描述了市場，但還沒有「行動的後果」。環境把代理人的動作轉成交易、現金、持股與投資組合價值，"
        "並產生下一個狀態，這樣才構成一個馬可夫決策過程（Markov decision process, MDP）。\n\n"
        "## 公式\n\n"
        f"投資組合價值 {F_V}（$c_t$ 現金、$q_t$ 股數）。動作 0 賣出全部持股：{F_SELL}；"
        f"動作 2 只在空手時成交，以一半現金買入：{F_BUY}；動作 1 不動。交易成本 $\\kappa = 0.001$。"
        "回合從第 31 天（索引 30）開始，到序列最後一天結束；若 $V_t \\le 0.5 V_0$ 則提前終止（停損）。\n\n"
        "## 演算法\n\n"
        "1. `reset`：現金 $V_0$、持股 0、從索引 30 開始。\n"
        "2. `step(a)`：依舊價格成交、扣成本；時間前進一天；以新價格計算 $V_{t+1}$ 與報酬 $g_{t+1}$；計算七種獎勵；檢查終止。\n\n"
        "## 程式設計邏輯\n\n"
        "`NumpyEnv` 讓上千個代理人同時前進：每個變數是一個長度為代理人數的陣列，`if` 分支改寫成 `np.where`。"
        "已終止的代理人用 `alive` 遮罩凍結，不再改變狀態。稿件 4.4 節說這個向量化環境與原始單一代理人環境"
        "「狀態、投資組合價值與終止旗標完全一致，獎勵相差在 $10^{-12}$ 以內」。下一格重做這個驗證："
        "三段價格（含 2008 年南非、會觸發停損）、兩種動作序列（隨機、每天買賣交替）。"
        "原始環境只實作了 RAW、SHAPED、DSR 三種獎勵，另外四種是新程式才有，所以只能驗證這三種。",
        "## Principle\n\n"
        "The S1 state describes the market but not yet the consequences of acting. The environment turns the "
        "agent's actions into trades, cash, holdings and portfolio value, and produces the next state; together "
        "these make up a Markov decision process (MDP).\n\n"
        "## Formulas\n\n"
        f"Portfolio value {F_V} (cash $c_t$, units held $q_t$). Action 0 sells the whole position: {F_SELL}; "
        f"action 2 executes only when flat and buys with half the cash: {F_BUY}; action 1 does nothing. Transaction "
        "cost $\\kappa = 0.001$. An episode starts on the 31st day (index 30), ends on the last day of the series, "
        "and stops early if $V_t \\le 0.5 V_0$ (stop-loss).\n\n"
        "## Algorithm\n\n"
        "1. `reset`: cash $V_0$, no position, start at index 30.\n"
        "2. `step(a)`: trade at the current price and pay the cost; move one day ahead; value the portfolio at the "
        "new price, giving $V_{t+1}$ and the return $g_{t+1}$; compute all seven rewards; check termination.\n\n"
        "## Program logic\n\n"
        "`NumpyEnv` moves thousands of agents at once: every variable is an array with one entry per agent, and each "
        "`if` branch becomes an `np.where`. Agents that have terminated are frozen with the `alive` mask. Section "
        "4.4 states that this vectorized environment and the original single-agent one agree exactly in states, "
        "portfolio values and termination flags, with rewards within $10^{-12}$. The next cell redoes that check: "
        "three price paths (including South Africa in 2008, where the stop-loss fires) and two action sequences "
        "(random, and buy/sell on alternate days). The original environment implements only the RAW, SHAPED and "
        "DSR rewards; the other four exist only in the new code, so only these three can be validated."
    ),
    code(
        r'''
        Orig = ORIG["MomentumEnvironment"]
        cases = {"0050.TW 2021-2026": panel["0050.TW"]["2021-06-22":"2026-06-22"],
                 "EZA 2006-2010": panel["EZA"]["2006-01-01":"2010-12-31"],
                 "GLD 2015-2020": panel["GLD"]["2015-01-01":"2020-12-31"]}
        modes_v = {"raw_return": E.RAW, "momentum_shaped": E.SHAPED, "differential_sharpe": E.DSR}
        rng_v = np.random.default_rng(0)
        out = []
        for cname, ser in cases.items():
            ser = ser.reset_index(drop=True)
            prices = ser.values.astype(np.float64)
            Fc = E.market_features(prices)
            for policy in ("random", "alternate"):
                acts = rng_v.integers(0, 3, len(prices)) if policy == "random" else np.where(np.arange(len(prices)) % 2 == 0, 2, 0)
                for mname, mcode in modes_v.items():
                    o, b = Orig(ser, reward_mode=mname), E.NumpyEnv(prices[None], Fc[None], np.array([mcode]))
                    so, sb = o.reset(), b.reset()
                    ds, dr, dv, flags_ok, n = np.abs(so - sb[0]).max(), 0.0, 0.0, True, 0
                    while True:
                        a = int(acts[n]); n += 1
                        so, ro, do, info = o.step(a)
                        sb, rb, db, vb = b.step(np.array([a]))
                        b.alive = b.alive & ~db
                        ds, dr = max(ds, np.abs(so - sb[0]).max()), max(dr, abs(ro - rb[0]))
                        dv = max(dv, abs(info["portfolio_value"] - vb[0]))
                        flags_ok &= bool(do) == bool(db[0])
                        if do:
                            break
                    out.append(dict(case=cname, policy=policy, reward=SHORT[mname], steps=n, max_d_state=ds,
                                    max_d_reward=dr, max_d_value=dv, flags_agree=flags_ok, final_value=round(info["portfolio_value"], 1)))
        env_check = pd.DataFrame(out)
        env_check
        '''
    ),
    code(
        r'''
        exact = (env_check.max_d_state == 0).all() and (env_check.max_d_value == 0).all() and env_check.flags_agree.all()
        reg.check_text("Q_env_exact", exact and env_check.max_d_reward.max() <= 1e-12
                       and sorted(env_check.reward.unique()) == ["DSR", "RAW", "SHAPED"],
                       detail="RAW, SHAPED and DSR, the rewards the original environment shares with the study; "
                              "differences are exactly 0 for the CPU environment used in training")
        reg.check("M_kappa", E.KAPPA)
        reg.check_count("M_start_day", E.START)
        stop = env_check[(env_check.case == "EZA 2006-2010") & (env_check.policy == "alternate")]
        print("stop-loss fires in EZA 2006-2010 under alternating trades: steps", stop.steps.iloc[0],
              "of", len(cases["EZA 2006-2010"]) - 31, "| final value", stop.final_value.iloc[0])
        '''
    ),
]
