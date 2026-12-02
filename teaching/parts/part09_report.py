# -*- coding: utf-8 -*-
"""Unit 16: reproduction report; Unit 17: discrepancies for the researcher."""
from parts._helpers import bi, code

CELLS = [
    bi(
        "# 單元 16　重現報告\n\n"
        "下一格列出 `findings.csv` 的每一列：稿件位置、稿件數字、本筆記本算出的值與狀態。狀態有四種：\n\n"
        "- **重現**：在稿件印出位數的容許誤差內相符。\n"
        "- **重現（附註）**：相符，但需要說明。最重要的一類是「設計推斷」：稿件與程式都沒寫明定義，"
        "本筆記本找到能重現的那一個；這仍是稿件的缺陷，應補上說明。\n"
        "- **不一致**：超出容許誤差，或文字主張與結果不符。\n"
        "- **無法驗證**：缺少重現所需的東西，詳列缺少什麼。這不算通過。\n\n"
        "同樣的比對也可在筆記本外執行：`python check_reproduction.py findings.csv repro_results.json`。",
        "# Unit 16 Reproduction report\n\n"
        "The next cell lists every row of `findings.csv`: the manuscript location, the manuscript value, the value "
        "computed here and the status. There are four statuses:\n\n"
        "- **reproduced**: agrees within the tolerance of the manuscript's printed digits.\n"
        "- **reproduced with note**: agrees, but needs a remark. The most important kind is \"design inferred\": "
        "neither the manuscript nor the code states the definition, and this notebook found the one that "
        "reproduces; that is still a defect of the manuscript and should be stated there.\n"
        "- **differs**: outside the tolerance, or a verbal claim that the results do not support.\n"
        "- **not verifiable**: something needed is missing, and the detail says what. This is never a pass.\n\n"
        "The same comparison runs outside the notebook: "
        "`python check_reproduction.py findings.csv repro_results.json`."
    ),
    code(
        r'''
        report = reg.report()
        with pd.option_context("display.max_rows", 500, "display.max_colwidth", 90):
            display(report[["id", "location", "manuscript", "notebook", "status"]])
        '''
    ),
    bi(
        "# 單元 17　需要研究者決定的項目\n\n"
        "下面三張表只列需要注意的列：不一致、無法驗證、以及附註。每一項都要由研究者決定是改稿件、改方法說明，"
        "還是維持原狀並說明理由。本筆記本不改稿件，也不為了讓數字相符而調整計算。",
        "# Unit 17 Items for the researcher to decide\n\n"
        "The three tables below list only the rows that need attention: differs, not verifiable, and notes. Each "
        "one is the researcher's decision: change the manuscript, change the method description, or keep it and "
        "say why. This notebook does not edit the manuscript and does not adjust a computation to make a number "
        "match."
    ),
    code(
        r'''
        with pd.option_context("display.max_colwidth", 160):
            for st, title in [("differs", "Differs / 不一致"), ("not_verifiable", "Not verifiable / 無法驗證"),
                              ("reproduced_note", "Reproduced with note / 重現（附註）")]:
                sub_ = report[report.status == st]
                print(f"\n{title}: {len(sub_)}")
                if len(sub_):
                    display(sub_[["id", "location", "manuscript", "notebook", "detail"]])
        '''
    ),
    bi(
        "## 第一次重現找到、已在稿件中更正的項目\n\n"
        "這本筆記本第一次執行時（2026-12-02），有 6 項不一致、6 項無法驗證、9 項只能以推斷的定義重現。"
        "研究者決定逐項修改稿件或方法說明，改完後重新執行。這些更正本身就是教材：每一項都說明了一種常見的落差。\n\n"
        "- **筆誤與過時的計數**：2009 年超過漲跌幅的日數（11 → 13）、穩健性實驗耗時（原寫 103 分，紀錄檔為 105 分；"
        "修正資料後重跑為 102 分）。數字是從結果檔與紀錄檔重新數出來的，不是從記憶或舊稿抄來的。\n"
        "- **說法比程式強**：「曝險不超過約一半」——程式只保證買入時投入一半現金，持有期間價格上漲會讓比例超過一半；"
        "稿件改為「部位一開始約為一半，測試年度中從未超過三分之二」。"
        "「每個種子都學會」——870 個 SHAPED 代理人中有 20 個崩潰，改為「幾乎每個」並附上數字。\n"
        "- **全稱說法的例外**：「其他五檔的最大單日變動都在 2008 年 10 月」——GLD 在 9 月；"
        "「尺度對照組在三個變體中與 RAW 無異」——崩潰率、報酬與夏普比率成立，但有兩個變體的最大回撤不同，稿件已寫明。\n"
        "- **資料來源的缺陷**：0050 在 2014-10-24 除息日的還原價格多出一段跳升，和證交所資料核對後確認是 Yahoo 的還原斷點；"
        "研究者決定修正它（把該日之前的價格乘上 1.079），並用修正後的資料重跑全部 10,266 個代理人。"
        "只有 0050-2019 這個資產-年度的結果改變（其他 86 個逐位相同），但它進入每一個平均與區間，所以稿件中約 190 個數字"
        "在第二或第三位有效數字上變動。其中一個結論改變：以零無風險利率計算夏普比率時，差分夏普獎勵的優勢"
        "（+0.13，未校正 $p = 0.008$）經 Holm 校正後 $p = 0.050$，不再顯著；稿件已照實改寫。"
        "一個訓練窗口的資料瑕疵就足以讓一個邊界上的檢定翻面——這正是要在投稿前逐項重現的理由。\n"
        "- **沒有程式的數字**：只看有交易代理人的三組區間、SHAPED 減 SCALED 的崩潰率區間，原本找不到產生它們的程式與種子；"
        "現在由 `expansion/trading_only.py` 與 `expansion/shaped_vs_scaled.py` 產生，筆記本重播它們的亂數串流。"
        "表 4 主實驗列的兩個區間改為和圖 3 同一來源，表註寫明。\n"
        "- **方法說明不完整**：0050 的資料起始日、成交量倍數的比較窗口、ε 的衰減規則、環境驗證涵蓋哪幾種獎勵，都已補進稿件。",
        "## Items found by the first reproduction and corrected in the manuscript\n\n"
        "The first execution of this notebook (2 December 2026) found 6 differences, 6 numbers that could not be "
        "verified and 9 that reproduced only under an inferred definition. The researcher chose to revise the "
        "manuscript or its method description item by item, and the notebook was then run again. The corrections "
        "are teaching material in themselves: each illustrates a common kind of gap.\n\n"
        "- **Typos and stale counts**: the number of 2009 days beyond the price limit (11 -> 13) and the run time "
        "of the robustness experiment (written as 103 minutes, logged as 105; 102 after the rerun on corrected "
        "data). The numbers are now counted from the result files and logs, not copied from memory or an earlier "
        "draft.\n"
        "- **Wording stronger than the code**: \"exposure never exceeds about half\" -- the code only guarantees that "
        "a buy invests half of the cash, and a rising price lifts the share above half while the position is held; "
        "the manuscript now says that a position starts at about half and never exceeds two-thirds in the test "
        "years. \"Every seed learns\" -- 20 of the 870 momentum-shaped agents collapse; the text now says \"almost "
        "every\" and gives the count.\n"
        "- **Exceptions to universal statements**: \"the other five series have their largest daily moves in "
        "October 2008\" -- GLD's is in September; \"the scale control behaves like raw return under three variants\" "
        "-- true of collapse, return and the Sharpe ratio, but in two variants maximum drawdown differs, which the "
        "manuscript now states.\n"
        "- **A defect in the data source**: the adjusted 0050.TW price jumps on the ex-dividend date 24 October "
        "2014; checked against exchange data, it is an adjustment break in Yahoo's series. The researcher chose to "
        "correct it (earlier prices multiplied by 1.079) and to retrain all 10,266 agents on the corrected data. "
        "Only the 0050.TW 2019 asset-year changed (the other 86 are identical to the last digit), but it enters "
        "every mean and interval, so about 190 numbers in the manuscript moved in their second or third "
        "significant digit. One conclusion changed: with a zero risk-free rate, the differential Sharpe ratio's "
        "Sharpe advantage (+0.13, unadjusted $p = 0.008$) has a Holm-adjusted $p = 0.050$ and is no longer "
        "significant; the manuscript now says so. A data defect in a single training window was enough to tip a "
        "borderline test, which is why every number is reproduced before submission.\n"
        "- **Numbers without a script**: the three trading-only intervals and the SHAPED minus SCALED collapse "
        "intervals had no script or seed behind them; `expansion/trading_only.py` and "
        "`expansion/shaped_vs_scaled.py` now produce them, and the notebook replays their random streams. Both "
        "intervals in the main-experiment row of Table 4 now come from the same source as Fig. 3, as the table note "
        "says.\n"
        "- **Incomplete method description**: the start date of the 0050.TW series, the window behind the volume "
        "ratio, the epsilon decay rule and which rewards the environment validation covers are now in the "
        "manuscript."
    ),
]
