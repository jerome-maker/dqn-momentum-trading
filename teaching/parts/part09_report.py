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
        "## 各項不一致的可能原因（供研究者判斷）\n\n"
        "- **0050.TW 在 2009 年超過漲跌幅的日數**（`D_2009_moves`）：第 1 單元由價格檔數出的日數比稿件寫的多。"
        "可能是當初計數用了不同的門檻（例如嚴格大於、或以收盤價四捨五入後判斷），也可能是筆誤；第 1 單元列出了每一天。\n"
        "- **2014 年後沒有超過漲跌幅的日子**（`D_0050_clean`）：有一天的漲幅略高於當時的 7% 限制。"
        "那天的成交量約為前一天的三倍、價格跳升後就停在新水準，形態像是 Yahoo 還原價格的另一個調整斷點（0050.TW 多在十月下旬除息），"
        "而不是真實的市場變動。需要以證交所未還原的收盤價核對；若確是調整斷點，資料稽核與稿件 4.1 節都要補上。\n"
        "- **其他五檔最大單日變動都在 2008 年 10 月**（`D_oct2008`）：GLD 的最大單日變動在 2008 年 9 月，其餘四檔成立。\n"
        "- **曝險不超過約一半**（`M_exposure_half`）：買入時確實只投入一半現金，但持有期間資產上漲會讓持股比例超過一半。"
        "第 7 單元列出重播中出現過的最大比例。說法若改成「買入時投入一半」就與程式一致。\n"
        "- **穩健性實驗耗時**（`Rb_minutes`）：紀錄檔四個變體的耗時加總，以及第一行到最後一行的實際經過時間，都比稿件寫的多。\n"
        "- **尺度對照組在四個變體中有三個與 RAW 無異**（`Rb_scaled_three`）：若「無異」指四個指標的區間都含零，"
        "只有一個變體符合；另外兩個變體的最大回撤差異區間不含零。稿件可能只看崩潰率與報酬；需要研究者確定說法指的是哪些指標。\n\n"
        "附註中的「設計推斷」各項（只看有交易的代理人、表 4 主實驗列的區間來源、SHAPED 減 SCALED 的區間）"
        "都能重現，但稿件或程式應寫明定義；只看有交易代理人的三個區間另需補上產生它們的程式與亂數種子。",
        "## Likely causes of each difference (for the researcher to judge)\n\n"
        "- **0050.TW days beyond the price limit in 2009** (`D_2009_moves`): the count from the price file in "
        "Unit 1 is higher than the manuscript's. The original count may have used a different threshold (for "
        "example strictly greater than, or a rounded close), or it is a typo; Unit 1 lists every day.\n"
        "- **No move beyond the price limit after 2014** (`D_0050_clean`): one day's gain is slightly above the "
        "7% limit then in force. Volume that day is about three times the day before and the price stays at the "
        "new level, which looks like another adjustment break in Yahoo's adjusted prices (0050.TW usually goes "
        "ex-dividend in late October) rather than a market move. It needs checking against TWSE unadjusted "
        "closes; if it is an adjustment break, both the data audit and Section 4.1 should say so.\n"
        "- **The other five series have their largest daily moves in October 2008** (`D_oct2008`): GLD's "
        "largest daily move is in September 2008; the other four hold.\n"
        "- **Exposure never exceeds about half** (`M_exposure_half`): a buy does invest only half of the cash, "
        "but if the asset then rises the position grows beyond half of the portfolio. Unit 7 prints the largest "
        "share reached in the replay. Saying that a buy invests half of the portfolio would match the code.\n"
        "- **Run time of the robustness experiment** (`Rb_minutes`): both the sum of the four logged run times and "
        "the elapsed time from the first to the last log line exceed the manuscript's figure.\n"
        "- **The scale control behaves like RAW under three of four variants** (`Rb_scaled_three`): if \"behaves "
        "like\" means every interval of the four metrics includes zero, only one variant qualifies; in two others "
        "the maximum-drawdown interval excludes zero. The manuscript may have looked only at collapse and return; "
        "the researcher needs to settle which metrics the sentence covers.\n\n"
        "The design-inferred notes (trading agents only, the source of the intervals in the main-experiment row of "
        "Table 4, the SHAPED minus SCALED interval) all reproduce, but the manuscript or the code should state the "
        "definitions; the three trading-only intervals also need the script and random seed that produced them."
    ),
]
