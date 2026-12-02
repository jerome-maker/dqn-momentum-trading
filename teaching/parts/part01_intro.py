# -*- coding: utf-8 -*-
"""Unit 0: how to read the notebook, the skill tree, the node table, and the shared setup."""
from parts._helpers import bi, code, mono

TREE = r"""
```text
[F1] Data and audit                          (Sec. 4.1: 6 ETFs, 0050.TW split defect)
 └─[F2] Walk-forward asset-years             (Sec. 4.2: 87 asset-years, 239-253 test days)
     └─[S1] State features                   (Eq. 2-3: momentum, RSI, MACD, volatility)
         └─[S2] Trading environment          (Eq. 4: actions, cost, stop-loss; Sec. 4.4 validation)
             └─[R0] Seven reward functions   (Eq. 5-12; scale factor k = 4.32)
                 └─[Q1] DQN, batched training (Sec. 4.3-4.4, Alg. 1; replication check)
                     └─[M1] Metrics, benchmarks, replay of greedy actions   (Sec. 4.5-4.6)
                         └─[I1] Asset-year inference: bootstrap, Wilcoxon, Holm   (Table 2)
                             ├─[K1] Policy collapse                    (Sec. 5.1, Fig. 2)
                             │   └─[K2] Is collapse a learning failure? (Sec. 5.2)
                             ├─[K3] Out-of-sample performance          (Sec. 5.3, Fig. 3)
                             │   └─[K4] Mechanism: the agent learns the rule   (Sec. 5.4, Fig. 4)
                             ├─[X1] Subsamples and the single-window view  (Sec. 5.5, Fig. 5)
                             ├─[X2] Drawdown duration                  (Table 3)
                             └─[X3] Robustness to hyperparameters      (Sec. 5.7, Table 4)
```
"""

CELLS = [
    bi(
        "# 單元 0　怎麼讀這本筆記本\n\n"
        "**技能樹**：下面的樹是本筆記本的目錄，也是論證的順序。每個節點是一項可以在教科書裡查到的技術；"
        "邊代表「要理解 B，必須先懂 A」。單元依樹的拓撲順序排列，所以讀到任何一個單元時，它需要的前置知識都已教過。"
        "每個非根節點的「原理」一節都會先說明前一個節點做不到什麼。\n\n"
        "**資料**：所有例子都用稿件自己的資料：六檔 ETF 的日還原收盤價、87 個資產-年度、6,090 個訓練好的代理人在測試年度的"
        "貪婪動作（greedy actions），以及穩健性實驗的 4,176 個代理人。重新訓練 10,266 個代理人需要約四小時 GPU 時間，"
        "本筆記本不這麼做；它把儲存的動作重新送進交易環境，重建每個代理人的投資組合價值與所有指標，"
        "再從頭重算稿件的每一張表。第 6 單元另外示範一次小規模的實際訓練。\n\n"
        "**重現檢查**：每個單元最後有一格呼叫 `reg.check(...)`，把重新算出的數字和 `findings.csv` 裡抄錄的稿件數字比對。"
        "容許誤差只來自稿件印出的位數：印到小數第二位的 0.68，代表 0.675 到 0.685 之間的任何值。",
        "# Unit 0 How to read this notebook\n\n"
        "**Skill tree.** The tree below is the table of contents and the order of the argument. Each node is a "
        "technique you could look up in a textbook; an edge means \"to understand B you first need A\". Units "
        "follow a topological order of the tree, so every prerequisite has been taught before the unit that needs "
        "it, and every non-root unit opens its Principle section by saying what its parent node cannot do.\n\n"
        "**Data.** Every example uses the manuscript's own data: daily adjusted closes of six ETFs, 87 "
        "asset-years, the greedy test-year actions of the 6,090 trained agents, and the 4,176 agents of the "
        "robustness experiments. Retraining 10,266 agents takes about four GPU hours, and this notebook does not "
        "do it. Instead it feeds the stored actions back through the trading environment, rebuilds every agent's "
        "portfolio path and metrics, and recomputes every table of the manuscript from there. Unit 6 also runs a "
        "small real training job as a demonstration.\n\n"
        "**Reproduction checks.** Each unit ends with cells that call `reg.check(...)`, comparing the recomputed "
        "number with the manuscript value transcribed in `findings.csv`. The tolerance comes only from the printed "
        "precision: 0.68 printed to two decimals stands for any value from 0.675 to 0.685."
    ),
    mono("## Skill tree / 技能樹\n" + TREE),
    bi(
        "## 節點表\n\n"
        "| 節點 | 中文名稱 | 先備 | 單元 | 重現的稿件結果 |\n|---|---|---|---|---|\n"
        "| F1 | 資料與資料稽核 | — | 1 | 4.1 節：日期、0050 分割缺陷 |\n"
        "| F2 | 滾動前推（walk-forward）資產-年度 | F1 | 2 | 87 個資產-年度、239–253 個測試日 |\n"
        "| S1 | 狀態特徵 | F2 | 3 | 式 (2)–(3)；無前視偏誤 |\n"
        "| S2 | 交易環境 | S1 | 4 | 式 (4)；4.4 節環境驗證 |\n"
        "| R0 | 七種獎勵函數 | S2 | 5 | 式 (5)–(12)；尺度因子 4.32 |\n"
        "| Q1 | 深度 Q 網路與批次訓練 | R0 | 6 | 4.3–4.4 節、演算法 1、單窗口複製 |\n"
        "| M1 | 績效指標、基準、貪婪動作重播 | Q1 | 7 | 4.5–4.6 節 |\n"
        "| I1 | 以資產-年度為單位的推論 | M1 | 8 | 表 2 全部數字 |\n"
        "| K1 | 策略崩潰（policy collapse） | I1 | 9 | 5.1 節、圖 2 |\n"
        "| K2 | 崩潰是學習失敗嗎？ | K1 | 10 | 5.2 節 |\n"
        "| K3 | 樣本外績效 | I1 | 11 | 5.3 節、圖 3 |\n"
        "| K4 | 機制：代理人學到法則 | K3 | 12 | 5.4 節、圖 4 |\n"
        "| X1 | 子樣本與單一窗口 | I1 | 13 | 5.5 節、圖 5 |\n"
        "| X2 | 回撤持續期間 | I1 | 14 | 表 3 |\n"
        "| X3 | 超參數穩健性 | I1、K2 | 15 | 5.7 節、表 4 |",
        "## Node table\n\n"
        "| Node | English name | Needs | Unit | Manuscript results reproduced |\n|---|---|---|---|---|\n"
        "| F1 | Data and data audit | — | 1 | Sec. 4.1: dates, 0050.TW split defect |\n"
        "| F2 | Walk-forward asset-years | F1 | 2 | 87 asset-years, 239-253 test days |\n"
        "| S1 | State features | F2 | 3 | Eq. (2)-(3); no look-ahead |\n"
        "| S2 | Trading environment | S1 | 4 | Eq. (4); Sec. 4.4 environment validation |\n"
        "| R0 | Seven reward functions | S2 | 5 | Eq. (5)-(12); scale factor 4.32 |\n"
        "| Q1 | Deep Q-network and batched training | R0 | 6 | Sec. 4.3-4.4, Alg. 1, single-window replication |\n"
        "| M1 | Metrics, benchmarks, replay of greedy actions | Q1 | 7 | Sec. 4.5-4.6 |\n"
        "| I1 | Inference with the asset-year as unit | M1 | 8 | every number in Table 2 |\n"
        "| K1 | Policy collapse | I1 | 9 | Sec. 5.1, Fig. 2 |\n"
        "| K2 | Is collapse a learning failure? | K1 | 10 | Sec. 5.2 |\n"
        "| K3 | Out-of-sample performance | I1 | 11 | Sec. 5.3, Fig. 3 |\n"
        "| K4 | Mechanism: the agent learns the rule | K3 | 12 | Sec. 5.4, Fig. 4 |\n"
        "| X1 | Subsamples and the single-window view | I1 | 13 | Sec. 5.5, Fig. 5 |\n"
        "| X2 | Drawdown duration | I1 | 14 | Table 3 |\n"
        "| X3 | Robustness to hyperparameters | I1, K2 | 15 | Sec. 5.7, Table 4 |"
    ),
    bi(
        "## 共用設定\n\n"
        "下一格載入套件、找到儲存庫的 `expansion/` 資料夾（研究程式所在）、匯入研究程式本身的 `engine.py` 與 `folds.py`，"
        "並建立重現登錄 `reg`。筆記本直接呼叫研究程式，而不是另外寫一份：教材檢查的是稿件實際用的程式碼。"
        "需要從頭實作來對照的地方（特徵、獎勵、網路、檢定），會在各單元另外寫一份並與研究程式逐位比對。\n\n"
        "原始單一窗口研究的筆記本 `DQN_Momentum_Strategy.ipynb` 定義了績效指標函式 `calculate_metrics` "
        "與原始交易環境 `MomentumEnvironment`；研究程式也是從那本筆記本載入這些函式，本筆記本照做。",
        "## Shared setup\n\n"
        "The next cell loads packages, locates the repository's `expansion/` folder (the research code), imports "
        "the research code's own `engine.py` and `folds.py`, and creates the reproduction register `reg`. The "
        "notebook calls the research code rather than a rewrite of it, because what is being checked is the code "
        "the manuscript actually used. Where a from-scratch implementation teaches something (features, rewards, "
        "network, tests), the unit writes one and reconciles it with the research code digit for digit.\n\n"
        "The original single-window notebook, `DQN_Momentum_Strategy.ipynb`, defines the metric function "
        "`calculate_metrics` and the original environment `MomentumEnvironment`; the research code loads these "
        "functions from that notebook, and so does this one."
    ),
    code(
        r'''
        import contextlib
        import io
        import inspect
        import json
        import time
        import warnings
        from pathlib import Path

        import matplotlib
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import torch
        from scipy import stats

        warnings.filterwarnings("ignore", category=FutureWarning)
        pd.set_option("display.width", 160)
        plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.spines.top": False,
                             "axes.spines.right": False})
        HERE = Path.cwd()


        def find_dir(*names):
            """Find a folder by name next to, or above, the notebook (it runs from teaching/ in the repository)."""
            tried = []
            for root in (HERE, HERE.parent, HERE.parent.parent):
                for name in names:
                    tried.append(root / name)
                    if (root / name).is_dir():
                        return root / name
            raise FileNotFoundError(f"none of {names} found; looked in {[str(t.relative_to(HERE.anchor)) for t in tried]}")


        EXP = find_dir("expansion")            # research code and results
        ROOT = EXP.parent
        import sys
        sys.path.insert(0, str(EXP))
        import engine as E                     # batched DQN engine and trading environment
        import folds as Fd                     # walk-forward split

        # calculate_metrics and MomentumEnvironment come from the original notebook, as in the research code
        _cells = ["".join(c["source"]) for c in json.load(open(ROOT / "DQN_Momentum_Strategy.ipynb", encoding="utf-8"))["cells"]
                  if c["cell_type"] == "code"]
        ORIG = {"np": np, "pd": pd}
        with contextlib.redirect_stdout(io.StringIO()):          # the original cells print status lines
            exec(next(c for c in _cells if "def calculate_metrics" in c), ORIG)
            exec(next(c for c in _cells if "class MomentumEnvironment" in c), ORIG)
        calc_metrics = ORIG["calculate_metrics"]

        from repro import Register
        reg = Register("findings.csv")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        MODES = E.MODE_NAMES                   # order used throughout the research code
        SHORT = {"raw_return": "RAW", "momentum_shaped": "SHAPED", "raw_scaled": "SCALED", "momentum_only": "MOM",
                 "drawdown_only": "DD", "potential_based": "PBRS", "differential_sharpe": "DSR"}
        LONG = {v: k for k, v in SHORT.items()}
        print("register:", len(reg.rows), "findings to check")
        print("device  :", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
        print("versions: numpy", np.__version__, "| pandas", pd.__version__, "| torch", torch.__version__,
              "| scipy", __import__("scipy").__version__)
        '''
    ),
]
