# -*- coding: utf-8 -*-
"""Bootstrap: the only cell that touches the environment. Clones the repository when the notebook is
opened outside it (Colab, Binder), installs missing packages at the pinned versions, and downloads the
price files when they are absent (they are not redistributed)."""
from parts._helpers import bi, code

CELLS = [
    bi(
        "# 投稿前技能樹教材：DQN 交易代理人的獎勵塑形\n\n"
        "本筆記本有兩個用途。第一，它是教材：以稿件〈Reward Shaping in Deep Q-Network Trading: "
        "Training Stability Without Out-of-Sample Gains〉自己的資料，由資料建構一路教到稿件的貢獻，"
        "每個技術分成原理、公式、演算法、程式設計邏輯四層。第二，它是獨立重現：稿件中每一個可檢查的數字與主張"
        "都登錄在 `findings.csv`，本筆記本重新計算後逐項比對，最後一個單元列出重現報告。\n\n"
        "## 執行前\n\n"
        "下一格讓本筆記本在 Colab、Binder 與本機都能直接執行，**不需要先做任何事**：\n\n"
        "1. 找不到程式與結果檔時才複製（clone）儲存庫；在本機儲存庫裡執行時不會觸發。\n"
        "2. 缺少套件時才安裝，版本以儲存庫根目錄的 `requirements.txt` 為準。\n"
        "3. 找不到價格檔時才執行 `expansion/data_fetch.py` 從 Yahoo Finance 下載。"
        "原始價格依資料提供者條款不隨儲存庫散布；下載後與 `price_data_fingerprint.csv` 的指紋比對，"
        "若 Yahoo 事後修訂了還原價格，第 1 單元會顯示差異。\n\n"
        "這是全本唯一會改動執行環境的一格。",
        "# Pre-submission skill-tree tutorial: reward shaping for DQN trading agents\n\n"
        "This notebook does two jobs. It is teaching material: using the manuscript's own data, it walks from "
        "data construction up to the contribution of \"Reward Shaping in Deep Q-Network Trading: Training "
        "Stability Without Out-of-Sample Gains\", explaining every technique in four layers (principle, formulas, "
        "algorithm, program logic). And it is an independent reproduction: every checkable number and claim in "
        "the manuscript is registered in `findings.csv`, recomputed here and compared, and the last unit prints "
        "the reproduction report.\n\n"
        "## Before you run\n\n"
        "The next cell lets the notebook run as it is on Colab, on Binder and locally, **with nothing for you to "
        "do first**:\n\n"
        "1. It clones the repository only when the code and result files cannot be found; run inside a local "
        "checkout, this never fires.\n"
        "2. It installs packages only when one is missing, at the versions pinned in the repository's "
        "`requirements.txt`.\n"
        "3. It runs `expansion/data_fetch.py` to download prices from Yahoo Finance only when the price files are "
        "absent. Raw prices are not redistributed with the repository, in keeping with the data provider's terms; "
        "the download is compared with the fingerprints in `price_data_fingerprint.csv`, and Unit 1 shows any "
        "difference if Yahoo has since revised its adjusted prices.\n\n"
        "This is the only cell in the notebook that touches the environment."
    ),
    code(
        r'''
        # Bootstrap. Runs on any host and changes nothing when everything is already in place.
        import importlib.util
        import os
        import subprocess
        import sys
        from pathlib import Path

        REPO = "https://github.com/jerome-maker/dqn-momentum-trading"
        NEEDED = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy", "matplotlib": "matplotlib",
                  "torch": "torch", "yfinance": "yfinance"}            # import name -> pip name
        MARK = Path("expansion") / "results" / "agent_actions.npz"    # a file every later unit needs


        def repo_root(start=None):
            start = start or Path.cwd()
            for root in (start, start.parent, start.parent.parent):
                if (root / MARK).is_file():
                    return root
            return None


        root = repo_root()
        if root is not None:
            print(f"code and results found -- nothing to clone")
        else:
            target = Path.cwd() / REPO.rsplit("/", 1)[-1]
            if not target.is_dir():
                print(f"code not found; cloning {REPO}")
                subprocess.run(["git", "clone", "--depth", "1", REPO, str(target)], check=True)
            os.chdir(target / "teaching")
            root = repo_root()
            print("working directory is now the repository's teaching/ folder")

        missing = [m for m in NEEDED if importlib.util.find_spec(m) is None]
        if not missing:
            print("all packages present -- nothing to install")
        else:
            pins = {}
            req = root / "requirements.txt"
            for line in req.read_text(encoding="utf-8").splitlines():
                line = line.split("#")[0].strip()
                if "==" in line:
                    pins[line.split("==")[0].strip().lower()] = line
            spec = [pins.get(NEEDED[m].lower(), NEEDED[m]) for m in missing]
            print("installing", ", ".join(spec))
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", *spec], check=True)

        prices = sorted((root / "expansion" / "data").glob("*_2004-01-02_2026-06-23.csv"))
        if len(prices) == 6:
            print("price files present -- nothing to download")
        else:
            print("price files missing; downloading from Yahoo Finance (expansion/data_fetch.py)")
            subprocess.run([sys.executable, "data_fetch.py"], cwd=root / "expansion", check=True)
        '''
    ),
]
