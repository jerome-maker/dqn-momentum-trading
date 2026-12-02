# -*- coding: utf-8 -*-
"""穩健性檢查：夏普比率改以零無風險利率計算（年化報酬 / 年化波動度；未交易者記 0，與原定義一致），
與 RAW 做資產-年度配對 Wilcoxon 檢定，六個比較以 Holm 校正。輸入 results/analysis/agent_level_metrics.csv。"""
import os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "analysis")
a = pd.read_csv(os.path.join(OUT, "agent_level_metrics.csv"))
a["sharpe0"] = np.where(a.annual_volatility > 0, a.annual_return / a.annual_volatility.where(a.annual_volatility > 0, 1), 0.0)
w = a.groupby(["fold", "mode"]).sharpe0.mean().unstack()
rows = []
for m in [c for c in w.columns if c != "raw_return"]:
    d = w[m] - w["raw_return"]
    rows.append(dict(mode=m, mean_rf0=w[m].mean(), diff=d.mean(), p=wilcoxon(d).pvalue))
r = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
k = len(r)
r["p_holm"] = np.maximum.accumulate([min(1, p * (k - i)) for i, p in enumerate(r.p)])
r.loc[len(r)] = dict(mode="raw_return", mean_rf0=w["raw_return"].mean(), diff=0, p=np.nan, p_holm=np.nan)
r.to_csv(os.path.join(OUT, "sharpe_zero_rf.csv"), index=False)
print(r.round(4).to_string(index=False))
