# -*- coding: utf-8 -*-
"""Supplementary check: compare rewards among agents that traded in the test year (Section 5.3).

Definition: for each asset-year and reward, average the metric over the seeds that did not collapse; pair two rewards
over the asset-years in which both have at least one trading seed; report the mean difference, a 95% bootstrap
interval over asset-years (5,000 draws, default_rng(20261204), comparisons drawn in the order listed) and a Wilcoxon
signed-rank p-value. This is a selected sample, so it is a supplementary check only.
Input: results/analysis/agent_level_metrics.csv. Output: results/analysis/trading_only.csv.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "analysis")
RNG = np.random.default_rng(20261204)
N_BOOT = 5000

COMPARISONS = [  # (key, reward, metric, scale to the unit printed in the manuscript)
    ("dsr", "differential_sharpe", "sharpe_ratio", 1),
    ("dd", "drawdown_only", "sharpe_ratio", 1),
    ("shaped", "momentum_shaped", "total_return", 100),  # percentage points
]


def main():
    a = pd.read_csv(os.path.join(OUT, "agent_level_metrics.csv"))
    w = a[a.collapsed == 0].groupby(["fold", "mode"])[["sharpe_ratio", "total_return"]].mean()
    rows = []
    for key, mode, metric, scale in COMPARISONS:
        u = w[metric].unstack()
        d = ((u[mode] - u["raw_return"]) * scale).dropna().values
        b = d[RNG.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
        rows.append(dict(key=key, mode=mode, metric=metric, n_asset_years=len(d), mean_diff=d.mean(),
                         ci_lo=np.percentile(b, 2.5), ci_hi=np.percentile(b, 97.5), p_wilcoxon=wilcoxon(d).pvalue))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "trading_only.csv"), index=False)
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
