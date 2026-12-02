# -*- coding: utf-8 -*-
"""Does momentum shaping's effect on collapse depend on reward scale? (Section 5.7)

For the main experiment and each robustness variant: momentum-shaped minus scale-matched (SCALED) collapse rate,
asset-year paired (seeds averaged first), with a 95% bootstrap interval over asset-years (5,000 draws,
default_rng(20261205), settings drawn in the order listed) and a Wilcoxon signed-rank p-value.
Input: results_robustness/robustness_fold_means.csv (written by robustness_analyze.py).
Output: results_robustness/shaped_vs_scaled.csv.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "results_robustness")
RNG = np.random.default_rng(20261205)
N_BOOT = 5000
SETTINGS = ["baseline", "cost0", "long", "lr1e4", "gamma99"]


def main():
    fm = pd.read_csv(os.path.join(RD, "robustness_fold_means.csv"))
    rows = []
    for v in SETTINGS:
        w = fm[fm.variant == v].pivot(index="fold", columns="mode", values="collapsed")
        d = ((w["momentum_shaped"] - w["raw_scaled"]) * 100).values
        b = d[RNG.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
        rows.append(dict(variant=v, n_asset_years=len(d), mean_diff=d.mean(), ci_lo=np.percentile(b, 2.5),
                         ci_hi=np.percentile(b, 97.5), p_wilcoxon=wilcoxon(d).pvalue))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(RD, "shaped_vs_scaled.csv"), index=False)
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
