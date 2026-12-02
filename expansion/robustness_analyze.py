# -*- coding: utf-8 -*-
"""分析 robustness.py 的結果：每個變體下 RAW、SCALED、SHAPED 的崩潰率、總報酬、夏普、最大回撤、
與 50% 動能法則的一致率；SHAPED−RAW、SCALED−RAW 的配對差異；以及各變體與主實驗（同一獎勵）的差異。
推論單位為資產-年度（4 個種子先平均）。輸出 results_robustness/robustness_summary.txt 與 .csv"""
import os, glob, pickle
import numpy as np, pandas as pd
from scipy import stats
import analyze as A
import folds as Fd

HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "results_robustness")
rng = np.random.default_rng(20261203)
MODES = ["raw_return", "raw_scaled", "momentum_shaped"]
SHORT = {"raw_return": "RAW", "raw_scaled": "SCALED", "momentum_shaped": "SHAPED"}
LABEL = {"cost0": "No transaction cost (kappa = 0)", "long": "Four times as many gradient steps",
         "lr1e4": "Learning rate 1e-4", "gamma99": "Discount factor 0.99"}

folds = Fd.make_folds()
feats_tr, feats_te = pickle.load(open(os.path.join(HERE, "data", "features_cache.pkl"), "rb"))
rule_hold = {fi: A.benchmarks(f, feats_te[fi])["mom50_hold"] for fi, f in enumerate(folds)}


def boot_ci(x, n=5000):
    x = np.asarray(x, float)
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(b, [2.5, 97.5])


rows = []
for fn in sorted(glob.glob(os.path.join(RD, "*.pkl"))):
    d = pickle.load(open(fn, "rb"))
    for r in d["rows"]:
        m = {k: float(v) for k, v in A.calc_metrics(r["history"]).items()}
        hold = A.holding_from_actions(r["actions"])
        rh = rule_hold[r["fold"]]
        n = min(len(hold), len(rh))
        m.update(variant=d["variant"], fold=r["fold"], year=r["year"], ticker=r["ticker"], mode=r["mode"],
                 collapsed=int(r["trades"] == 0), exposure=float(hold.mean()),
                 agree=float((hold[:n] == rh[:n]).mean()))
        rows.append(m)
ag = pd.DataFrame(rows)
fm = ag.groupby(["variant", "fold", "mode"])[["total_return", "sharpe_ratio", "max_drawdown", "collapsed",
                                               "exposure", "agree"]].mean().reset_index()
base = pd.read_csv(os.path.join(HERE, "results", "analysis", "fold_level_means.csv"))
base = base[base["mode"].isin(MODES)].rename(columns={"agree_mom50": "agree"}).assign(variant="baseline")
fm = pd.concat([base[fm.columns], fm], ignore_index=True)
fm.to_csv(os.path.join(RD, "robustness_fold_means.csv"), index=False)

out, summ = [], []
P = lambda s="": out.append(s)
variants = ["baseline"] + [v for v in ["cost0", "long", "lr1e4", "gamma99"] if v in set(fm["variant"])]
P("Means over 87 asset-years (baseline: main experiment, 10 seeds; variants: 4 seeds)")
P(f"{'variant':9s} {'reward':7s} {'collapse%':>9s} {'return%':>8s} {'Sharpe':>7s} {'maxDD%':>7s} {'exposure%':>9s} {'agree%':>7s}")
for v in variants:
    for m in MODES:
        x = fm[(fm.variant == v) & (fm["mode"] == m)]
        lo, hi = boot_ci(x.collapsed * 100)
        summ.append(dict(variant=v, mode=SHORT[m], collapse=x.collapsed.mean() * 100, collapse_lo=lo, collapse_hi=hi,
                         total_return=x.total_return.mean() * 100, sharpe=x.sharpe_ratio.mean(),
                         max_drawdown=x.max_drawdown.mean() * 100, exposure=x.exposure.mean() * 100,
                         agree=x.agree.mean() * 100, n=len(x)))
        s = summ[-1]
        P(f"{v:9s} {SHORT[m]:7s} {s['collapse']:9.1f} {s['total_return']:8.2f} {s['sharpe']:7.2f} "
          f"{s['max_drawdown']:7.2f} {s['exposure']:9.1f} {s['agree']:7.1f}")
pd.DataFrame(summ).to_csv(os.path.join(RD, "robustness_summary.csv"), index=False)

P("\nPaired differences within each variant (asset-year bootstrap CI; Wilcoxon p)")
diffs = []
for v in variants:
    w = {k: fm[fm.variant == v].pivot(index="fold", columns="mode", values=k)
         for k in ["collapsed", "total_return", "sharpe_ratio", "max_drawdown"]}
    for m in ["momentum_shaped", "raw_scaled"]:
        for k, sc in [("collapsed", 100), ("total_return", 100), ("sharpe_ratio", 1), ("max_drawdown", 100)]:
            dd = (w[k][m] - w[k]["raw_return"]) * sc
            lo, hi = boot_ci(dd)
            p = stats.wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0
            diffs.append(dict(variant=v, comparison=f"{SHORT[m]}-RAW", metric=k, mean=dd.mean(), lo=lo, hi=hi, p=p))
            P(f"  {v:9s} {SHORT[m]}-RAW {k:13s} {dd.mean():+7.2f} [{lo:+7.2f}, {hi:+7.2f}]  p={p:.4f}")
pd.DataFrame(diffs).to_csv(os.path.join(RD, "robustness_paired.csv"), index=False)

P("\nCollapse rate: variant minus baseline, same reward (asset-year paired)")
for v in variants[1:]:
    for m in MODES:
        a = fm[(fm.variant == v) & (fm["mode"] == m)].set_index("fold").collapsed
        b = fm[(fm.variant == "baseline") & (fm["mode"] == m)].set_index("fold").collapsed.loc[a.index]
        dd = (a - b) * 100
        lo, hi = boot_ci(dd)
        p = stats.wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0
        P(f"  {v:9s} {SHORT[m]:7s} {dd.mean():+6.1f} [{lo:+6.1f}, {hi:+6.1f}]  p={p:.4f}")

P("\nCollapsed seeds per cell (out of 4) under each variant: cells with 0 / 1-3 / 4")
for v in variants[1:]:
    c = ag[ag.variant == v].groupby(["fold", "mode"]).collapsed.sum().unstack()
    for m in MODES:
        P(f"  {v:9s} {SHORT[m]:7s} {(c[m] == 0).sum():2d} / {((c[m] > 0) & (c[m] < 4)).sum():2d} / {(c[m] == 4).sum():2d}")

for v in variants[1:]:
    d = pickle.load(open(os.path.join(RD, f"{v}.pkl"), "rb"))
    P(f"\n{v}: {LABEL[v]}; {d['secs']/60:.1f} min, peak VRAM {d['peak_mib']:.0f} MiB")
open(os.path.join(RD, "robustness_summary.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
