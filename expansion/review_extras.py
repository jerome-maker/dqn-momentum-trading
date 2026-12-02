# -*- coding: utf-8 -*-
"""模擬審查後追加的分析（只用既有結果，不重新訓練）：
 1. 崩潰在種子間的分布：每個 cell 10 個種子中有幾個崩潰（全部、部分、沒有）。
 2. 崩潰與訓練窗特性的關係（訓練窗報酬、波動、夏普、10 日動能法則在訓練窗的報酬）。
 3. 以曆年為群集的推論：配對差異的群集拔靴 CI、以 16 個年度平均做 Wilcoxon。
 4. 機制迴歸：asset-year 的 agent 報酬對 50% 動能法則報酬的斜率與截距（年度群集拔靴）。
 5. 種子間離散度：cell 內 10 個種子總報酬的標準差。
輸出：results/analysis/review_extras.txt 與 review_extras.json"""
import os, json
import numpy as np, pandas as pd
from scipy import stats
import folds as Fd

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "results", "analysis")
ag = pd.read_csv(os.path.join(AN, "agent_level_metrics.csv"))
fl = pd.read_csv(os.path.join(AN, "fold_level_means.csv"))
bm = pd.read_csv(os.path.join(AN, "benchmark_metrics.csv"))
rng = np.random.default_rng(20261202)
B = 5000
out, J = [], {}
P = lambda *a: out.append(" ".join(str(x) for x in a))
SHORT = {"raw_return": "RAW", "raw_scaled": "SCALED", "momentum_shaped": "SHAPED", "momentum_only": "MOM",
         "drawdown_only": "DD", "potential_based": "PBRS", "differential_sharpe": "DSR"}

# 1. 崩潰在種子間的分布 -----------------------------------------------------------
P("== 1. Collapsed seeds per cell (out of 10) ==")
cnt = ag.groupby(["fold", "mode"])["collapsed"].sum().unstack()
J["collapse_seed_distribution"] = {}
for m in cnt.columns:
    c = cnt[m]
    d = dict(none=int((c == 0).sum()), mixed=int(((c > 0) & (c < 10)).sum()), all=int((c == 10).sum()),
             mean=float(c.mean()))
    J["collapse_seed_distribution"][SHORT[m]] = d
    P(f"{SHORT[m]:7s} cells with 0 collapsed: {d['none']:2d}  1-9: {d['mixed']:2d}  10: {d['all']:2d}")

# 2. 崩潰與訓練窗特性 -------------------------------------------------------------
P("\n== 2. RAW collapse rate vs training-window characteristics (Spearman, 87 asset-years) ==")
folds = Fd.make_folds()
rows = []
for fi, f in enumerate(folds):
    p = f["train"].astype(float)
    r = np.diff(p) / p[:-1]
    m10 = p[10:] / p[:-10] - 1                       # M10(t) for t = 10..T-1
    sig = (m10[:-1] > 0).astype(float)               # 位置決定於 t，賺 t→t+1 的報酬
    mom_ret = np.prod(1 + 0.5 * sig * r[10:]) - 1
    rows.append(dict(fold=fi, tr_ret=(p[-1] / p[0]) ** (252 / (len(p) - 1)) - 1,
                     tr_vol=r.std() * np.sqrt(252), tr_sharpe=r.mean() / r.std() * np.sqrt(252),
                     tr_mom50=(1 + mom_ret) ** (252 / len(sig)) - 1,
                     tr_autocorr=stats.spearmanr(m10[:-1], r[10:])[0]))
tr = pd.DataFrame(rows)
raw_c = fl[fl["mode"] == "raw_return"].set_index("fold")["collapsed"]
J["collapse_vs_training"] = {}
for col, lab in [("tr_ret", "annualized return"), ("tr_vol", "volatility"), ("tr_sharpe", "Sharpe"),
                 ("tr_mom50", "50% momentum-rule annual return"), ("tr_autocorr", "Spearman(M10, next-day ret)")]:
    rho, p = stats.spearmanr(tr.set_index("fold").loc[raw_c.index, col], raw_c)
    J["collapse_vs_training"][col] = dict(rho=float(rho), p=float(p))
    P(f"  {lab:35s} rho={rho:+.2f}  p={p:.3f}")

# 3. 曆年群集推論 -----------------------------------------------------------------
P("\n== 3. Paired differences vs RAW, calendar-year cluster bootstrap (16 clusters) ==")
wide = {k: fl.pivot(index="fold", columns="mode", values=k) for k in
        ["total_return", "sharpe_ratio", "max_drawdown", "collapsed"]}
year = fl.drop_duplicates("fold").set_index("fold")["year"]
years = np.sort(year.unique())
J["year_cluster"] = {}
for m in ["momentum_shaped", "raw_scaled", "momentum_only", "drawdown_only", "potential_based", "differential_sharpe"]:
    J["year_cluster"][SHORT[m]] = {}
    for k, w in wide.items():
        d = (w[m] - w["raw_return"])
        if k in ("total_return", "max_drawdown", "collapsed"):
            d = d * 100
        by = d.groupby(year).agg(["sum", "count"])
        boots = []
        for _ in range(B):
            yy = rng.choice(years, len(years), replace=True)
            s = by.loc[yy]
            boots.append(s["sum"].sum() / s["count"].sum())
        lo, hi = np.percentile(boots, [2.5, 97.5])
        ym = d.groupby(year).mean()
        wp = stats.wilcoxon(ym).pvalue
        J["year_cluster"][SHORT[m]][k] = dict(mean=float(d.mean()), lo=float(lo), hi=float(hi), wilcoxon_years_p=float(wp))
        P(f"  {SHORT[m]:7s} {k:13s} mean={d.mean():+7.2f}  year-cluster CI [{lo:+7.2f}, {hi:+7.2f}]  "
          f"Wilcoxon on 16 year means p={wp:.3f}")

# 4. 機制迴歸 ---------------------------------------------------------------------
P("\n== 4. Regression of asset-year agent return on 50% momentum-rule return (pp) ==")
mom50 = bm[bm["bench"] == "mom50"].set_index("fold")["total_return"] * 100
J["mechanism_regression"] = {}
for m in ["momentum_shaped", "momentum_only", "raw_return", "raw_scaled", "potential_based"]:
    y = wide["total_return"][m] * 100
    x = mom50.loc[y.index]
    b1, b0 = np.polyfit(x, y, 1)
    r2 = np.corrcoef(x, y)[0, 1] ** 2
    bs = []
    for _ in range(B):
        yy = rng.choice(years, len(years), replace=True)
        idx = np.concatenate([year.index[year == v].values for v in yy])
        bs.append(np.polyfit(x.loc[idx], y.loc[idx], 1))
    bs = np.array(bs)
    lo1, hi1 = np.percentile(bs[:, 0], [2.5, 97.5])
    lo0, hi0 = np.percentile(bs[:, 1], [2.5, 97.5])
    J["mechanism_regression"][SHORT[m]] = dict(slope=float(b1), slope_ci=[float(lo1), float(hi1)],
                                                intercept=float(b0), intercept_ci=[float(lo0), float(hi0)], r2=float(r2))
    P(f"  {SHORT[m]:7s} slope={b1:.2f} [{lo1:.2f}, {hi1:.2f}]  intercept={b0:+.2f} [{lo0:+.2f}, {hi0:+.2f}]  R2={r2:.2f}")

# 5. 種子間離散度 -----------------------------------------------------------------
P("\n== 5. Within-cell standard deviation of total return across the ten seeds (pp), mean over asset-years ==")
sd = ag.groupby(["fold", "mode"])["total_return"].std().unstack() * 100
J["seed_sd"] = {SHORT[m]: float(sd[m].mean()) for m in sd.columns}
for m in sd.columns:
    P(f"  {SHORT[m]:7s} {sd[m].mean():.2f}")
d = sd["momentum_shaped"] - sd["raw_return"]
P(f"  SHAPED - RAW: {d.mean():+.2f}, Wilcoxon p={stats.wilcoxon(d).pvalue:.4f}")
J["seed_sd_shaped_minus_raw"] = dict(mean=float(d.mean()), p=float(stats.wilcoxon(d).pvalue))

open(os.path.join(AN, "review_extras.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
json.dump(J, open(os.path.join(AN, "review_extras.json"), "w"), indent=1)
print("\n".join(out))
