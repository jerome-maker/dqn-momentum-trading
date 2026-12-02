# -*- coding: utf-8 -*-
"""Check the Yahoo Finance series for 0050.TW (from 2014-01-02) against the Taiwan Stock Exchange (TWSE).

Downloads from TWSE open data (https://www.twse.com.tw; Open Government Data License, Taiwan) the daily unadjusted
closes of 0050 (STOCK_DAY, one request per month) and the ex-rights/ex-dividend records (TWT49U, one request per
year), and writes two small derived files:

  data/twse_0050_exdividend.csv  ex-dividend dates, close before, dividend, close on the day, dividend-inclusive return
  data/twse_0050_sessions.csv    TWSE trading dates of 0050 from 2014-01-02 to 2026-06-22 (dates only)

Section 4.1 and the teaching notebook compare these with the Yahoo file. TWSE throttles automated requests, so the
script pauses between requests and keeps a cache (--cache DIR) of the raw JSON; a full run takes 10 to 20 minutes.
"""
import argparse
import json
import os
import time
import urllib.request

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
START, END = pd.Timestamp("2014-01-02"), pd.Timestamp("2026-06-22")


def roc(d):
    """'103/10/24' or '103年10月24日' (Republic of China calendar) -> Timestamp."""
    y, m, dd = d.replace("年", "/").replace("月", "/").replace("日", "").split("/")
    return pd.Timestamp(int(y) + 1911, int(m), int(dd))


def get(url, fn):
    if os.path.exists(fn):
        return json.load(open(fn, encoding="utf-8"))
    for _ in range(4):
        try:
            j = json.loads(urllib.request.urlopen(url, timeout=60).read())
            if j.get("stat") == "OK":
                json.dump(j, open(fn, "w", encoding="utf-8"), ensure_ascii=False)
                time.sleep(3)
                return j
        except Exception as e:  # network error or throttling: wait and retry
            print("retry", url, e)
        time.sleep(10)
    raise RuntimeError(f"TWSE request failed: {url}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "data", "twse_cache"))
    a = ap.parse_args()
    os.makedirs(os.path.join(a.cache, "daily"), exist_ok=True)
    os.makedirs(os.path.join(a.cache, "exright"), exist_ok=True)

    rows = []
    for p in pd.period_range(START, END, freq="M"):
        j = get(f"https://www.twse.com.tw/exchangeReport/STOCK_DAY?response=json&date={p.year}{p.month:02d}01&stockNo=0050",
                os.path.join(a.cache, "daily", f"{p.year}{p.month:02d}.json"))
        rows += [dict(date=roc(r[0]), close=float(r[6].replace(",", ""))) for r in j["data"]]
    tw = pd.DataFrame(rows).drop_duplicates("date").set_index("date").sort_index()
    tw = tw[(tw.index >= START) & (tw.index <= END)]

    ex = []
    for y in range(START.year, END.year + 1):
        e = min(END, pd.Timestamp(y, 12, 31))
        j = get(f"https://www.twse.com.tw/rwd/zh/exRight/TWT49U?startDate={y}0101&endDate={e:%Y%m%d}&response=json",
                os.path.join(a.cache, "exright", f"{y}.json"))
        for r in j["data"]:
            if r[1].strip() == "0050" and "息" in r[6]:  # cash-dividend records
                d = roc(r[0])
                ex.append(dict(date=d.date(), close_before=float(r[3].replace(",", "")),
                               dividend=float(r[5].replace(",", "")), close=tw.close.get(d)))
    ex = pd.DataFrame(ex)
    ex["total_return"] = (ex.close + ex.dividend) / ex.close_before - 1
    ex.to_csv(os.path.join(HERE, "data", "twse_0050_exdividend.csv"), index=False)
    pd.Series(tw.index.date, name="date").to_csv(os.path.join(HERE, "data", "twse_0050_sessions.csv"), index=False)
    print(ex.round(4).to_string(index=False))
    print(len(tw), "TWSE sessions")


if __name__ == "__main__":
    main()
