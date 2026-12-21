"""v3 진단 0: 벤치마크 프록시 진단 (Muse 합의, R1 판정 아님·선행 진단).

- 분할 보정 거래대금(turnover_fixed) 사용: Naver 수정가격×원거래량의 분할 왜곡을 Yahoo split 이벤트로 교정.
- TOW_univ   : 유니버스 내 거래대금(20일 평균) 비례 가중, 월간
- TO_top20_EW: 거래대금 상위 20종목 동일가중, 월간
- MOM_top20_of_TO50: 거래대금 상위 50종목 중 12-1 모멘텀 상위 20 동일가중, 월간
- (참고) TO_top20_EW_NOFIX: 분할 보정 전 거래대금 상위 20 (보정 효과 확인용)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L
import v3_lib as V3
from engine import CostModel, kospi_tax_rate, metrics as m1

RES = ROOT / "results"
p = V3.load_panels_f32()
f = V3.build_features_f32(p)
close = p["close"]
sd, ed = L.calendar(close)
pairs = [(a, b) for a, b in zip(sd, ed) if b >= pd.Timestamp(L.BT_START)]
NET = CostModel(tax_fn=kospi_tax_rate, label="net")

to_daily = (p["close"] * V3.split_factor_daily(p) * p["volume"]).astype(np.float32)
to20 = to_daily.rolling(20, min_periods=10).mean()
# 검증: 삼성전자 2010-01-29 거래대금(억)
print("Samsung turnover 2010-01-29 (억):", round(float(to20.loc["2010-01-29", "005930"]) / 1e8, 1))
print("Samsung turnover 2026-11-30 (억):", round(float(to20.loc["2026-11-30", "005930"]) / 1e8, 1))


def make_weights(kind):
    rows = {}
    for a, b in pairs:
        uni = L.universe_at(f, a)
        if len(uni) < 50:
            continue
        to = to20.loc[a, uni].astype(float)
        if kind == "TOW_univ_NOfix":
            t = f["turnover20"].loc[a, uni].astype(float)
            t = t[t > 0]
            rows[b] = t / t.sum()
            continue
        to = to.replace([np.inf, -np.inf], np.nan).dropna()
        to = to[to > 0]
        if kind == "TOW_univ":
            rows[b] = to / to.sum()
        elif kind == "TO_top20_EW":
            sel = to.sort_values(ascending=False).index[:20]
            rows[b] = pd.Series(1.0 / len(sel), index=sel)
        elif kind == "MOM_top20_of_TO50":
            top50 = to.sort_values(ascending=False).index[:50]
            mom = f["r252_21"].loc[a, top50].dropna()
            sel = mom.sort_values(ascending=False).index[:20]
            rows[b] = pd.Series(1.0 / len(sel), index=sel)
        elif kind == "TO_top20_EW_NOFIX":
            t = f["turnover20"].loc[a, uni].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
            t = t[t > 0]
            sel = t.sort_values(ascending=False).index[:20]
            rows[b] = pd.Series(1.0 / len(sel), index=sel)
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def window_metrics(nav, a, b):
    n = nav.loc[a:b].dropna()
    if len(n) < 30:
        return {}
    mm = m1(n)
    return {"cagr": mm["cagr"], "sharpe": mm["sharpe"], "mdd": mm["mdd"]}


navs = {}
for kind in ["TOW_univ", "TO_top20_EW", "MOM_top20_of_TO50", "TO_top20_EW_NOFIX"]:
    W = make_weights(kind)
    out, m = L.run_bt(W, p, cost=NET)
    navs[kind] = out["nav"]
    print(kind, "full:", {k: round(float(m[k]), 4) for k in ["cagr", "sharpe", "mdd", "ann_turnover"]}, "holdings", round(m["avg_holdings"], 1))

navs["KOSPI200"] = L.idx_nav(p, "idx_k200")
navs["KOSPI"] = L.idx_nav(p, "idx_kospi")

rows = []
for nm, nav in navs.items():
    for lab, a, b in [("full_2010_2026", L.BT_START, L.BT_END), ("oos_2016_2026", "2016-01-01", L.BT_END),
                      ("2016_2024", "2016-01-01", "2024-12-31"), ("2025_2026", "2025-01-01", L.BT_END)]:
        wm = window_metrics(nav, a, b)
        rows.append({"strategy": nm, "window": lab, **wm})
res = pd.DataFrame(rows)
res.to_csv(RES / "v3_proxy_diag.csv", index=False)
print("\n=== proxy diagnostics ===")
print(res.round(4).to_string(index=False))
pd.DataFrame(navs).to_csv(RES / "v3_proxy_diag_nav.csv")
