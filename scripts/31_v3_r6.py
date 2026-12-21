"""v3 R6 (최종 후보 동결 검증, Muse 합의): volScreen20+ML하위30 결합본의 스트레스 테스트.

- 결합본: CAPclean_top100 → vol60 상위 20 제외 → Ridge 예측 하위 30 제외 → exp(0.5·z3) 시총가중 틸트
  분기 + band0.2/0.05%p, partial 1.0, REG_G, 다음 거래일 시가, 비용·세금 동일.
- 스트레스: 신호 후 1거래일 지연 + 슬리피지 0.3%, 슬리피지 0.3%만, 슬리피지 2배(0.2%).
- 판정: OOS(2016-01~2026-12 월간) 및 전체 기간 각각 벤치 대비 합격선 유지 여부. 무너지면 volScreen20으로 회귀.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
import v3_lib as V3  # noqa: E402
from engine import CostModel, kospi_tax_rate, metrics as metrics_v1  # noqa: E402

RES = ROOT / "results"
CACHE = RES / "v3_cache"

p = V3.load_panels_f32()
f = V3.build_features_f32(p)
L.attach_mcap(f, p["mcap"])
close = p["close"]
cal = close.index
sd, ed = L.calendar(close)
pairs = [(a, b) for a, b in zip(sd, ed) if b >= pd.Timestamp(L.BT_START)]
q_pairs = [(a, b) for a, b in pairs if a.month in (3, 6, 9, 12)]
to_daily = (p["close"] * V3.split_factor_daily(p) * p["volume"]).astype(np.float32)
p.pop("volume", None)
gc.collect()
to20 = to_daily.rolling(20, min_periods=10).mean()
light_e = L.regime_exposure(f, sd, ed, light=0.5)["e"]
NET = CostModel(tax_fn=kospi_tax_rate, label="net")
SLIP2 = CostModel(0.00015, 0.002, kospi_tax_rate, "net_slip2x")
SLIP03 = CostModel(0.00015, 0.003, kospi_tax_rate, "net_slip03")
pred = pd.read_csv(RES / "v3_ml_predictions.csv", parse_dates=["sd"], dtype={"code": str})
pred_by_sd = {a: g.set_index("code")["pred_ridge"].astype(float) for a, g in pred.groupby("sd")}


def clean_mcap(sdate, topn=100, K=5.0):
    uni = L.universe_at(f, sdate)
    if len(uni) < 50:
        return None
    mc = p["mcap"].loc[sdate, uni].astype(float)
    ann = to20.loc[sdate, uni].astype(float) * 252.0
    ratio = (mc / ann).replace([np.inf, -np.inf], np.nan)
    ok = ratio.notna() & (ratio > 0) & (ratio <= K) & (mc > 0)
    sel = mc[ok].sort_values(ascending=False).head(topn)
    return sel if len(sel) >= 30 else None


def combined_rows(vol_drop=20, lam=0.5, ml_drop=30):
    rows = {}
    for a, b in q_pairs:
        sel = clean_mcap(a)
        if sel is None:
            continue
        v = f["vol60"].loc[a, sel.index].astype(float).dropna()
        if len(v) >= vol_drop + 30:
            sel = sel.drop(v.nlargest(vol_drop).index)
        if ml_drop > 0 and a.year >= 2016 and a in pred_by_sd:
            pm = pred_by_sd[a].reindex(sel.index).dropna()
            if len(pm) >= ml_drop + 30:
                sel = sel.drop(pm.nsmallest(ml_drop).index)
        z = L.factor_z(f, a, sel.index.tolist())
        if z.notna().sum() < 30:
            continue
        w = sel * np.exp(lam * z.reindex(sel.index).fillna(0.0))
        rows[b] = w / w.sum()
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def shift_exec(idx, n=1):
    out = []
    for d in idx:
        pos = cal.get_loc(d)
        out.append(cal[pos + n] if pos + n < len(cal) else pd.NaT)
    return pd.DatetimeIndex(out)


def cached_run(name, w, cfg, cost=NET, tag="net"):
    fn = CACHE / f"{name}__{tag}.csv"
    mf = CACHE / f"{name}__{tag}.json"
    if fn.exists() and mf.exists():
        nav = pd.read_csv(fn, index_col=0, parse_dates=True).iloc[:, 0]
        return nav, json.loads(mf.read_text())
    out, m = L.run_bt(w, p, cost=cost, **cfg)
    nav = out["nav"]
    nav.to_csv(fn, header=["nav"])
    mm = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else (str(v) if isinstance(v, pd.Timestamp) else v)) for k, v in m.items()}
    mf.write_text(json.dumps(mm))
    return nav, mm


BASE_CFG = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, exposure=light_e, min_trade=0.05)
W = combined_rows()
nav_base, m_base = cached_run("FINAL_volScreen20_ML30", W, BASE_CFG)
print("base", round(m_base["cagr"] * 100, 2), round(m_base["sharpe"], 3), round(m_base["mdd"] * 100, 1), flush=True)
w_delay = W.copy(); w_delay.index = shift_exec(W.index, 1); w_delay = w_delay[~w_delay.index.isna()]
light_delay = light_e.copy(); light_delay.index = shift_exec(light_e.index, 1)
light_delay = light_delay[~light_delay.index.isna()]; light_delay = light_delay[~light_delay.index.duplicated()]

runs = {
    "FINAL_delay1_slip03": (w_delay, dict(BASE_CFG, exposure=light_delay), SLIP03),
    "FINAL_slip03": (W, dict(BASE_CFG), SLIP03),
    "FINAL_slip2x": (W, dict(BASE_CFG), SLIP2),
}
navs = {"FINAL_volScreen20_ML30": nav_base}
mets = {"FINAL_volScreen20_ML30": m_base}
for nm, (w, cfg, cost) in runs.items():
    nav, m = cached_run(nm, w, cfg, cost=cost)
    navs[nm], mets[nm] = nav, m
    print(nm, round(m["cagr"] * 100, 2), round(m["sharpe"], 3), round(m["mdd"] * 100, 1), flush=True)

k2 = L.idx_nav(p, "idx_k200")
navs["KOSPI200"] = k2; mets["KOSPI200"] = metrics_v1(k2)
# 대조 volScreen20
navs["TILT05_volScreen20"] = pd.read_csv(CACHE / "TILT05_volScreen20__net.csv", index_col=0, parse_dates=True).iloc[:, 0]
mets["TILT05_volScreen20"] = json.loads((CACHE / "TILT05_volScreen20__net.json").read_text())

rows = []
for nm, nav in navs.items():
    m = mets[nm]
    rf = metrics_v1(nav)
    ro = V3.oos_monthly(nav)
    oa = V3.monthly_metrics(ro.loc["2016-01-31":"2026-12-31"], nm)
    o24 = V3.monthly_metrics(ro.loc["2016-01-31":"2024-12-31"], nm)
    o26 = V3.monthly_metrics(ro.loc["2025-01-31":"2026-12-31"], nm)
    rows.append({"strategy": nm, "cagr_full": rf["cagr"], "sharpe_full": rf["sharpe"], "mdd_full": rf["mdd"],
                 "oos_cagr": oa.get("cagr"), "oos_sharpe": oa.get("sharpe"), "oos_mdd": oa.get("mdd"),
                 "oos1624_cagr": o24.get("cagr"), "oos1624_sharpe": o24.get("sharpe"),
                 "oos2526_cagr": o26.get("cagr"), "oos2526_sharpe": o26.get("sharpe"),
                 "ann_turnover": m.get("ann_turnover", np.nan), "avg_holdings": m.get("avg_holdings", np.nan)})
tab = pd.DataFrame(rows)
k = tab[tab["strategy"] == "KOSPI200"].iloc[0]
ver = []
for _, r in tab.iterrows():
    if r["strategy"] == "KOSPI200":
        continue
    ok_oos = (r["oos_cagr"] >= k["oos_cagr"] - 0.01) and (r["oos_sharpe"] >= k["oos_sharpe"]) and (r["oos_mdd"] > k["oos_mdd"])
    ok_full = (r["cagr_full"] >= k["cagr_full"] - 0.01) and (r["sharpe_full"] >= k["sharpe_full"]) and (r["mdd_full"] > k["mdd_full"])
    ver.append({"strategy": r["strategy"], "pass_OOS": bool(ok_oos), "pass_full": bool(ok_full)})
tab.to_csv(RES / "v3_r6_stress.csv", index=False)
pd.DataFrame(ver).to_csv(RES / "v3_r6_verdict.csv", index=False)

pd.set_option("display.width", 300)
sh = tab.copy()
for c in ["cagr_full", "mdd_full", "oos_cagr", "oos_mdd", "oos1624_cagr", "oos2526_cagr"]:
    sh[c] = (sh[c].astype(float) * 100).round(2)
for c in ["sharpe_full", "oos_sharpe", "oos1624_sharpe", "oos2526_sharpe"]:
    sh[c] = sh[c].round(3)
print("\n=== R6 FINAL STRESS ===")
print(sh[["strategy", "cagr_full", "sharpe_full", "mdd_full", "oos_cagr", "oos_sharpe", "oos_mdd", "ann_turnover", "avg_holdings",
          "oos1624_cagr", "oos1624_sharpe", "oos2526_cagr", "oos2526_sharpe"]].to_string(index=False))
print("\n=== VERDICT ===")
print(pd.DataFrame(ver).to_string(index=False))
