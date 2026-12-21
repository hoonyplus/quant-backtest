"""v3 R7 사전등록 (results/v3_r7_preregistration.md): FINAL 쏠림·강건성·상한·스크린 대체 + 기여도 진단."""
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
sd, ed = L.calendar(close)
pairs = [(a, b) for a, b in zip(sd, ed) if b >= pd.Timestamp(L.BT_START)]
q_pairs = [(a, b) for a, b in pairs if a.month in (3, 6, 9, 12)]
q_sds = pd.DatetimeIndex(sorted(set(a for a, _ in q_pairs)))
to_daily = (p["close"] * V3.split_factor_daily(p) * p["volume"]).astype(np.float32)
p.pop("volume", None)
gc.collect()
to20 = to_daily.rolling(20, min_periods=10).mean()
light_e = L.regime_exposure(f, sd, ed, light=0.5)["e"]
NET = CostModel(tax_fn=kospi_tax_rate, label="net")
pred = pd.read_csv(RES / "v3_ml_predictions.csv", parse_dates=["sd"], dtype={"code": str})
pred_by_sd = {a: g.set_index("code")["pred_ridge"].astype(float) for a, g in pred.groupby("sd")}
extra_q = V3.extra_at_signals(p, f, q_sds, to_daily=to_daily)   # max21 등 (분기 신호일만)
extra2_q = V3.extra2_at_signals(p, f, q_sds, to_daily=to_daily)  # idio_vol60
p.pop("ret", None)
gc.collect()
print("setup", flush=True)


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


def build_rows(vol_drop=20, ml_drop=30, lam=0.5, idio_drop=0, max21_drop=0, exclude_codes=()):
    rows = {}
    for a, b in q_pairs:
        sel = clean_mcap(a)
        if sel is None:
            continue
        if exclude_codes:
            sel = sel.drop([c for c in exclude_codes if c in sel.index])
        if vol_drop > 0:
            v = f["vol60"].loc[a, sel.index].astype(float).dropna()
            if len(v) >= vol_drop + 30:
                sel = sel.drop(v.nlargest(vol_drop).index)
        if idio_drop > 0:
            v = extra2_q["idio_vol60"].loc[a, sel.index].astype(float).dropna()
            if len(v) >= idio_drop + 30:
                sel = sel.drop(v.nlargest(idio_drop).index)
        if max21_drop > 0:
            v = extra_q["max21"].loc[a, sel.index].astype(float).dropna()
            if len(v) >= max21_drop + 30:
                sel = sel.drop(v.nlargest(max21_drop).index)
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


def cached_run(name, w, cfg):
    fn = CACHE / f"{name}__net.csv"
    mf = CACHE / f"{name}__net.json"
    if fn.exists() and mf.exists():
        nav = pd.read_csv(fn, index_col=0, parse_dates=True).iloc[:, 0]
        return nav, json.loads(mf.read_text())
    out, m = L.run_bt(w, p, cost=NET, **cfg)
    nav = out["nav"]
    nav.to_csv(fn, header=["nav"])
    mm = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else (str(v) if isinstance(v, pd.Timestamp) else v)) for k, v in m.items()}
    mf.write_text(json.dumps(mm))
    return nav, mm


BASE = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, exposure=light_e, min_trade=0.05)
variants = {
    "FINAL_ml20": (dict(ml_drop=20), {}),
    "FINAL_ml40": (dict(ml_drop=40), {}),
    "FINAL_lam04": (dict(lam=0.4), {}),
    "FINAL_lam06": (dict(lam=0.6), {}),
    "FINAL_band01": (dict(), dict(band_rel=0.1)),
    "FINAL_band03": (dict(), dict(band_rel=0.3)),
    "FINAL_cap30": (dict(), dict(max_weight=0.30)),
    "FINAL_cap20": (dict(), dict(max_weight=0.20)),
    "FINAL_idioML30": (dict(vol_drop=0, idio_drop=20, ml_drop=30), {}),
    "max21Screen20": (dict(vol_drop=0, ml_drop=0, max21_drop=20), {}),
    "FINAL_nogate": (dict(), dict(exposure=None, min_trade=0.0)),
    "FINAL_exSH": (dict(exclude_codes=("005930", "000660")), {}),
}
navs, mets = {}, {}
# FINAL 기준
W_final = build_rows(vol_drop=20, ml_drop=30)
navF, mF = cached_run("FINAL_volScreen20_ML30", W_final, BASE)
navs["FINAL_volScreen20_ML30"], mets["FINAL_volScreen20_ML30"] = navF, mF
for nm, (kw, cfgx) in variants.items():
    w = build_rows(**kw)
    cfg = dict(BASE); cfg.update(cfgx)
    nav, m = cached_run(nm, w, cfg)
    navs[nm], mets[nm] = nav, m
    print("ran", nm, round(m["cagr"] * 100, 2), round(m["sharpe"], 3), round(m["mdd"] * 100, 1), flush=True)

navs["KOSPI200"] = L.idx_nav(p, "idx_k200"); mets["KOSPI200"] = metrics_v1(navs["KOSPI200"])
navs["TILT05_volScreen20"] = pd.read_csv(CACHE / "TILT05_volScreen20__net.csv", index_col=0, parse_dates=True).iloc[:, 0]
mets["TILT05_volScreen20"] = json.loads((CACHE / "TILT05_volScreen20__net.json").read_text())


def cost_paid(m, nav):
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    tot = m.get("commission_krw", 0) + m.get("tax_krw", 0) + m.get("slippage_krw", 0)
    return tot / float(nav.mean()) / yrs * 100


rows = []
for nm, nav in navs.items():
    m = mets[nm]
    rf = metrics_v1(nav)
    ro = V3.oos_monthly(nav)
    oa = V3.monthly_metrics(ro.loc["2016-01-31":"2026-12-31"], nm)
    o24 = V3.monthly_metrics(ro.loc["2016-01-31":"2024-12-31"], nm)
    o26 = V3.monthly_metrics(ro.loc["2025-01-31":"2026-12-31"], nm)
    rows.append({"strategy": nm, "cagr_full": rf["cagr"], "sharpe_full": rf["sharpe"], "mdd_full": rf["mdd"], "vol_full": rf["vol"],
                 "ann_turnover": m.get("ann_turnover", np.nan), "avg_holdings": m.get("avg_holdings", np.nan),
                 "avg_eff_n": m.get("avg_eff_n", np.nan), "avg_cash": m.get("avg_cash", 0.0),
                 "cost_paid": cost_paid(m, nav) if nm != "KOSPI200" else 0.0,
                 "oos_cagr": oa.get("cagr"), "oos_sharpe": oa.get("sharpe"), "oos_mdd": oa.get("mdd"),
                 "oos1624_cagr": o24.get("cagr"), "oos1624_sharpe": o24.get("sharpe"),
                 "oos2526_cagr": o26.get("cagr"), "oos2526_sharpe": o26.get("sharpe")})
tab = pd.DataFrame(rows)
tab.to_csv(RES / "v3_r7_table.csv", index=False)
k = tab[tab["strategy"] == "KOSPI200"].iloc[0]
ver = []
for _, r in tab.iterrows():
    if r["strategy"] == "KOSPI200":
        continue
    ok_oos = (r["oos_cagr"] >= k["oos_cagr"] - 0.01) and (r["oos_sharpe"] >= k["oos_sharpe"]) and (r["oos_mdd"] > k["oos_mdd"])
    ok_full = (r["cagr_full"] >= k["cagr_full"] - 0.01) and (r["sharpe_full"] >= k["sharpe_full"]) and (r["mdd_full"] > k["mdd_full"])
    ver.append({"strategy": r["strategy"], "pass_OOS": bool(ok_oos), "pass_full": bool(ok_full),
                "dCAGR_oos": r["oos_cagr"] - k["oos_cagr"], "dSharpe_oos": r["oos_sharpe"] - k["oos_sharpe"], "dMDD_oos": r["oos_mdd"] - k["oos_mdd"]})
ver = pd.DataFrame(ver); ver.to_csv(RES / "v3_r7_verdict.csv", index=False)

# ---------- 진단: 삼성전자·SK하이닉스 기여도 / 최대 단일비중 ----------
w_daily = W_final.reindex(close.index.union(W_final.index)).sort_index().ffill().reindex(close.index).fillna(0.0)
ret = close.pct_change().fillna(0.0)
contrib = {}
for code, nmx in [("005930", "삼성전자"), ("000660", "SK하이닉스")]:
    c = (w_daily[code].shift(1).fillna(0.0) * ret[code]).dropna()
    contrib[nmx] = c
cd = pd.DataFrame(contrib)
cd["합계"] = cd.sum(axis=1)
yr_c = cd.resample("YE").sum() * 100
yr_c["포트폴리오(참고, NAV 연수익률 아님: 일간 기여 합)"] = cd.sum(axis=1).resample("YE").sum() * 100
maxw = w_daily.max(axis=1)
maxw_yr = maxw.resample("YE").max()
nm_series = w_daily.idxmax(axis=1)
top_name = nm_series.resample("YE").agg(lambda s: s.value_counts().idxmax())
diag_tbl = yr_c.copy()
diag_tbl["최대종목"] = top_name.values
diag_tbl["최대비중%"] = (maxw_yr * 100).values
diag_tbl.to_csv(RES / "v3_r7_contribution.csv")
print("\n=== 기여도(연도별, %p) 및 최대 단일비중 ===")
print(diag_tbl.round(1).to_string())

# 상한 적용 시점별 최대 비중 확인(cap30/cap20은 NAV만 캐시 — 별도 확인은 엔진 로그 없음)
pd.set_option("display.width", 300)
sh = tab.copy()
for c in ["cagr_full", "mdd_full", "oos_cagr", "oos_mdd", "oos1624_cagr", "oos2526_cagr"]:
    sh[c] = (sh[c].astype(float) * 100).round(2)
for c in ["sharpe_full", "oos_sharpe", "oos1624_sharpe", "oos2526_sharpe"]:
    sh[c] = sh[c].round(3)
sh["ann_turnover"] = sh["ann_turnover"].round(2); sh["avg_eff_n"] = sh["avg_eff_n"].round(1)
sh["avg_cash"] = (sh["avg_cash"].astype(float) * 100).round(1); sh["cost_paid"] = sh["cost_paid"].round(2)
print("\n=== R7 TABLE ===")
print(sh[["strategy", "cagr_full", "sharpe_full", "mdd_full", "oos_cagr", "oos_sharpe", "oos_mdd", "ann_turnover", "avg_eff_n",
         "cost_paid", "oos1624_cagr", "oos2526_cagr"]].to_string(index=False))
print("\n=== VERDICT ===")
print(ver.round(4).to_string(index=False))
