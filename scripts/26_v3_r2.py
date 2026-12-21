"""v3 R2 사전등록 실험 (results/v3_r2_preregistration.md).

후보: CS_clean25 / CS_clean50 / CS_clean50_G / TILT03 / TILT05 / CAPclean_top50 / ML_Ridge / ML_HGB
대조군: C1, C2 (R1 캐시 재사용), CAPclean_top50
민감도: K=3/5/10, 제외종목 감사표
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
import v3_lib as V3  # noqa: E402
from engine import CostModel, NO_COST, kospi_tax_rate, metrics as metrics_v1  # noqa: E402

RES = ROOT / "results"
CACHE = RES / "v3_cache"
CACHE.mkdir(exist_ok=True)

p = V3.load_panels_f32()
f = V3.build_features_f32(p)
L.attach_mcap(f, p["mcap"])
close = p["close"]
sd, ed = L.calendar(close)
pairs = [(a, b) for a, b in zip(sd, ed) if b >= pd.Timestamp(L.BT_START)]
q_pairs = [(a, b) for a, b in pairs if a.month in (3, 6, 9, 12)]
NET = CostModel(tax_fn=kospi_tax_rate, label="net")
meta = pd.read_csv(ROOT / "data" / "panel_meta.csv", dtype={"Unnamed: 0": str}).set_index("Unnamed: 0")["name"]

to_daily = (p["close"] * V3.split_factor_daily(p) * p["volume"]).astype(np.float32)
to20 = to_daily.rolling(20, min_periods=10).mean()
reg = L.regime_exposure(f, sd, ed, light=0.5)
light_e = reg["e"]
print("loaded", flush=True)


# ---------- CAPclean ----------
def clean_mcap_at(sdate, topn, K):
    uni = L.universe_at(f, sdate)
    if len(uni) < 50:
        return None, None
    mc = p["mcap"].loc[sdate, uni].astype(float)
    ann = to20.loc[sdate, uni].astype(float) * 252.0
    ratio = (mc / ann).replace([np.inf, -np.inf], np.nan)
    ok = ratio.notna() & (ratio > 0) & (ratio <= K) & (mc > 0)
    sel = mc[ok].sort_values(ascending=False).head(topn)
    info = {"uni": uni, "mc": mc, "ratio": ratio, "ok": ok, "sel": sel.index.tolist()}
    return sel, info


def capclean_rows(pairs_, topn=50, K=5.0):
    rows = {}
    for a, b in pairs_:
        sel, _ = clean_mcap_at(a, topn, K)
        if sel is None or len(sel) < 10:
            continue
        rows[b] = sel / sel.sum()
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def tilt_rows(pairs_, lam, topn=100, K=5.0):
    rows = {}
    for a, b in pairs_:
        sel, _ = clean_mcap_at(a, topn, K)
        if sel is None or len(sel) < 30:
            continue
        z = L.factor_z(f, a, sel.index.tolist())
        if z.notna().sum() < 30:
            continue
        w = sel * np.exp(lam * z.reindex(sel.index).fillna(0.0))
        rows[b] = w / w.sum()
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


W = {
    "CAPclean_top50": capclean_rows(pairs, 50, 5.0),
    "CAPclean_top50_K3": capclean_rows(pairs, 50, 3.0),
    "CAPclean_top50_K10": capclean_rows(pairs, 50, 10.0),
    "TILT03": tilt_rows(q_pairs, 0.3, 100, 5.0),
    "TILT05": tilt_rows(q_pairs, 0.5, 100, 5.0),
}
print("capclean/tilt weights built", {k: v.shape for k, v in W.items()}, flush=True)

# ---------- ML weights ----------
pred = pd.read_csv(RES / "v3_ml_predictions.csv", parse_dates=["sd"], dtype={"code": str})
pred_map = {col: {(r.sd, r.code): getattr(r, col) for r in pred.itertuples()} for col in ["pred_ridge", "pred_hgb"]}
sd_to_ed = {a: b for a, b in pairs}


def ml_rows(col):
    rows = {}
    prev = []
    sds = sorted(pred["sd"].unique())
    for a in sds:
        a = pd.Timestamp(a)
        if a not in sd_to_ed:
            continue
        b = sd_to_ed[a]
        uni = set(L.universe_at(f, a))
        scores = pd.Series({c: v for (d, c), v in pred_map[col].items() if d == a and c in uni})
        if len(scores) < 30:
            continue
        rank = scores.rank(ascending=False, method="first")
        keep = [c for c in prev if c in uni and rank.get(c, 9999) <= 60]
        add_pool = rank[rank <= 30].index.tolist()
        sel = keep + [c for c in add_pool if c not in keep]
        if len(sel) < 30:
            for c in rank.index.tolist():
                if c not in sel:
                    sel.append(c)
                if len(sel) >= 30:
                    break
        if len(sel) > 60:
            sel = sorted(sel, key=lambda c: rank.get(c, 9999))[:60]
        iv = 1.0 / f["vol60"].loc[a, sel].astype(float)
        iv = iv.replace([np.inf, -np.inf], np.nan).fillna(iv.median())
        rows[b] = iv / iv.sum()
        prev = sel
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


W["ML_Ridge"] = ml_rows("pred_ridge")
W["ML_HGB"] = ml_rows("pred_hgb")
print("ML weights", W["ML_Ridge"].shape, W["ML_HGB"].shape, flush=True)

# 캐시된 C1/C2/CAP50_G 등 실행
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


CFG = {
    "CAPclean_top50": dict(partial=1.0),
    "CAPclean_top50_K3": dict(partial=1.0),
    "CAPclean_top50_K10": dict(partial=1.0),
    "CAPclean_top50_G": dict(partial=1.0, exposure=light_e, min_trade=0.05),
    "TILT03": dict(partial=1.0, band_rel=0.2, band_abs=0.0005, exposure=light_e, min_trade=0.05),
    "TILT05": dict(partial=1.0, band_rel=0.2, band_abs=0.0005, exposure=light_e, min_trade=0.05),
    "ML_Ridge": dict(partial=1.0, exposure=light_e, min_trade=0.05),
    "ML_HGB": dict(partial=1.0, exposure=light_e, min_trade=0.05),
}
WEIGHTS = {"CAPclean_top50": W["CAPclean_top50"], "CAPclean_top50_K3": W["CAPclean_top50_K3"],
           "CAPclean_top50_K10": W["CAPclean_top50_K10"], "CAPclean_top50_G": W["CAPclean_top50"],
           "TILT03": W["TILT03"], "TILT05": W["TILT05"], "ML_Ridge": W["ML_Ridge"], "ML_HGB": W["ML_HGB"]}

navs, mets, gross = {}, {}, {}
for nm, cfg in CFG.items():
    nav, m = cached_run(nm, WEIGHTS[nm], cfg)
    navs[nm], mets[nm] = nav, m
    _, mg = cached_run(nm, WEIGHTS[nm], cfg, cost=NO_COST, tag="gross")
    gross[nm] = mg
    print("ran", nm, round(m["cagr"] * 100, 2), round(m["sharpe"], 3), round(m["mdd"] * 100, 1), flush=True)

# R1 캐시 C1/C2
for nm in ["C1_p10_IV_REG_G", "C2_p05_IV_cap80_REG_G"]:
    fn = CACHE / f"{nm}__net.csv"
    navs[nm] = pd.read_csv(fn, index_col=0, parse_dates=True).iloc[:, 0]
    mets[nm] = json.loads((CACHE / f"{nm}__net.json").read_text())
    gross[nm] = json.loads((CACHE / f"{nm}__gross.json").read_text())

# 합성: CS_clean25 / CS_clean50 / CS_clean50_G / CS_clean50_K3 / K10
navs["CS_clean25"] = V3.blend_nav(navs["C2_p05_IV_cap80_REG_G"], navs["CAPclean_top50"], 0.75, 0.25)
navs["CS_clean50"] = V3.blend_nav(navs["C2_p05_IV_cap80_REG_G"], navs["CAPclean_top50"], 0.50, 0.50)
navs["CS_clean50_G"] = V3.blend_nav(navs["C2_p05_IV_cap80_REG_G"], navs["CAPclean_top50_G"], 0.50, 0.50)
navs["KOSPI200"] = L.idx_nav(p, "idx_k200")
navs["KOSPI"] = L.idx_nav(p, "idx_kospi")
# 민감도 합성(K=3, K=10)
navs["CS_clean50_K3"] = V3.blend_nav(navs["C2_p05_IV_cap80_REG_G"], navs["CAPclean_top50_K3"], 0.50, 0.50)
navs["CS_clean50_K10"] = V3.blend_nav(navs["C2_p05_IV_cap80_REG_G"], navs["CAPclean_top50_K10"], 0.50, 0.50)


def cost_paid(m, nav):
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    tot = m.get("commission_krw", 0) + m.get("tax_krw", 0) + m.get("slippage_krw", 0)
    return tot / float(nav.mean()) / yrs * 100


def row_from_single(nm):
    m, nav, mg = mets[nm], navs[nm], gross[nm]
    return {"strategy": nm, "cagr": m["cagr"], "sharpe": m["sharpe"], "mdd": m["mdd"], "calmar": m["calmar"],
            "vol": m["vol"], "ann_turnover": m["ann_turnover"], "avg_holdings": m["avg_holdings"],
            "avg_eff_n": m["avg_eff_n"], "avg_cash": m["avg_cash"], "cagr_gross": mg["cagr"],
            "cagr_drag": mg["cagr"] - m["cagr"], "cost_paid": cost_paid(m, nav)}


def row_from_blend(nm, wa, a, wb, b):
    nav = navs[nm]
    m = metrics_v1(nav)
    ma, mb = mets[a], mets[b]
    return {"strategy": nm, "cagr": m["cagr"], "sharpe": m["sharpe"], "mdd": m["mdd"], "calmar": m["calmar"],
            "vol": m["vol"], "ann_turnover": wa * ma["ann_turnover"] + wb * mb["ann_turnover"],
            "avg_holdings": wa * ma["avg_holdings"] + wb * mb["avg_holdings"],
            "avg_eff_n": wa * ma["avg_eff_n"] + wb * mb["avg_eff_n"],
            "avg_cash": wa * ma["avg_cash"] + wb * mb["avg_cash"],
            "cagr_gross": np.nan, "cagr_drag": np.nan,
            "cost_paid": wa * cost_paid(ma, navs[a]) + wb * cost_paid(mb, navs[b])}


rows = []
for nm in ["C1_p10_IV_REG_G", "C2_p05_IV_cap80_REG_G", "CAPclean_top50", "TILT03", "TILT05", "ML_Ridge", "ML_HGB"]:
    rows.append(row_from_single(nm))
rows.append(row_from_blend("CS_clean25", 0.75, "C2_p05_IV_cap80_REG_G", 0.25, "CAPclean_top50"))
rows.append(row_from_blend("CS_clean50", 0.50, "C2_p05_IV_cap80_REG_G", 0.50, "CAPclean_top50"))
rows.append(row_from_blend("CS_clean50_G", 0.50, "C2_p05_IV_cap80_REG_G", 0.50, "CAPclean_top50_G"))
for nm, ca, cb in [("CAPclean_top50_K3", None, None), ("CAPclean_top50_K10", None, None)]:
    rows.append(row_from_single(nm))
rows.append(row_from_blend("CS_clean50_K3", 0.5, "C2_p05_IV_cap80_REG_G", 0.5, "CAPclean_top50_K3"))
rows.append(row_from_blend("CS_clean50_K10", 0.5, "C2_p05_IV_cap80_REG_G", 0.5, "CAPclean_top50_K10"))
for nm in ["KOSPI200", "KOSPI"]:
    m = metrics_v1(navs[nm])
    rows.append({"strategy": nm, "cagr": m["cagr"], "sharpe": m["sharpe"], "mdd": m["mdd"], "calmar": m["calmar"],
                 "vol": m["vol"], "ann_turnover": 0.0, "avg_holdings": np.nan, "avg_eff_n": np.nan, "avg_cash": 0.0,
                 "cagr_gross": m["cagr"], "cagr_drag": 0.0, "cost_paid": 0.0})
full = pd.DataFrame(rows)
full.to_csv(RES / "v3_r2_full_metrics.csv", index=False)

# ---------- OOS 월간 ----------
ALL = ["C1_p10_IV_REG_G", "C2_p05_IV_cap80_REG_G", "CS_clean25", "CS_clean50", "CS_clean50_G", "TILT03", "TILT05",
       "ML_Ridge", "ML_HGB", "CAPclean_top50", "CAPclean_top50_K3", "CAPclean_top50_K10", "CS_clean50_K3", "CS_clean50_K10",
       "KOSPI200", "KOSPI"]
oos_rows = []
for nm in ALL:
    r = V3.oos_monthly(navs[nm]) if nm not in ("ML_Ridge", "ML_HGB") else V3.oos_monthly(navs[nm], start="2016-02-29")
    for lab, a, b in [("OOS_2016_2026", "2016-01-31", "2026-12-31"), ("2016_2024", "2016-01-31", "2024-12-31"),
                      ("2025_2026", "2025-01-31", "2026-12-31")]:
        rr = r.loc[a:b]
        mm = V3.monthly_metrics(rr, nm)
        oos_rows.append({"strategy": nm, "window": lab, **{k: v for k, v in mm.items() if k not in ("strategy", "start", "end")}})
# ML 공정 비교 창(2016-02~2026-12)
for nm in ["ML_Ridge", "ML_HGB", "C1_p10_IV_REG_G", "C2_p05_IV_cap80_REG_G", "CAPclean_top50", "CS_clean50", "KOSPI200"]:
    r = V3.oos_monthly(navs[nm])
    mm = V3.monthly_metrics(r.loc["2016-02-29":"2026-12-31"], nm)
    oos_rows.append({"strategy": nm, "window": "OOS_ml_2016_02_2026_12", **{k: v for k, v in mm.items() if k not in ("strategy", "start", "end")}})
oos = pd.DataFrame(oos_rows)
oos.to_csv(RES / "v3_r2_oos_metrics.csv", index=False)

# 판정
k = oos[(oos["strategy"] == "KOSPI200") & (oos["window"] == "OOS_2016_2026")].iloc[0]
verdict = []
for nm in ["C1_p10_IV_REG_G", "C2_p05_IV_cap80_REG_G", "CS_clean25", "CS_clean50", "CS_clean50_G", "TILT03", "TILT05", "CAPclean_top50"]:
    r = oos[(oos["strategy"] == nm) & (oos["window"] == "OOS_2016_2026")].iloc[0]
    ok = (r["cagr"] >= k["cagr"] - 0.01) and (r["sharpe"] >= k["sharpe"]) and (r["mdd"] > k["mdd"])
    verdict.append({"strategy": nm, "pass": bool(ok), "dCAGR": r["cagr"] - k["cagr"], "dSharpe": r["sharpe"] - k["sharpe"], "dMDD": r["mdd"] - k["mdd"]})
km = oos[(oos["strategy"] == "KOSPI200") & (oos["window"] == "OOS_ml_2016_02_2026_12")].iloc[0]
for nm in ["ML_Ridge", "ML_HGB"]:
    r = oos[(oos["strategy"] == nm) & (oos["window"] == "OOS_ml_2016_02_2026_12")].iloc[0]
    ok = (r["cagr"] >= km["cagr"] - 0.01) and (r["sharpe"] >= km["sharpe"]) and (r["mdd"] > km["mdd"])
    verdict.append({"strategy": nm, "pass": bool(ok), "dCAGR": r["cagr"] - km["cagr"], "dSharpe": r["sharpe"] - km["sharpe"], "dMDD": r["mdd"] - km["mdd"]})
pd.DataFrame(verdict).to_csv(RES / "v3_r2_verdict.csv", index=False)

# 연도별 수익률
yr_rows = {}
for nm in ALL:
    nav = navs[nm]
    y = nav.resample("YE").last()
    prev = y.shift(1)
    prev.iloc[0] = nav.iloc[0]
    yr = (y / prev - 1) * 100
    yr.index = yr.index.year
    yr_rows[nm] = yr
pd.DataFrame(yr_rows).to_csv(RES / "v3_r2_yearly.csv")
pd.DataFrame(navs).to_csv(RES / "v3_r2_nav.csv")

# ---------- 제외종목 감사표 ----------
audit = []
for y in range(2010, 2027):
    dates = [a for a, _ in pairs if a.year == y]
    a = dates[-1]
    uni = L.universe_at(f, a)
    mc = p["mcap"].loc[a, uni].astype(float)
    ann = to20.loc[a, uni].astype(float) * 252.0
    ratio = (mc / ann).replace([np.inf, -np.inf], np.nan)
    exc = ratio[(ratio > 5) | (ratio <= 0) | ratio.isna()].index.tolist()
    top_exc = mc.reindex(exc).sort_values(ascending=False).head(8)
    for c in top_exc.index:
        audit.append({"year": y, "signal_date": a.date(), "code": c, "name": meta.get(c, ""),
                      "mcap_조": round(mc[c] / 1e12, 2), "ann_turnover_조": round(ann[c] / 1e12, 2), "ratio": round(float(ratio[c]), 2)})
    audit.append({"year": y, "signal_date": a.date(), "code": f"__count__{len(exc)}", "name": "", "mcap_조": np.nan, "ann_turnover_조": np.nan, "ratio": np.nan})
pd.DataFrame(audit).to_csv(RES / "v3_capclean_audit.csv", index=False)

pd.set_option("display.width", 280)
print("\n=== R2 FULL 2010~2026 (net) ===")
show = full.copy()
for c in ["cagr", "mdd", "vol", "cagr_gross"]:
    show[c] = (show[c].astype(float) * 100).round(2)
show["sharpe"] = show["sharpe"].round(3); show["calmar"] = show["calmar"].round(3)
show["ann_turnover"] = show["ann_turnover"].round(2); show["avg_holdings"] = show["avg_holdings"].round(1)
show["avg_eff_n"] = show["avg_eff_n"].round(1); show["avg_cash"] = (show["avg_cash"].astype(float) * 100).round(1)
show["cost_paid"] = show["cost_paid"].round(2)
print(show.to_string(index=False))
print("\n=== R2 OOS monthly ===")
os_ = oos.copy()
for c in ["cagr", "mdd", "vol"]:
    os_[c] = (os_[c].astype(float) * 100).round(2)
os_["sharpe"] = os_["sharpe"].round(3); os_["calmar"] = os_["calmar"].round(3)
print(os_.to_string(index=False))
print("\n=== VERDICT ===")
print(pd.DataFrame(verdict).round(4).to_string(index=False))
