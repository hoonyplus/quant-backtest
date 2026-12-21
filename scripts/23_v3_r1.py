"""v3 R1 사전등록 실험 (results/v3_r1_preregistration.md).

후보: CS25(코어-새틀라이트 25%) / RR(레짐 조건부 팩터 재가중) / VIXG(VIX≥30 게이트 확장)
대조군: C1, C2 (v2 설정 그대로)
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
NET = CostModel(tax_fn=kospi_tax_rate, label="net")

print("load done", len(pairs), "pairs", flush=True)

# ---------- 거래대금(분할 보정) ----------
to_daily = (p["close"] * V3.split_factor_daily(p) * p["volume"]).astype(np.float32)
to20 = to_daily.rolling(20, min_periods=10).mean()

# ---------- 레짐/게이트 ----------
reg = L.regime_exposure(f, sd, ed, light=0.5)
light_e = reg["e"]
gate_base = reg["gate"].astype(bool)
vix = V3.load_macro_daily(close.index, lag=1)["VIX"]
vix_sd = vix.loc[sd]
ed2sd = {b: a for a, b in pairs}
vix_gate = pd.Series([bool(vix_sd.get(ed2sd[e], np.nan) >= 30.0) for e in reg.index], index=reg.index)
gate_vix = gate_base.reindex(reg.index) | vix_gate
e_vix = pd.Series(np.where(gate_vix.to_numpy(), 0.5, 1.0), index=reg.index, name="e_vix")
print("VIX gate extra months:", int(vix_gate.sum()), "total gate months:", int(gate_vix.sum()), "/", len(gate_vix), flush=True)

# ---------- 스코어 ----------
def factor_score(sdate, uni, wm=1 / 3, wt=1 / 3, wl=1 / 3):
    zm = L.rank_z(f["r252_21"].loc[sdate, uni])
    zl = L.rank_z(-f["vol60"].loc[sdate, uni])
    zt = L.rank_z(f["ma_gap"].loc[sdate, uni])
    parts = pd.concat([zm.rename("m"), zt.rename("t"), zl.rename("l")], axis=1)
    w = pd.Series({"m": wm, "t": wt, "l": wl})
    ok = parts.notna()
    num = (parts * w).sum(axis=1, skipna=True)
    den = (ok * w).sum(axis=1)
    z = num / den.where(den > 0)
    z[ok.sum(axis=1) < 2] = np.nan
    return z


def hysteresis_rows(score_at, weight="IV", entry=30, exit_=60):
    rows = {}
    prev = []
    for a, b in pairs:
        uni = L.universe_at(f, a)
        if len(uni) < 50:
            continue
        z = score_at(a, uni).dropna()
        if len(z) < 30:
            continue
        rank = z.rank(ascending=False, method="first")
        keep = [c for c in prev if c in uni and rank.get(c, 9999) <= exit_]
        add_pool = rank[rank <= entry].index.tolist()
        sel = keep + [c for c in add_pool if c not in keep]
        if len(sel) < entry:
            for c in rank.index.tolist():
                if c not in sel:
                    sel.append(c)
                if len(sel) >= entry:
                    break
        if len(sel) > exit_:
            sel = sorted(sel, key=lambda c: rank.get(c, 9999))[:exit_]
        if weight == "IV":
            iv = 1.0 / f["vol60"].loc[a, sel].astype(float)
            iv = iv.replace([np.inf, -np.inf], np.nan).fillna(iv.median())
            rows[b] = iv / iv.sum()
        else:
            rows[b] = pd.Series(1.0 / len(sel), index=sel)
        prev = sel
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


W_C1 = hysteresis_rows(lambda a, u: factor_score(a, u))
W_C2 = W_C1.copy()


def score_rr(a, u):
    bull = bool(f["idx_close"].get(a, np.nan) > f["idx_sma200"].get(a, np.nan) and f["idx_r252"].get(a, np.nan) >= 0)
    if bull:
        return factor_score(a, u, 0.5, 0.3, 0.2)
    return factor_score(a, u, 0.2, 0.2, 0.6)


W_RR = hysteresis_rows(score_rr)
bull_share = float(np.mean([bool(f["idx_close"].get(a, np.nan) > f["idx_sma200"].get(a, np.nan) and f["idx_r252"].get(a, np.nan) >= 0) for a, _ in pairs]))
print("bull share (exec months):", round(bull_share, 3), flush=True)


def core_weights():
    rows = {}
    for a, b in pairs:
        uni = L.universe_at(f, a)
        if len(uni) < 50:
            continue
        to = to20.loc[a, uni].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        to = to[to > 0]
        sel = to.sort_values(ascending=False).index[:20]
        rows[b] = pd.Series(1.0 / len(sel), index=sel)
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


W_CORE = core_weights()
print("weights built", flush=True)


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
    "C1_p10_IV_REG_G": (W_C1, dict(partial=1.0, exposure=light_e, min_trade=0.05)),
    "C2_p05_IV_cap80_REG_G": (W_C2, dict(partial=0.5, max_holdings=80, exposure=light_e, min_trade=0.05)),
    "RR": (W_RR, dict(partial=0.5, max_holdings=80, exposure=light_e, min_trade=0.05)),
    "VIXG": (W_C2, dict(partial=0.5, max_holdings=80, exposure=e_vix, min_trade=0.05)),
    "CORE_REG_G": (W_CORE, dict(partial=1.0, exposure=light_e, min_trade=0.05)),
}

navs, mets = {}, {}
for nm, (w, cfg) in CFG.items():
    nav, m = cached_run(nm, w, cfg)
    navs[nm] = nav
    mets[nm] = m
    print("ran", nm, round(m["cagr"] * 100, 2), round(m["sharpe"], 3), round(m["mdd"] * 100, 1), flush=True)

# gross for cost drag (skip if cached)
gross = {}
for nm in CFG:
    w, cfg = CFG[nm]
    _, mg = cached_run(nm, w, cfg, cost=NO_COST, tag="gross")
    gross[nm] = mg

# CS25 = 0.75*C2 + 0.25*CORE_REG_G (월간 리밸런스)
nav_cs = V3.blend_nav(navs["C2_p05_IV_cap80_REG_G"], navs["CORE_REG_G"], 0.75, 0.25, rebal="monthly")
navs["CS25"] = nav_cs

# 벤치
nav_k2 = L.idx_nav(p, "idx_k200")
nav_k1 = L.idx_nav(p, "idx_kospi")
navs["KOSPI200"] = nav_k2
navs["KOSPI"] = nav_k1


def cost_paid(m, nav):
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    tot = m.get("commission_krw", 0) + m.get("tax_krw", 0) + m.get("slippage_krw", 0)
    return tot / float(nav.mean()) / yrs * 100


rows = []
# 후보(CS25 포함): 지표 정리
for nm in ["C1_p10_IV_REG_G", "C2_p05_IV_cap80_REG_G", "RR", "VIXG", "CORE_REG_G"]:
    m = mets[nm]
    nav = navs[nm]
    mg = gross[nm]
    rows.append({
        "strategy": nm, "cagr": m["cagr"], "sharpe": m["sharpe"], "mdd": m["mdd"], "calmar": m["calmar"],
        "vol": m["vol"], "ann_turnover": m["ann_turnover"], "avg_holdings": m["avg_holdings"],
        "avg_eff_n": m["avg_eff_n"], "avg_cash": m["avg_cash"], "cagr_gross": mg["cagr"],
        "cagr_drag": mg["cagr"] - m["cagr"], "cost_paid": cost_paid(m, nav),
    })
# CS25(합성): 비용·회전·보유는 레그 가중 합, CAGR/Sharpe/MDD는 합성 NAV에서
m1 = metrics_v1(nav_cs)
c2m, corem = mets["C2_p05_IV_cap80_REG_G"], mets["CORE_REG_G"]
rows.append({
    "strategy": "CS25", "cagr": m1["cagr"], "sharpe": m1["sharpe"], "mdd": m1["mdd"], "calmar": m1["calmar"],
    "vol": m1["vol"], "ann_turnover": 0.75 * c2m["ann_turnover"] + 0.25 * corem["ann_turnover"],
    "avg_holdings": 0.75 * c2m["avg_holdings"] + 0.25 * corem["avg_holdings"],
    "avg_eff_n": 0.75 * c2m["avg_eff_n"] + 0.25 * corem["avg_eff_n"],
    "avg_cash": 0.75 * c2m["avg_cash"] + 0.25 * corem["avg_cash"],
    "cagr_gross": np.nan, "cagr_drag": np.nan,
    "cost_paid": 0.75 * cost_paid(c2m, navs["C2_p05_IV_cap80_REG_G"]) + 0.25 * cost_paid(corem, navs["CORE_REG_G"]),
})
for nm, nav in [("KOSPI200", nav_k2), ("KOSPI", nav_k1)]:
    m = metrics_v1(nav)
    rows.append({"strategy": nm, "cagr": m["cagr"], "sharpe": m["sharpe"], "mdd": m["mdd"], "calmar": m["calmar"],
                 "vol": m["vol"], "ann_turnover": 0.0, "avg_holdings": np.nan, "avg_eff_n": np.nan, "avg_cash": 0.0,
                 "cagr_gross": m["cagr"], "cagr_drag": 0.0, "cost_paid": 0.0})
full = pd.DataFrame(rows)
full.to_csv(RES / "v3_r1_full_metrics.csv", index=False)

# ---------- WF OOS 월간 (2016-01~2026-12) ----------
oos_rows = []
for nm in ["C1_p10_IV_REG_G", "C2_p05_IV_cap80_REG_G", "RR", "VIXG", "CORE_REG_G", "CS25", "KOSPI200", "KOSPI"]:
    r = V3.oos_monthly(navs[nm])
    for lab, a, b in [("OOS_2016_2026", "2016-01-31", "2026-12-31"), ("2016_2024", "2016-01-31", "2024-12-31"),
                      ("2025_2026", "2025-01-31", "2026-12-31")]:
        rr = r.loc[a:b]
        mm = V3.monthly_metrics(rr, nm)
        oos_rows.append({"strategy": nm, "window": lab, **{k: v for k, v in mm.items() if k not in ("strategy", "start", "end")}})
oos = pd.DataFrame(oos_rows)
oos.to_csv(RES / "v3_r1_oos_metrics.csv", index=False)

# 판정
k = oos[(oos["strategy"] == "KOSPI200") & (oos["window"] == "OOS_2016_2026")].iloc[0]
verdict = []
for nm in ["C1_p10_IV_REG_G", "C2_p05_IV_cap80_REG_G", "RR", "VIXG", "CS25"]:
    r = oos[(oos["strategy"] == nm) & (oos["window"] == "OOS_2016_2026")].iloc[0]
    ok = (r["cagr"] >= k["cagr"] - 0.01) and (r["sharpe"] >= k["sharpe"]) and (r["mdd"] > k["mdd"])
    verdict.append({"strategy": nm, "pass": bool(ok), "dCAGR": r["cagr"] - k["cagr"], "dSharpe": r["sharpe"] - k["sharpe"], "dMDD": r["mdd"] - k["mdd"]})
pd.DataFrame(verdict).to_csv(RES / "v3_r1_verdict.csv", index=False)

# 연도별 수익률 (2010~2026, NAV 기반)
yr_rows = {}
for nm in ["C1_p10_IV_REG_G", "C2_p05_IV_cap80_REG_G", "RR", "VIXG", "CORE_REG_G", "CS25", "KOSPI200", "KOSPI"]:
    nav = navs[nm]
    y = nav.resample("YE").last()
    prev = y.shift(1)
    prev.iloc[0] = nav.iloc[0]
    yr = (y / prev - 1) * 100
    yr.index = yr.index.year
    yr_rows[nm] = yr
pd.DataFrame(yr_rows).to_csv(RES / "v3_r1_yearly.csv")

pd.DataFrame(navs).to_csv(RES / "v3_r1_nav.csv")

pd.set_option("display.width", 260)
print("\n=== FULL 2010~2026 (net) ===")
show = full.copy()
for c in ["cagr", "mdd", "vol", "cagr_gross"]:
    show[c] = (show[c].astype(float) * 100).round(2)
show["sharpe"] = show["sharpe"].round(3)
show["calmar"] = show["calmar"].round(3)
show["ann_turnover"] = show["ann_turnover"].round(2)
show["avg_holdings"] = show["avg_holdings"].round(1)
show["avg_eff_n"] = show["avg_eff_n"].round(1)
show["avg_cash"] = (show["avg_cash"].astype(float) * 100).round(1)
show["cost_paid"] = show["cost_paid"].round(2)
print(show.to_string(index=False))
print("\n=== OOS monthly ===")
os_ = oos.copy()
for c in ["cagr", "mdd", "vol"]:
    os_[c] = (os_[c].astype(float) * 100).round(2)
os_["sharpe"] = os_["sharpe"].round(3)
os_["calmar"] = os_["calmar"].round(3)
print(os_.to_string(index=False))
print("\n=== VERDICT (OOS 2016~2026 vs KOSPI200) ===")
print(pd.DataFrame(verdict).round(4).to_string(index=False))
print("\n=== YEARLY % ===")
print(pd.DataFrame(yr_rows).round(1).to_string())
