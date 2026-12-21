"""v3 R9 (마지막 라운드, 사전등록·Muse 합의): cap30 이웃(25/35%), 월간 리밸런스, Logistic 하위20% 확률 스크린, z4(idio_vol) 틸트.

- 교체 조건(기존 규칙): OOS Sharpe가 FINAL_cap30(0.620)보다 +0.02 이상 높고(+0.640 이상) 스트레스 유지 → 교체 검토.
  그 외 변형은 기록만. R9 이후 후보 동결·보고서 마감.
- Logistic: y = (fwd_rank <= 0.2) 이진, 동일 18 피처(단면 순위 z ±2.5, 결측 0), expanding·연 1회 재학습·embargo(vy-1년 12월 제외),
  C=1.0 고정. 확률 상위 30종목 제외(vol 스크린 후).
"""
import gc
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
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
light_e = L.regime_exposure(f, sd, ed, light=0.5)["e"]
NET = CostModel(tax_fn=kospi_tax_rate, label="net")

# ---------- 0) z4용 idio_vol60 (분기 신호일만, np 메모리 절약 위해 종목 블록 처리) ----------
RET = p["ret"]
K2R = p["idx_k200"]["close"].pct_change().reindex(RET.index).astype(np.float64)
k2var252 = K2R.rolling(252, min_periods=120).var()
cols_all = list(RET.columns)
idio_q = pd.DataFrame(index=q_sds)
for i in range(0, len(cols_all), 60):
    c = cols_all[i:i + 60]
    r = RET[c].astype(np.float64)
    b = r.rolling(252, min_periods=120).cov(K2R).div(k2var252, axis=0)
    resid = r - b.mul(K2R, axis=0)
    v = resid.rolling(60, min_periods=40).std().loc[q_sds]
    for code in c:
        idio_q[code] = v[code].astype(np.float32).values
    del r, b, resid, v
    gc.collect()
idio_q = idio_q.astype(np.float32)
del K2R, k2var252
gc.collect()
print("idio_q", idio_q.shape, flush=True)

# ---------- 1) tailclf: 하위 20% 확률 (script 25와 동일 패널·프로토콜, 이진 타깃) ----------
mac = V3.macro_features(p, sd, lag=1)
extra_all = V3.extra_at_signals(p, f, sd, to_daily=to_daily)
panel = V3.cross_section_panel(p, f, sd, mac, extra=extra_all)
del extra_all, mac
gc.collect()
panel = panel[panel["year"] >= 2010].copy()
FEATS = V3.STOCK_FEATS
panel[FEATS] = panel[FEATS].clip(-2.5, 2.5)
preds = []
for vy in range(2016, 2027):
    tr = panel[(panel["sd"].dt.year < vy) & (panel["sd"].dt.year >= 2010)].copy()
    tr = tr[~((tr["sd"].dt.year == vy - 1) & (tr["sd"].dt.month == 12))]
    va = panel[panel["sd"].dt.year == vy].copy()
    tr = tr.dropna(subset=["fwd_rank"])
    ytr = (tr["fwd_rank"] <= 0.2).astype(int).to_numpy()
    clf = LogisticRegression(C=1.0, max_iter=1000).fit(tr[FEATS].fillna(0.0).to_numpy(), ytr)
    p_va = va[FEATS].fillna(0.0)
    va["prob_bottom"] = clf.predict_proba(p_va.to_numpy())[:, 1]
    preds.append(va[["sd", "code", "fwd_ret", "fwd_rank", "prob_bottom", "year"]])
    print("tailclf trained", vy, len(tr), round(va["prob_bottom"].mean(), 3), flush=True)
tp = pd.concat(preds, ignore_index=True)
tp.to_csv(RES / "v3_r9_tailclf_predictions.csv", index=False)
ics = []
for _, g in tp.groupby("sd"):
    x = g[["prob_bottom", "fwd_ret"]].dropna()
    if len(x) >= 30:
        ics.append(spearmanr(x["prob_bottom"], x["fwd_ret"]).statistic)
ics = pd.Series(ics)
tc = pd.DataFrame([{"n_months": len(ics), "ic_mean_prob_vs_ret": ics.mean(), "ic_std": ics.std(ddof=1),
                    "t": ics.mean() / ics.std(ddof=1) * np.sqrt(len(ics)), "neg_share": (ics < 0).mean()}])
tc.to_csv(RES / "v3_r9_tailclf_ic.csv", index=False)
print("tailclf IC(prob_bottom vs fwd_ret, 음수면 좋음):", tc.round(4).to_string(index=False), flush=True)
tail_by_sd = {a: g.set_index("code")["prob_bottom"].astype(float) for a, g in tp.groupby("sd")}
del panel, tp
gc.collect()

# ---------- 2) 사후 look → 행렬 구성 ----------
to20 = to_daily.rolling(20, min_periods=10).mean()
extra2_q = None
pred = pd.read_csv(RES / "v3_ml_predictions.csv", parse_dates=["sd"], dtype={"code": str})
ridge_by_sd = {a: g.set_index("code")["pred_ridge"].astype(float) for a, g in pred.groupby("sd")}
p.pop("ret", None)
gc.collect()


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


def z4_score(a, codes):
    parts = pd.concat([
        L.rank_z(f["r252_21"].loc[a, codes]).rename("m"),
        L.rank_z(-f["vol60"].loc[a, codes]).rename("v"),
        L.rank_z(f["ma_gap"].loc[a, codes]).rename("t"),
        L.rank_z(-idio_q.loc[a, codes]).rename("i"),
    ], axis=1)
    n_ok = parts.notna().sum(axis=1)
    out = parts.mean(axis=1)
    out[n_ok < 3] = np.nan
    return out


def build_rows(ml_model="ridge", ml_drop=30, lam=0.5, vol_drop=20, z4=False, monthly=False):
    use_pairs = pairs if monthly else q_pairs
    rows = {}
    for a, b in use_pairs:
        sel = clean_mcap(a)
        if sel is None:
            continue
        v = f["vol60"].loc[a, sel.index].astype(float).dropna()
        if len(v) >= vol_drop + 30:
            sel = sel.drop(v.nlargest(vol_drop).index)
        if ml_drop > 0 and a.year >= 2016:
            pm = (tail_by_sd if ml_model == "tailclf" else ridge_by_sd).get(a)
            if pm is not None:
                pm = pm.reindex(sel.index).dropna()
                if len(pm) >= ml_drop + 30:
                    sel = sel.drop(pm.nlargest(ml_drop).index if ml_model == "tailclf" else pm.nsmallest(ml_drop).index)
        z = z4_score(a, sel.index.tolist()) if z4 else L.factor_z(f, a, sel.index.tolist())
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


BASE = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, exposure=light_e, min_trade=0.05, max_weight=0.30)
variants = {
    "FINAL_cap25": (dict(), dict(BASE, max_weight=0.25)),
    "FINAL_cap35": (dict(), dict(BASE, max_weight=0.35)),
    "FINAL_monthly_cap30": (dict(monthly=True), dict(BASE)),
    "FINAL_tailclf_cap30": (dict(ml_model="tailclf"), dict(BASE)),
    "FINAL_cap30_z4": (dict(z4=True), dict(BASE)),
}
navs, mets = {}, {}
navs["FINAL_cap30"] = pd.read_csv(CACHE / "FINAL_cap30__net.csv", index_col=0, parse_dates=True).iloc[:, 0]
mets["FINAL_cap30"] = json.loads((CACHE / "FINAL_cap30__net.json").read_text())
for nm, (kw, cfg) in variants.items():
    w = build_rows(**kw)
    nav, m = cached_run(nm, w, cfg)
    navs[nm], mets[nm] = nav, m
    print("ran", nm, round(m["cagr"] * 100, 2), round(m["sharpe"], 3), round(m["mdd"] * 100, 1), "turn", round(m["ann_turnover"], 2), flush=True)
navs["KOSPI200"] = L.idx_nav(p, "idx_k200"); mets["KOSPI200"] = metrics_v1(navs["KOSPI200"])
navs["FINAL_cap20"] = pd.read_csv(CACHE / "FINAL_cap20__net.csv", index_col=0, parse_dates=True).iloc[:, 0]
mets["FINAL_cap20"] = json.loads((CACHE / "FINAL_cap20__net.json").read_text())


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
tab = pd.DataFrame(rows); tab.to_csv(RES / "v3_r9_table.csv", index=False)
k = tab[tab["strategy"] == "KOSPI200"].iloc[0]
ver = []
for _, r in tab.iterrows():
    if r["strategy"] == "KOSPI200":
        continue
    ok_oos = (r["oos_cagr"] >= k["oos_cagr"] - 0.01) and (r["oos_sharpe"] >= k["oos_sharpe"]) and (r["oos_mdd"] > k["oos_mdd"])
    ok_full = (r["cagr_full"] >= k["cagr_full"] - 0.01) and (r["sharpe_full"] >= k["sharpe_full"]) and (r["mdd_full"] > k["mdd_full"])
    ver.append({"strategy": r["strategy"], "pass_OOS": bool(ok_oos), "pass_full": bool(ok_full),
                "dSharpe_oos_vs_cap30": r["oos_sharpe"] - tab.loc[tab["strategy"] == "FINAL_cap30", "oos_sharpe"].iloc[0]})
ver = pd.DataFrame(ver); ver.to_csv(RES / "v3_r9_verdict.csv", index=False)

pd.set_option("display.width", 300)
sh = tab.copy()
for c in ["cagr_full", "mdd_full", "oos_cagr", "oos_mdd", "oos1624_cagr", "oos2526_cagr"]:
    sh[c] = (sh[c].astype(float) * 100).round(2)
for c in ["sharpe_full", "oos_sharpe", "oos1624_sharpe", "oos2526_sharpe"]:
    sh[c] = sh[c].round(3)
sh["ann_turnover"] = sh["ann_turnover"].round(2); sh["avg_eff_n"] = sh["avg_eff_n"].round(1); sh["cost_paid"] = sh["cost_paid"].round(2)
print("\n=== R9 TABLE ===")
print(sh[["strategy", "cagr_full", "sharpe_full", "mdd_full", "oos_cagr", "oos_sharpe", "oos_mdd", "ann_turnover", "avg_eff_n",
         "cost_paid", "oos1624_cagr", "oos2526_cagr"]].to_string(index=False))
print("\n=== VERDICT ===")
print(ver.round(4).to_string(index=False))
