"""v3 R4 사전등록 (results/v3_r4_preregistration.md): TILT05_MLscreen 후보 동결 + 대조 스크린 검증."""
import gc
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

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
q_sds = sorted(set(a for a, _ in q_pairs))
NET = CostModel(tax_fn=kospi_tax_rate, label="net")
to_daily = (p["close"] * V3.split_factor_daily(p) * p["volume"]).astype(np.float32)
p = {k: v for k, v in p.items() if k != "volume"}
gc.collect()
to20 = to_daily.rolling(20, min_periods=10).mean()
light_e = L.regime_exposure(f, sd, ed, light=0.5)["e"]
print("setup", flush=True)

# ---------- 반기 재학습 ML 예측 ----------
mac = V3.macro_features(p, sd, lag=1)
extra = V3.extra_at_signals(p, f, sd, to_daily=to_daily)
extra2 = V3.extra2_at_signals(p, f, pd.DatetimeIndex(q_sds), to_daily=to_daily)
idio = extra2["idio_vol60"]
del extra2
p = {k: v for k, v in p.items() if k != "ret"}
gc.collect()
panel = V3.cross_section_panel(p, f, sd, mac, extra=extra)
panel = panel[panel["year"] >= 2010].reset_index(drop=True)
FEATS = V3.STOCK_FEATS
del extra, mac
gc.collect()
semi = []
for vy in range(2016, 2027):
    for half in (0, 1):
        va = panel[(panel["year"] == vy) & (panel["sd"].dt.month.isin([1, 2, 3, 4, 5, 6] if half == 0 else [7, 8, 9, 10, 11, 12]))].copy()
        if len(va) == 0:
            continue
        first_val = va["sd"].min()
        tr = panel[(panel["sd"] < first_val)].dropna(subset=["fwd_rank"])
        last_tr = tr["sd"].max()
        tr = tr[tr["sd"] < last_tr]  # embargo: 직전 신호월 라벨 제외
        Xtr = tr[FEATS].clip(-2.5, 2.5).fillna(0.0).to_numpy()
        ytr = tr["fwd_rank"].to_numpy()
        Xva = va[FEATS].clip(-2.5, 2.5).fillna(0.0).to_numpy()
        model = Ridge(alpha=1.0).fit(Xtr, ytr)
        va["pred_ridge_semi"] = model.predict(Xva)
        semi.append(va[["sd", "code", "pred_ridge_semi"]])
semi = pd.concat(semi, ignore_index=True)
semi.to_csv(RES / "v3_r4_pred_semi.csv", index=False)
pred_semi_by_sd = {a: g.set_index("code")["pred_ridge_semi"].astype(float) for a, g in semi.groupby("sd")}
pred = pd.read_csv(RES / "v3_ml_predictions.csv", parse_dates=["sd"], dtype={"code": str})
pred_by_sd = {a: g.set_index("code")["pred_ridge"].astype(float) for a, g in pred.groupby("sd")}
del panel
gc.collect()
print("semi predictions", semi.shape, flush=True)

# ---------- 스크린용 extra2 (분기 신호일만) — 위에서 이미 계산 ----------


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


def drop_ml(a, idx, n, src):
    if a.year < 2016 or a not in src:
        return []
    pm = src[a].reindex(idx).dropna()
    if len(pm) < 30:
        return []
    return pm.nsmallest(n).index.tolist()


def tilt_rows(screen=None):
    rows = {}
    for a, b in q_pairs:
        sel = clean_mcap(a)
        if sel is None:
            continue
        drop = []
        if screen == "ml20":
            drop = drop_ml(a, sel.index, 20, pred_by_sd)
        elif screen == "ml10":
            drop = drop_ml(a, sel.index, 10, pred_by_sd)
        elif screen == "ml30":
            drop = drop_ml(a, sel.index, 30, pred_by_sd)
        elif screen == "semi20":
            drop = drop_ml(a, sel.index, 20, pred_semi_by_sd)
        elif screen == "idio20":
            v = idio.loc[a, sel.index].astype(float).dropna()
            if len(v) >= 30:
                drop = v.nlargest(20).index.tolist()
        elif screen == "vol20":
            v = f["vol60"].loc[a, sel.index].astype(float).dropna()
            if len(v) >= 30:
                drop = v.nlargest(20).index.tolist()
        if drop:
            sel = sel.drop(drop)
        if len(sel) < 30:
            sel = clean_mcap(a)
        z = L.factor_z(f, a, sel.index.tolist())
        if z.notna().sum() < 30:
            continue
        w = sel * np.exp(0.5 * z.reindex(sel.index).fillna(0.0))
        rows[b] = w / w.sum()
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


BASE_CFG = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, exposure=light_e, min_trade=0.05)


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


CANDS = {"TILT05_MLscreen": "ml20", "TILT05_idioScreen20": "idio20", "TILT05_volScreen20": "vol20",
         "TILT05_MLscreen10": "ml10", "TILT05_MLscreen30": "ml30", "TILT05_MLscreen_semi": "semi20"}
navs, mets = {}, {}
for nm, scr in CANDS.items():
    w = tilt_rows(scr)
    nav, m = cached_run(nm, w, BASE_CFG)
    navs[nm], mets[nm] = nav, m
    print("ran", nm, round(m["cagr"] * 100, 2), round(m["sharpe"], 3), round(m["mdd"] * 100, 1), flush=True)
navs["TILT05"] = pd.read_csv(CACHE / "TILT05__net.csv", index_col=0, parse_dates=True).iloc[:, 0]
mets["TILT05"] = json.loads((CACHE / "TILT05__net.json").read_text())
navs["KOSPI200"] = L.idx_nav(p, "idx_k200")
mets["KOSPI200"] = metrics_v1(navs["KOSPI200"])


def cost_paid(m, nav):
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    tot = m.get("commission_krw", 0) + m.get("tax_krw", 0) + m.get("slippage_krw", 0)
    return tot / float(nav.mean()) / yrs * 100


rows = []
for nm, nav in navs.items():
    m = mets[nm]
    r_full = metrics_v1(nav)
    ro = V3.oos_monthly(nav)
    o_all = V3.monthly_metrics(ro.loc["2016-01-31":"2026-12-31"], nm)
    o_24 = V3.monthly_metrics(ro.loc["2016-01-31":"2024-12-31"], nm)
    o_26 = V3.monthly_metrics(ro.loc["2025-01-31":"2026-12-31"], nm)
    rows.append({"strategy": nm, "cagr_full": r_full["cagr"], "sharpe_full": r_full["sharpe"], "mdd_full": r_full["mdd"],
                 "vol_full": r_full["vol"], "ann_turnover": m.get("ann_turnover", np.nan),
                 "avg_holdings": m.get("avg_holdings", np.nan), "avg_cash": m.get("avg_cash", 0.0),
                 "cost_paid": cost_paid(m, nav) if nm != "KOSPI200" else 0.0,
                 "oos_cagr": o_all.get("cagr"), "oos_sharpe": o_all.get("sharpe"), "oos_mdd": o_all.get("mdd"),
                 "oos1624_cagr": o_24.get("cagr"), "oos1624_sharpe": o_24.get("sharpe"),
                 "oos2526_cagr": o_26.get("cagr"), "oos2526_sharpe": o_26.get("sharpe")})
tab = pd.DataFrame(rows)
tab.to_csv(RES / "v3_r4_table.csv", index=False)

k = tab[tab["strategy"] == "KOSPI200"].iloc[0]
verdict = []
for _, r in tab.iterrows():
    if r["strategy"] == "KOSPI200":
        continue
    ok = (r["oos_cagr"] >= k["oos_cagr"] - 0.01) and (r["oos_sharpe"] >= k["oos_sharpe"]) and (r["oos_mdd"] > k["oos_mdd"])
    verdict.append({"strategy": r["strategy"], "pass_OOS": bool(ok), "dCAGR": r["oos_cagr"] - k["oos_cagr"],
                    "dSharpe": r["oos_sharpe"] - k["oos_sharpe"], "dMDD": r["oos_mdd"] - k["oos_mdd"]})
verdict = pd.DataFrame(verdict).sort_values("dCAGR", ascending=False)
verdict.to_csv(RES / "v3_r4_verdict.csv", index=False)

# ---------- 스크린 유효성 진단: 제외 vs 유지의 다음 분기 수익률 ----------
diag = []
for i in range(len(q_pairs) - 1):
    a, _ = q_pairs[i]
    if a.year < 2016:
        continue
    nxt = q_pairs[i + 1][0]
    sel = clean_mcap(a)
    if sel is None:
        continue
    pm = pred_by_sd.get(a, pd.Series(dtype=float)).reindex(sel.index).dropna()
    if len(pm) < 30:
        continue
    drop = pm.nsmallest(20).index
    keep = sel.index.difference(drop)
    ret = (close.loc[nxt] / close.loc[a] - 1.0).astype(float)
    r_drop = ret.reindex(drop).mean()
    r_keep = ret.reindex(keep).mean()
    diag.append({"signal_date": a.date(), "next_date": nxt.date(),
                           "excluded_ret": r_drop, "kept_ret": r_keep, "diff_keep_minus_excl": r_keep - r_drop,
                           "hit": bool(r_drop < r_keep)})
diag = pd.DataFrame(diag)
diag.to_csv(RES / "v3_r4_screen_diag.csv", index=False)

yr_rows = {}
for nm in list(navs.keys()):
    nav = navs[nm]
    y = nav.resample("YE").last(); prev = y.shift(1); prev.iloc[0] = nav.iloc[0]
    yr = (y / prev - 1) * 100; yr.index = yr.index.year
    yr_rows[nm] = yr
pd.DataFrame(yr_rows).to_csv(RES / "v3_r4_yearly.csv")
pd.DataFrame(navs).to_csv(RES / "v3_r4_nav.csv")

pd.set_option("display.width", 300)
show = tab.copy()
for c in ["cagr_full", "mdd_full", "vol_full", "oos_cagr", "oos_mdd", "oos1624_cagr", "oos2526_cagr"]:
    show[c] = (show[c].astype(float) * 100).round(2)
for c in ["sharpe_full", "oos_sharpe", "oos1624_sharpe", "oos2526_sharpe"]:
    show[c] = show[c].round(3)
show["ann_turnover"] = show["ann_turnover"].round(2); show["avg_holdings"] = show["avg_holdings"].round(1)
show["avg_cash"] = (show["avg_cash"].astype(float) * 100).round(1); show["cost_paid"] = show["cost_paid"].round(2)
print("\n=== R4 TABLE ===")
print(show[["strategy", "cagr_full", "sharpe_full", "mdd_full", "oos_cagr", "oos_sharpe", "oos_mdd", "ann_turnover",
            "cost_paid", "oos1624_cagr", "oos2526_cagr"]].to_string(index=False))
print("\n=== VERDICT ===")
print(verdict.round(4).to_string(index=False))
print("\n=== SCREEN DIAG (quarterly next-quarter returns, %) ===")
print("n_quarters", len(diag), "mean diff keep-excl %", round(diag["diff_keep_minus_excl"].mean() * 100, 2),
      "hit_rate", round(diag["hit"].mean(), 3),
      "mean excl %", round(diag["excluded_ret"].mean() * 100, 2), "mean kept %", round(diag["kept_ret"].mean() * 100, 2))
print(diag.round(4).to_string(index=False))
