"""v3 R10: R9 교체 조건 검증 — FINAL_tailclf_cap30 스트레스(지연+슬립0.3, 슬립0.3, 슬립2x)·부트스트랩·회귀·하위기간.

R9 사전 규칙: OOS Sharpe가 FINAL_cap30(0.620) 대비 +0.02 이상(+0.640 이상)이고 스트레스 유지 시 교체.
관측 +0.048 → 스트레스 통과 여부로 최종 결정.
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
tp = pd.read_csv(RES / "v3_r9_tailclf_predictions.csv", parse_dates=["sd"], dtype={"code": str})
tail_by_sd = {a: g.set_index("code")["prob_bottom"].astype(float) for a, g in tp.groupby("sd")}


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


rows = {}
for a, b in q_pairs:
    sel = clean_mcap(a)
    if sel is None:
        continue
    v = f["vol60"].loc[a, sel.index].astype(float).dropna()
    if len(v) >= 50:
        sel = sel.drop(v.nlargest(20).index)
    if a.year >= 2016 and a in tail_by_sd:
        pm = tail_by_sd[a].reindex(sel.index).dropna()
        if len(pm) >= 60:
            sel = sel.drop(pm.nlargest(30).index)
    z = L.factor_z(f, a, sel.index.tolist())
    if z.notna().sum() < 30:
        continue
    w = sel * np.exp(0.5 * z.reindex(sel.index).fillna(0.0))
    rows[b] = w / w.sum()
W = pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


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


CFG = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, exposure=light_e, min_trade=0.05, max_weight=0.30)
navs, mets = {}, {}
navs["FINAL_tailclf_cap30"], mets["FINAL_tailclf_cap30"] = cached_run("FINAL_tailclf_cap30", W, CFG)
w_delay = W.copy(); w_delay.index = shift_exec(W.index, 1); w_delay = w_delay[~w_delay.index.isna()]
light_delay = light_e.copy(); light_delay.index = shift_exec(light_e.index, 1)
light_delay = light_delay[~light_delay.index.isna()]; light_delay = light_delay[~light_delay.index.duplicated()]
for nm, (w, cfg, cost) in {
    "FINAL_tailclf_cap30_delay1_slip03": (w_delay, dict(CFG, exposure=light_delay), SLIP03),
    "FINAL_tailclf_cap30_slip03": (W, dict(CFG), SLIP03),
    "FINAL_tailclf_cap30_slip2x": (W, dict(CFG), SLIP2),
}.items():
    nav, m = cached_run(nm, w, cfg, cost=cost)
    navs[nm], mets[nm] = nav, m
    print("ran", nm, round(m["cagr"] * 100, 2), round(m["sharpe"], 3), round(m["mdd"] * 100, 1), flush=True)

navs["KOSPI200"] = L.idx_nav(p, "idx_k200"); mets["KOSPI200"] = metrics_v1(navs["KOSPI200"])
for nm in ["FINAL_cap30", "FINAL_cap20", "TILT05_volScreen20"]:
    navs[nm] = pd.read_csv(CACHE / f"{nm}__net.csv", index_col=0, parse_dates=True).iloc[:, 0]
    mets[nm] = json.loads((CACHE / f"{nm}__net.json").read_text())


def cost_paid(m, nav):
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    tot = m.get("commission_krw", 0) + m.get("tax_krw", 0) + m.get("slippage_krw", 0)
    return tot / float(nav.mean()) / yrs * 100


tr = []
for nm, nav in navs.items():
    m = mets[nm]
    rf = metrics_v1(nav)
    ro = V3.oos_monthly(nav)
    oa = V3.monthly_metrics(ro.loc["2016-01-31":"2026-12-31"], nm)
    o24 = V3.monthly_metrics(ro.loc["2016-01-31":"2024-12-31"], nm)
    o26 = V3.monthly_metrics(ro.loc["2025-01-31":"2026-12-31"], nm)
    tr.append({"strategy": nm, "cagr_full": rf["cagr"], "sharpe_full": rf["sharpe"], "mdd_full": rf["mdd"], "vol_full": rf["vol"],
               "ann_turnover": m.get("ann_turnover", np.nan), "avg_holdings": m.get("avg_holdings", np.nan),
               "avg_eff_n": m.get("avg_eff_n", np.nan), "avg_cash": m.get("avg_cash", 0.0),
               "cost_paid": cost_paid(m, nav) if nm != "KOSPI200" else 0.0,
               "oos_cagr": oa.get("cagr"), "oos_sharpe": oa.get("sharpe"), "oos_mdd": oa.get("mdd"),
               "oos1624_cagr": o24.get("cagr"), "oos1624_sharpe": o24.get("sharpe"),
               "oos2526_cagr": o26.get("cagr"), "oos2526_sharpe": o26.get("sharpe")})
tab = pd.DataFrame(tr); tab.to_csv(RES / "v3_r10_table.csv", index=False)
k = tab[tab["strategy"] == "KOSPI200"].iloc[0]
ver = []
for _, r in tab.iterrows():
    if r["strategy"] == "KOSPI200":
        continue
    ok_oos = (r["oos_cagr"] >= k["oos_cagr"] - 0.01) and (r["oos_sharpe"] >= k["oos_sharpe"]) and (r["oos_mdd"] > k["oos_mdd"])
    ok_full = (r["cagr_full"] >= k["cagr_full"] - 0.01) and (r["sharpe_full"] >= k["sharpe_full"]) and (r["mdd_full"] > k["mdd_full"])
    ver.append({"strategy": r["strategy"], "pass_OOS": bool(ok_oos), "pass_full": bool(ok_full)})
ver = pd.DataFrame(ver); ver.to_csv(RES / "v3_r10_verdict.csv", index=False)

rng = np.random.default_rng(20261223)


def block_boot(nav_s, nav_b, start, label, block=12, nboot=2000):
    rs = V3.monthly_ret(nav_s).loc[start:]
    rb = V3.monthly_ret(nav_b).reindex(rs.index).fillna(0.0)
    ex = (rs - rb).to_numpy(); n = len(ex)
    means, shd = [], []
    for _ in range(nboot):
        idx = []
        while len(idx) < n:
            st = rng.integers(0, n); idx.extend(range(st, st + block))
        idx = np.array(idx[:n]) % n
        means.append(ex[idx].mean() * 12.0)
        s = rs.to_numpy()[idx]; b = rb.to_numpy()[idx]
        shd.append((s.mean() / s.std() * np.sqrt(12)) - (b.mean() / b.std() * np.sqrt(12)))
    means = np.array(means); shd = np.array(shd)
    return {"strategy": label, "period": start, "n_months": n, "alpha_ann": ex.mean() * 12.0,
            "ci_lo": np.percentile(means, 2.5), "ci_hi": np.percentile(means, 97.5), "p_alpha_pos": float((means > 0).mean()),
            "sharpe_diff_obs": float(shd.mean()), "sharpe_diff_ci_lo": float(np.percentile(shd, 2.5)),
            "sharpe_diff_ci_hi": float(np.percentile(shd, 97.5))}


boot = pd.DataFrame([block_boot(navs["FINAL_tailclf_cap30"], navs["KOSPI200"], st, "FINAL_tailclf_cap30")
                     for st in ["2010-01-31", "2016-01-31"]])
boot.to_csv(RES / "v3_r10_bootstrap.csv", index=False)
regs = []
for st in ["2010-01-31", "2016-01-31"]:
    rs = V3.monthly_ret(navs["FINAL_tailclf_cap30"]).loc[st:]; rb = V3.monthly_ret(navs["KOSPI200"]).reindex(rs.index).fillna(0)
    x, y = rb.to_numpy(), rs.to_numpy(); b, a = np.polyfit(x, y, 1); res = y - (a + b * x)
    te = res.std(ddof=1) * np.sqrt(12); ex = (y - x).mean() * 12
    regs.append({"strategy": "FINAL_tailclf_cap30", "start": st, "n_months": len(rs), "beta": b, "alpha_ann": a * 12, "te_ann": te,
                 "ir_excess": ex / te, "mean_excess_ann": ex})
regdf = pd.DataFrame(regs); regdf.to_csv(RES / "v3_r10_regression.csv", index=False)
yr = {}
for nm in ["FINAL_tailclf_cap30", "FINAL_cap30", "FINAL_cap20", "TILT05_volScreen20", "KOSPI200"]:
    nav = navs[nm]; y = nav.resample("YE").last(); prev = y.shift(1); prev.iloc[0] = nav.iloc[0]
    s = (y / prev - 1) * 100; s.index = s.index.year; yr[nm] = s
pd.DataFrame(yr).to_csv(RES / "v3_r10_yearly.csv")

pd.set_option("display.width", 300)
sh = tab.copy()
for c in ["cagr_full", "mdd_full", "oos_cagr", "oos_mdd", "oos1624_cagr", "oos2526_cagr"]:
    sh[c] = (sh[c].astype(float) * 100).round(2)
for c in ["sharpe_full", "oos_sharpe", "oos1624_sharpe", "oos2526_sharpe"]:
    sh[c] = sh[c].round(3)
sh["ann_turnover"] = sh["ann_turnover"].round(2); sh["avg_eff_n"] = sh["avg_eff_n"].round(1); sh["cost_paid"] = sh["cost_paid"].round(2)
print("\n=== R10 TABLE ===")
print(sh[["strategy", "cagr_full", "sharpe_full", "mdd_full", "oos_cagr", "oos_sharpe", "oos_mdd", "ann_turnover", "avg_eff_n",
         "cost_paid", "oos1624_cagr", "oos1624_sharpe", "oos2526_cagr", "oos2526_sharpe"]].to_string(index=False))
print("\n=== VERDICT ==="); print(ver.to_string(index=False))
print("\n=== BOOTSTRAP ==="); print(boot.round(4).to_string(index=False))
print("\n=== REGRESSION ==="); print(regdf.round(4).to_string(index=False))
print("\n=== YEARLY ==="); print(pd.DataFrame(yr).round(1).to_string())
