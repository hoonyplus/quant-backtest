"""v3 R5 사전등록 (results/v3_r5_preregistration.md): 최종 후보 volScreen20 동결 + 강건성·스트레스·부트스트랩·회귀."""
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


def tilt_rows(vol_drop=20, lam=0.5, ml_drop=0, diag=False):
    rows = {}
    excluded_log = {}
    for a, b in q_pairs:
        sel = clean_mcap(a)
        if sel is None:
            continue
        if vol_drop > 0:
            v = f["vol60"].loc[a, sel.index].astype(float).dropna()
            if len(v) >= vol_drop + 30:
                drop = v.nlargest(vol_drop).index.tolist()
                if diag:
                    excluded_log[a] = drop
                sel = sel.drop(drop)
        if ml_drop > 0 and a.year >= 2016 and a in pred_by_sd:
            pm = pred_by_sd[a].reindex(sel.index).dropna()
            if len(pm) >= ml_drop + 30:
                sel = sel.drop(pm.nsmallest(ml_drop).index)
        z = L.factor_z(f, a, sel.index.tolist())
        if z.notna().sum() < 30:
            continue
        w = sel * np.exp(lam * z.reindex(sel.index).fillna(0.0))
        rows[b] = w / w.sum()
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0), excluded_log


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


def shift_exec(idx, n=1):
    out = []
    for d in idx:
        pos = cal.get_loc(d)
        out.append(cal[pos + n] if pos + n < len(cal) else pd.NaT)
    return pd.DatetimeIndex(out)


BASE_CFG = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, exposure=light_e, min_trade=0.05)
variants = {
    "TILT05_volScreen20": dict(vol_drop=20, lam=0.5, cfg={}),
    "volScreen10": dict(vol_drop=10, lam=0.5, cfg={}),
    "volScreen30": dict(vol_drop=30, lam=0.5, cfg={}),
    "volScreen20_lam04": dict(vol_drop=20, lam=0.4, cfg={}),
    "volScreen20_lam06": dict(vol_drop=20, lam=0.6, cfg={}),
    "volScreen20_band01": dict(vol_drop=20, lam=0.5, cfg=dict(band_rel=0.1)),
    "volScreen20_band03": dict(vol_drop=20, lam=0.5, cfg=dict(band_rel=0.3)),
    "volScreen20_ML30_diag": dict(vol_drop=20, lam=0.5, ml_drop=30, cfg={}),
}
navs, mets = {}, {}
W_base = None
for nm, spec in variants.items():
    w, _ = tilt_rows(vol_drop=spec["vol_drop"], lam=spec["lam"], ml_drop=spec.get("ml_drop", 0))
    if nm == "TILT05_volScreen20":
        W_base = w
    cfg = dict(BASE_CFG); cfg.update(spec["cfg"])
    nav, m = cached_run(nm, w, cfg)
    navs[nm], mets[nm] = nav, m
    print("ran", nm, round(m["cagr"] * 100, 2), round(m["sharpe"], 3), round(m["mdd"] * 100, 1), flush=True)

# 스트레스
w_delay = W_base.copy(); w_delay.index = shift_exec(W_base.index, 1); w_delay = w_delay[~w_delay.index.isna()]
light_delay = light_e.copy(); light_delay.index = shift_exec(light_e.index, 1)
light_delay = light_delay[~light_delay.index.isna()]; light_delay = light_delay[~light_delay.index.duplicated()]
stress = {
    "volScreen20_delay1_slip03": (w_delay, dict(BASE_CFG, exposure=light_delay), SLIP03),
    "volScreen20_slip03": (W_base, dict(BASE_CFG), SLIP03),
    "volScreen20_slip2x": (W_base, dict(BASE_CFG), SLIP2),
}
for nm, (w, cfg, cost) in stress.items():
    nav, m = cached_run(nm, w, cfg, cost=cost)
    navs[nm], mets[nm] = nav, m
    print("ran", nm, round(m["cagr"] * 100, 2), round(m["sharpe"], 3), round(m["mdd"] * 100, 1), flush=True)

navs["KOSPI200"] = L.idx_nav(p, "idx_k200")
mets["KOSPI200"] = metrics_v1(navs["KOSPI200"])
navs["TILT05"] = pd.read_csv(CACHE / "TILT05__net.csv", index_col=0, parse_dates=True).iloc[:, 0]
mets["TILT05"] = json.loads((CACHE / "TILT05__net.json").read_text())
navs["TILT05_MLscreen"] = pd.read_csv(CACHE / "TILT05_MLscreen__net.csv", index_col=0, parse_dates=True).iloc[:, 0]
mets["TILT05_MLscreen"] = json.loads((CACHE / "TILT05_MLscreen__net.json").read_text())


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
                 "oos_cagr": oa.get("cagr"), "oos_sharpe": oa.get("sharpe"), "oos_mdd": oa.get("mdd"), "oos_calmar": oa.get("calmar"),
                 "oos1624_cagr": o24.get("cagr"), "oos1624_sharpe": o24.get("sharpe"),
                 "oos2526_cagr": o26.get("cagr"), "oos2526_sharpe": o26.get("sharpe")})
tab = pd.DataFrame(rows)
tab.to_csv(RES / "v3_r5_table.csv", index=False)
k = tab[tab["strategy"] == "KOSPI200"].iloc[0]
verdict = []
for _, r in tab.iterrows():
    if r["strategy"] == "KOSPI200":
        continue
    ok_oos = (r["oos_cagr"] >= k["oos_cagr"] - 0.01) and (r["oos_sharpe"] >= k["oos_sharpe"]) and (r["oos_mdd"] > k["oos_mdd"])
    ok_full = (r["cagr_full"] >= k["cagr_full"] - 0.01) and (r["sharpe_full"] >= k["sharpe_full"]) and (r["mdd_full"] > k["mdd_full"])
    verdict.append({"strategy": r["strategy"], "pass_OOS": bool(ok_oos), "pass_full": bool(ok_full),
                    "dCAGR_oos": r["oos_cagr"] - k["oos_cagr"], "dSharpe_oos": r["oos_sharpe"] - k["oos_sharpe"], "dMDD_oos": r["oos_mdd"] - k["oos_mdd"]})
verdict = pd.DataFrame(verdict)
verdict.to_csv(RES / "v3_r5_verdict.csv", index=False)

# ---------- 블록 부트스트랩 ----------
rng = np.random.default_rng(20261222)


def block_boot(nav_s, nav_b, start, label, block=12, nboot=2000):
    rs = V3.monthly_ret(nav_s).loc[start:]
    rb = V3.monthly_ret(nav_b).reindex(rs.index).fillna(0.0)
    ex = (rs - rb).to_numpy()
    n = len(ex)
    means, shd = [], []
    for _ in range(nboot):
        idx = []
        while len(idx) < n:
            st = rng.integers(0, n)
            idx.extend(range(st, st + block))
        idx = np.array(idx[:n]) % n
        means.append(ex[idx].mean() * 12.0)
        s = rs.to_numpy()[idx]; b = rb.to_numpy()[idx]
        shd.append((s.mean() / s.std() * np.sqrt(12)) - (b.mean() / b.std() * np.sqrt(12)))
    means = np.array(means); shd = np.array(shd)
    return {"strategy": label, "period": start, "n_months": n, "alpha_ann": ex.mean() * 12.0,
            "ci_lo": np.percentile(means, 2.5), "ci_hi": np.percentile(means, 97.5), "p_alpha_pos": float((means > 0).mean()),
            "sharpe_diff_obs": float(shd.mean()), "sharpe_diff_ci_lo": float(np.percentile(shd, 2.5)),
            "sharpe_diff_ci_hi": float(np.percentile(shd, 97.5))}


boots = []
for nm in ["TILT05_volScreen20", "TILT05_MLscreen", "TILT05", "volScreen20_ML30_diag"]:
    for start in ["2010-01-31", "2016-01-31"]:
        boots.append(block_boot(navs[nm], navs["KOSPI200"], start, nm))
boot = pd.DataFrame(boots)
boot.to_csv(RES / "v3_r5_bootstrap.csv", index=False)

# ---------- KOSPI200 대비 회귀(월간): 베타·연알파·TE·IR ----------
def reg_stats(nav_s, nav_b, start):
    rs = V3.monthly_ret(nav_s).loc[start:]
    rb = V3.monthly_ret(nav_b).reindex(rs.index).fillna(0.0)
    x, y = rb.to_numpy(), rs.to_numpy()
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    te = resid.std(ddof=1) * np.sqrt(12)
    ex = (y - x).mean() * 12
    return {"start": start, "n_months": len(rs), "beta": b, "alpha_ann": a * 12, "te_ann": te,
            "ir_excess": ex / te if te > 0 else np.nan, "mean_excess_ann": ex}


regs = []
for nm in ["TILT05_volScreen20", "TILT05_MLscreen", "TILT05", "KOSPI"]:
    if nm == "KOSPI":
        s = p["idx_kospi"]["close"]
        navx = s / s.loc["2010-01-04"] * 1e8
    else:
        navx = navs[nm]
    for start in ["2010-01-31", "2016-01-31"]:
        d = reg_stats(navx, navs["KOSPI200"], start); d["strategy"] = nm
        regs.append(d)
regdf = pd.DataFrame(regs)
regdf.to_csv(RES / "v3_r5_regression.csv", index=False)

# ---------- 스크린 진단(vol 상위 20 제외) ----------
_, excl_log = tilt_rows(vol_drop=20, lam=0.5, diag=True)
srows = []
for i in range(len(q_pairs) - 1):
    a, _ = q_pairs[i]
    nxt = q_pairs[i + 1][0]
    if a not in excl_log:
        continue
    drop = excl_log[a]
    sel = clean_mcap(a)
    keep = sel.index.difference(drop)
    ret = (close.loc[nxt] / close.loc[a] - 1.0).astype(float)
    r_drop, r_keep = ret.reindex(drop).mean(), ret.reindex(keep).mean()
    srows.append({"signal_date": a.date(), "next_date": nxt.date(), "excluded_ret": r_drop, "kept_ret": r_keep,
                  "diff_keep_minus_excl": r_keep - r_drop, "hit": bool(r_drop < r_keep)})
sdiag = pd.DataFrame(srows)
sdiag.to_csv(RES / "v3_r5_screen_diag.csv", index=False)

# 연도별
yr_rows = {}
for nm in ["TILT05_volScreen20", "volScreen10", "volScreen30", "volScreen20_lam04", "volScreen20_lam06",
           "volScreen20_band01", "volScreen20_band03", "volScreen20_ML30_diag", "TILT05", "TILT05_MLscreen", "KOSPI200"]:
    nav = navs[nm]
    y = nav.resample("YE").last(); prev = y.shift(1); prev.iloc[0] = nav.iloc[0]
    yr = (y / prev - 1) * 100; yr.index = yr.index.year
    yr_rows[nm] = yr
pd.DataFrame(yr_rows).to_csv(RES / "v3_r5_yearly.csv")
pd.DataFrame(navs).to_csv(RES / "v3_r5_nav.csv")

pd.set_option("display.width", 320)
show = tab.copy()
for c in ["cagr_full", "mdd_full", "vol_full", "oos_cagr", "oos_mdd", "oos1624_cagr", "oos2526_cagr"]:
    show[c] = (show[c].astype(float) * 100).round(2)
for c in ["sharpe_full", "oos_sharpe", "oos_calmar", "oos1624_sharpe", "oos2526_sharpe"]:
    show[c] = show[c].round(3)
show["ann_turnover"] = show["ann_turnover"].round(2); show["avg_holdings"] = show["avg_holdings"].round(1)
show["avg_cash"] = (show["avg_cash"].astype(float) * 100).round(1); show["cost_paid"] = show["cost_paid"].round(2)
print("\n=== R5 TABLE ===")
print(show[["strategy", "cagr_full", "sharpe_full", "mdd_full", "oos_cagr", "oos_sharpe", "oos_mdd", "ann_turnover",
            "avg_holdings", "cost_paid", "oos1624_cagr", "oos1624_sharpe", "oos2526_cagr", "oos2526_sharpe"]].to_string(index=False))
print("\n=== VERDICT ===")
print(verdict.round(4).to_string(index=False))
print("\n=== BOOTSTRAP ===")
print(boot.round(4).to_string(index=False))
print("\n=== REGRESSION vs KOSPI200 (monthly) ===")
print(regdf.round(4).to_string(index=False))
print("\n=== VOL SCREEN DIAG ===")
print("n_quarters", len(sdiag), "mean diff keep-excl %", round(sdiag["diff_keep_minus_excl"].mean() * 100, 2),
      "hit_rate", round(sdiag["hit"].mean(), 3), "mean excl %", round(sdiag["excluded_ret"].mean() * 100, 2),
      "mean kept %", round(sdiag["kept_ret"].mean() * 100, 2))
print("\n=== YEARLY ===")
print(pd.DataFrame(yr_rows).round(1).to_string())
