"""v3 R3 사전등록 실험 (results/v3_r3_preregistration.md): TILT05 강건성 + ML 활용 후보 2개."""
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
cal = close.index
sd, ed = L.calendar(close)
pairs = [(a, b) for a, b in zip(sd, ed) if b >= pd.Timestamp(L.BT_START)]
q_pairs = [(a, b) for a, b in pairs if a.month in (3, 6, 9, 12)]
NET = CostModel(tax_fn=kospi_tax_rate, label="net")
SLIP2 = CostModel(0.00015, 0.002, kospi_tax_rate, "net_slip2x")
SLIP03 = CostModel(0.00015, 0.003, kospi_tax_rate, "net_slip03")

to_daily = (p["close"] * V3.split_factor_daily(p) * p["volume"]).astype(np.float32)
to20 = to_daily.rolling(20, min_periods=10).mean()
reg = L.regime_exposure(f, sd, ed, light=0.5)
light_e = reg["e"]
pred = pd.read_csv(RES / "v3_ml_predictions.csv", parse_dates=["sd"], dtype={"code": str})
pred_by_sd = {a: g.set_index("code")["pred_ridge"].astype(float) for a, g in pred.groupby("sd")}
print("setup done", len(q_pairs), flush=True)


def universe_at_limit(sdate, limit):
    m = f["universe_mask"].loc[sdate] & (f["rank_mcap"].loc[sdate] <= limit)
    return m[m].index.tolist()


def clean_mcap(sdate, topn, K, ulimit):
    uni = universe_at_limit(sdate, ulimit)
    if len(uni) < 50:
        return None
    mc = p["mcap"].loc[sdate, uni].astype(float)
    ann = to20.loc[sdate, uni].astype(float) * 252.0
    ratio = (mc / ann).replace([np.inf, -np.inf], np.nan)
    ok = ratio.notna() & (ratio > 0) & (ratio <= K) & (mc > 0)
    sel = mc[ok].sort_values(ascending=False).head(topn)
    return sel if len(sel) >= 30 else None


def tilt_rows(lam=0.5, topn=100, K=5.0, ulimit=200, mode=None):
    rows = {}
    for a, b in q_pairs:
        sel = clean_mcap(a, topn, K, ulimit)
        if sel is None:
            continue
        used_ml = False
        if mode is not None and a.year >= 2016 and a in pred_by_sd:
            pm = pred_by_sd[a].reindex(sel.index).astype(float)
            if pm.notna().sum() >= 30:
                used_ml = True
                if mode == "screen":
                    drop = pm.dropna().sort_values(ascending=True).index[:20]
                    sel = sel.drop(drop)
                    z = L.factor_z(f, a, sel.index.tolist())
                    w = sel * np.exp(lam * z.reindex(sel.index).fillna(0.0))
                elif mode == "mltilt":
                    r = pm.rank(pct=True)
                    zml = ((r - 0.5) * np.sqrt(12.0)).clip(-2.5, 2.5)
                    w = sel * np.exp(lam * zml.reindex(sel.index).fillna(0.0))
        if not used_ml:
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

# ---------- A. 이웃 변형 ----------
neigh = {
    "TILT05": None,  # R2 캐시 재사용
    "TILT04": dict(lam=0.4),
    "TILT06": dict(lam=0.6),
    "TILT05_band01": dict(lam=0.5, cfg=dict(band_rel=0.1)),
    "TILT05_band03": dict(lam=0.5, cfg=dict(band_rel=0.3)),
    "TILT05_top50": dict(lam=0.5, topn=50),
    "TILT05_univ150": dict(lam=0.5, ulimit=150),
    "TILT05_univ250": dict(lam=0.5, ulimit=250),
    "TILT05_MLscreen": dict(lam=0.5, mode="screen"),
    "TILT_ML05": dict(lam=0.5, mode="mltilt"),
}
navs, mets = {}, {}
for nm, kw in neigh.items():
    cfg = dict(BASE_CFG)
    if nm == "TILT05":
        w = tilt_rows(lam=0.5)
    else:
        kw = dict(kw)
        c = kw.pop("cfg", {})
        cfg.update(c)
        w = tilt_rows(**kw)
    nav, m = cached_run(nm, w, cfg)
    navs[nm] = nav
    mets[nm] = m
    print("ran", nm, round(m["cagr"] * 100, 2), round(m["sharpe"], 3), round(m["mdd"] * 100, 1), flush=True)

# ---------- A-2. 실행 스트레스 ----------
W_base = tilt_rows(lam=0.5)
w_delay = W_base.copy()
w_delay.index = shift_exec(W_base.index, 1)
w_delay = w_delay[~w_delay.index.isna()]
light_delay = light_e.copy()
light_delay.index = shift_exec(light_e.index, 1)
light_delay = light_delay[~light_delay.index.isna()]
light_delay = light_delay[~light_delay.index.duplicated()]

stress_defs = {
    "TILT05_delay1_slip03": (w_delay, dict(BASE_CFG, exposure=light_delay), SLIP03),
    "TILT05_slip03": (W_base, dict(BASE_CFG), SLIP03),
    "TILT05_slip2x": (W_base, dict(BASE_CFG), SLIP2),
}
for nm, (w, cfg, cost) in stress_defs.items():
    nav, m = cached_run(nm, w, cfg, cost=cost)
    navs[nm] = nav
    mets[nm] = m
    print("ran", nm, round(m["cagr"] * 100, 2), round(m["sharpe"], 3), round(m["mdd"] * 100, 1), flush=True)

# 벤치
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
    oos_all = V3.monthly_metrics(ro.loc["2016-01-31":"2026-12-31"], nm)
    oos_1624 = V3.monthly_metrics(ro.loc["2016-01-31":"2024-12-31"], nm)
    oos_2526 = V3.monthly_metrics(ro.loc["2025-01-31":"2026-12-31"], nm)
    rows.append({"strategy": nm, "cagr_full": r_full["cagr"], "sharpe_full": r_full["sharpe"], "mdd_full": r_full["mdd"],
                 "vol_full": r_full["vol"], "ann_turnover": m.get("ann_turnover", np.nan),
                 "avg_holdings": m.get("avg_holdings", np.nan), "avg_cash": m.get("avg_cash", 0.0),
                 "cost_paid": cost_paid(m, nav) if nm != "KOSPI200" else 0.0,
                 "oos_cagr": oos_all.get("cagr"), "oos_sharpe": oos_all.get("sharpe"), "oos_mdd": oos_all.get("mdd"),
                 "oos_calmar": oos_all.get("calmar"),
                 "oos1624_cagr": oos_1624.get("cagr"), "oos1624_sharpe": oos_1624.get("sharpe"),
                 "oos2526_cagr": oos_2526.get("cagr"), "oos2526_sharpe": oos_2526.get("sharpe")})
tab = pd.DataFrame(rows)
tab.to_csv(RES / "v3_r3_table.csv", index=False)

# 판정
k = tab[tab["strategy"] == "KOSPI200"].iloc[0]
verdict = []
for _, r in tab.iterrows():
    if r["strategy"] == "KOSPI200":
        continue
    ok = (r["oos_cagr"] >= k["oos_cagr"] - 0.01) and (r["oos_sharpe"] >= k["oos_sharpe"]) and (r["oos_mdd"] > k["oos_mdd"])
    verdict.append({"strategy": r["strategy"], "pass_OOS": bool(ok), "dCAGR": r["oos_cagr"] - k["oos_cagr"],
                    "dSharpe": r["oos_sharpe"] - k["oos_sharpe"], "dMDD": r["oos_mdd"] - k["oos_mdd"]})
verdict = pd.DataFrame(verdict).sort_values("dCAGR", ascending=False)
verdict.to_csv(RES / "v3_r3_verdict.csv", index=False)

# ---------- 블록 부트스트랩 ----------
rng = np.random.default_rng(20261221)


def block_boot(nav_s, nav_b, start, label, block=12, nboot=2000):
    rs = V3.monthly_ret(nav_s).loc[start:]
    rb = V3.monthly_ret(nav_b).reindex(rs.index).fillna(0.0)
    ex = (rs - rb).to_numpy()
    n = len(ex)
    means = []
    shdiff = []
    for _ in range(nboot):
        idx = []
        while len(idx) < n:
            st = rng.integers(0, n)
            idx.extend(range(st, st + block))
        idx = np.array(idx[:n]) % n
        x = ex[idx]
        means.append(x.mean() * 12.0)
        s = rs.to_numpy()[idx]; b = rb.to_numpy()[idx]
        shdiff.append((s.mean() / s.std() * np.sqrt(12)) - (b.mean() / b.std() * np.sqrt(12)))
    means = np.array(means); shdiff = np.array(shdiff)
    obs = ex.mean() * 12.0
    return {"strategy": label, "period": start, "n_months": n, "alpha_ann": obs,
            "ci_lo": np.percentile(means, 2.5), "ci_hi": np.percentile(means, 97.5),
            "p_alpha_pos": float((means > 0).mean()), "sharpe_diff_obs": float(shdiff.mean()),
            "sharpe_diff_ci_lo": float(np.percentile(shdiff, 2.5)), "sharpe_diff_ci_hi": float(np.percentile(shdiff, 97.5))}


boot_rows = []
for nm in ["TILT05", "TILT05_MLscreen", "TILT_ML05", "TILT05_univ250", "TILT04", "TILT06"]:
    for start, lab in [("2010-01-31", "full_2010_2026"), ("2016-01-31", "oos_2016_2026")]:
        boot_rows.append(block_boot(navs[nm], navs["KOSPI200"], start, nm))
boot = pd.DataFrame(boot_rows)
boot.to_csv(RES / "v3_r3_bootstrap.csv", index=False)

# 연도별
yr_rows = {}
for nm in ["TILT05", "TILT04", "TILT06", "TILT05_MLscreen", "TILT_ML05", "TILT05_top50", "TILT05_univ150", "TILT05_univ250", "KOSPI200"]:
    nav = navs[nm]
    y = nav.resample("YE").last()
    prev = y.shift(1); prev.iloc[0] = nav.iloc[0]
    yr = (y / prev - 1) * 100; yr.index = yr.index.year
    yr_rows[nm] = yr
pd.DataFrame(yr_rows).to_csv(RES / "v3_r3_yearly.csv")
pd.DataFrame(navs).to_csv(RES / "v3_r3_nav.csv")

pd.set_option("display.width", 300)
show = tab.copy()
for c in ["cagr_full", "mdd_full", "vol_full", "oos_cagr", "oos_mdd", "oos1624_cagr", "oos2526_cagr"]:
    show[c] = (show[c].astype(float) * 100).round(2)
for c in ["sharpe_full", "oos_sharpe", "oos_calmar", "oos1624_sharpe", "oos2526_sharpe"]:
    show[c] = show[c].round(3)
show["ann_turnover"] = show["ann_turnover"].round(2); show["avg_holdings"] = show["avg_holdings"].round(1)
show["avg_cash"] = (show["avg_cash"].astype(float) * 100).round(1); show["cost_paid"] = show["cost_paid"].round(2)
print("\n=== R3 TABLE ===")
print(show[["strategy", "cagr_full", "sharpe_full", "mdd_full", "oos_cagr", "oos_sharpe", "oos_mdd", "ann_turnover", "cost_paid",
            "oos1624_cagr", "oos1624_sharpe", "oos2526_cagr", "oos2526_sharpe"]].to_string(index=False))
print("\n=== VERDICT ===")
print(verdict.round(4).to_string(index=False))
print("\n=== BOOTSTRAP ===")
print(boot.round(4).to_string(index=False))
print("\n=== YEARLY ===")
print(pd.DataFrame(yr_rows).round(1).to_string())
