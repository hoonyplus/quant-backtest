"""v3 R12: 최종 후보(FINAL_cap30) 순수 검증 2 — placebo 스크린, 유동성/용량, 최신 목표비중, 하위기간 확인."""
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
import engine_v2 as E2  # noqa: E402
from engine import CostModel, kospi_tax_rate, metrics as metrics_v1  # noqa: E402

RES = ROOT / "results"
CACHE = RES / "v3_cache"
SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 60

p = V3.load_panels_f32()
f = V3.build_features_f32(p)
L.attach_mcap(f, p["mcap"])
close = p["close"]
sd, ed = L.calendar(close)
pairs = [(a, b) for a, b in zip(sd, ed) if b >= pd.Timestamp(L.BT_START)]
q_pairs = [(a, b) for a, b in pairs if a.month in (3, 6, 9, 12)]
to_daily = (p["close"] * V3.split_factor_daily(p) * p["volume"]).astype(np.float32)
p.pop("volume", None)
gc.collect()
to20 = to_daily.rolling(20, min_periods=10).mean()
light_e = L.regime_exposure(f, sd, ed, light=0.5)["e"]
NET = CostModel(tax_fn=kospi_tax_rate, label="net")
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


def select_final(a):
    sel = clean_mcap(a)
    if sel is None:
        return None
    v = f["vol60"].loc[a, sel.index].astype(float).dropna()
    if len(v) >= 50:
        sel = sel.drop(v.nlargest(20).index)
    if a.year >= 2016 and a in pred_by_sd:
        pm = pred_by_sd[a].reindex(sel.index).dropna()
        if len(pm) >= 60:
            sel = sel.drop(pm.nsmallest(30).index)
    return sel


def tilt_rows(selector, rng=None):
    rows = {}
    for a, b in q_pairs:
        if selector == "final":
            sel = select_final(a)
        else:
            base = clean_mcap(a)
            if base is None:
                continue
            idx = list(base.index)
            pick = rng.choice(len(idx), size=min(20, max(0, len(idx) - 40)), replace=False)
            sel = base.iloc[[i for i in range(len(idx)) if i not in set(pick)]]
            if a.year >= 2016 and len(sel) > 50:
                idx2 = list(sel.index)
                pick2 = rng.choice(len(idx2), size=min(30, len(idx2) - 35), replace=False)
                sel = sel.iloc[[i for i in range(len(idx2)) if i not in set(pick2)]]
        if sel is None or len(sel) < 25:
            continue
        z = L.factor_z(f, a, sel.index.tolist())
        if z.notna().sum() < 20:
            continue
        w = sel * np.exp(0.5 * z.reindex(sel.index).fillna(0.0))
        rows[b] = w / w.sum()
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


CFG = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, exposure=light_e, min_trade=0.05, max_weight=0.30)
knav = L.idx_nav(p, "idx_k200")
kb = metrics_v1(knav)
rs_b = V3.monthly_ret(knav); oos_b = V3.monthly_metrics(rs_b.loc["2016-01-31":"2026-12-31"], "b")


def summarize(nav, m):
    rf = metrics_v1(nav)
    ro = V3.oos_monthly(nav)
    oa = V3.monthly_metrics(ro.loc["2016-01-31":"2026-12-31"], "x")
    return {"full_cagr": rf["cagr"], "full_sharpe": rf["sharpe"], "full_mdd": rf["mdd"],
            "oos_cagr": oa.get("cagr"), "oos_sharpe": oa.get("sharpe"), "oos_mdd": oa.get("mdd")}


# 1) placebo
Wfin = tilt_rows("final")
out, mfin = L.run_bt(Wfin, p, cost=NET, **CFG)
fin = summarize(out["nav"], mfin)
print("FINAL_cap30", fin, flush=True)
recs = []
for s in range(SEEDS):
    rng = np.random.default_rng(1000 + s)
    W = tilt_rows("placebo", rng=rng)
    o, m = L.run_bt(W, p, cost=NET, **CFG)
    r = summarize(o["nav"], m); r["seed"] = s
    recs.append(r)
    if (s + 1) % 10 == 0:
        print("placebo", s + 1, flush=True)
pl = pd.DataFrame(recs); pl.to_csv(RES / "v3_r12_placebo.csv", index=False)
pct = {
    "n_seeds": SEEDS,
    "placebo_oos_sharpe_mean": float(pl["oos_sharpe"].mean()), "placebo_oos_sharpe_sd": float(pl["oos_sharpe"].std(ddof=1)),
    "placebo_oos_sharpe_min": float(pl["oos_sharpe"].min()), "placebo_oos_sharpe_max": float(pl["oos_sharpe"].max()),
    "pctile_final_oos_sharpe": float((pl["oos_sharpe"] < fin["oos_sharpe"]).mean() * 100),
    "placebo_oos_cagr_mean": float(pl["oos_cagr"].mean()),
    "pctile_final_oos_cagr": float((pl["oos_cagr"] < fin["oos_cagr"]).mean() * 100),
    "placebo_full_sharpe_mean": float(pl["full_sharpe"].mean()),
    "pctile_final_full_sharpe": float((pl["full_sharpe"] < fin["full_sharpe"]).mean() * 100),
    "placebo_full_cagr_mean": float(pl["full_cagr"].mean()),
    "pctile_final_full_cagr": float((pl["full_cagr"] < fin["full_cagr"]).mean() * 100),
    "placebo_pass_oos_share": float(((pl["oos_cagr"] >= oos_b["cagr"] - 0.01) & (pl["oos_sharpe"] >= oos_b["sharpe"]) & (pl["oos_mdd"] > oos_b["mdd"])).mean() * 100),
    "placebo_pass_full_share": float(((pl["full_cagr"] >= kb["cagr"] - 0.01) & (pl["full_sharpe"] >= kb["sharpe"]) & (pl["full_mdd"] > kb["mdd"])).mean() * 100),
}
print("PLACEBO SUMMARY", json.dumps(pct, indent=1), flush=True)
pd.DataFrame([pct]).to_csv(RES / "v3_r12_placebo_summary.csv", index=False)

# 2) 유동성 / 용량 진단 (2016~2026 분기, 목표비중 상한 후)
lq = []
for a, b in q_pairs:
    if a.year < 2016:
        continue
    sel = select_final(a)
    if sel is None:
        continue
    z = L.factor_z(f, a, sel.index.tolist())
    w = sel * np.exp(0.5 * z.reindex(sel.index).fillna(0.0)); w = w / w.sum()
    w = E2._cap_weights(w, 0.30)
    adv = to20.loc[a, w.index].astype(float)  # 원, 20일 평균 거래대금
    top10 = w.nlargest(10).index
    for size_eok in [10, 100, 1000]:  # 포트폴리오 규모(억원)
        pos_eok = w * size_eok
        days = pos_eok * 1e8 / adv  # 그 포지션 하루 거래대금 대비 비율
        lq.append({"sd": a.strftime("%Y-%m"), "size_eok": size_eok,
                   "adv_weighted_median_eok": float(np.average(adv, weights=w) / 1e8),
                   "top10_min_adv_eok": float(adv.reindex(top10).min() / 1e8),
                   "max_pos_pct_adv": float(days.max() * 100),
                   "name_max_pos": str(w.idxmax())})
lqd = pd.DataFrame(lq); lqd.to_csv(RES / "v3_r12_liquidity.csv", index=False)
lq_sum = lqd.groupby("size_eok").agg(adv_weighted_median_eok=("adv_weighted_median_eok", "median"),
                                      top10_min_adv_eok=("top10_min_adv_eok", "median"),
                                      max_pos_pct_adv_median=("max_pos_pct_adv", "median"),
                                      max_pos_pct_adv_p95=("max_pos_pct_adv", lambda x: np.percentile(x, 95)),
                                      max_pos_pct_adv_max=("max_pos_pct_adv", "max")).reset_index()
lq_sum.to_csv(RES / "v3_r12_liquidity_summary.csv", index=False)
print("LIQUIDITY", lq_sum.round(3).to_string(index=False), flush=True)

# 3) 최신 목표비중(2026-09-30 신호) — 페이퍼 트레이딩 기준
a = pd.Timestamp("2026-09-30")
sel = select_final(a)
z = L.factor_z(f, a, sel.index.tolist())
w = sel * np.exp(0.5 * z.reindex(sel.index).fillna(0.0)); w = w / w.sum()
w = E2._cap_weights(w, 0.30)
e = float(light_e.loc[a]) if a in light_e.index else 1.0
meta = pd.read_csv(ROOT / "data" / "panel_meta.csv", dtype={"Unnamed: 0": str}).set_index("Unnamed: 0")["name"]
tw = pd.DataFrame({"code": w.index, "name": [meta.get(c, c) for c in w.index], "weight_pct": (w.values * 100).round(2),
                   "weight_after_exposure_pct": (w.values * e * 100).round(2)}).sort_values("weight_pct", ascending=False)
tw["exposure_e"] = e
tw["signal_date"] = "2026-09-30"
tw.to_csv(RES / "v3_r12_target_weights_2026-09-30.csv", index=False)
print("TARGET WEIGHTS top10 (signal 2026-09-30, e=%.2f):" % e)
print(tw.head(10).to_string(index=False))
print("n holdings:", len(tw), "sum weight:", round(w.sum(), 4), flush=True)
