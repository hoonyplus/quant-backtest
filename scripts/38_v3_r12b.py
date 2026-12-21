"""v3 R12b: placebo 시드 추가(40→99, 총 100회) + 유동성/용량(1억/10억/100억, 리밸런스 거래금액 기준)."""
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
s0 = int(sys.argv[1]) if len(sys.argv) > 1 else 40
s1 = int(sys.argv[2]) if len(sys.argv) > 2 else 70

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
knav = L.idx_nav(p, "idx_k200"); kb = metrics_v1(knav)
rs_b = V3.monthly_ret(knav); oos_b = V3.monthly_metrics(rs_b.loc["2016-01-31":"2026-12-31"], "b")


def summarize(nav):
    rf = metrics_v1(nav); ro = V3.oos_monthly(nav); oa = V3.monthly_metrics(ro.loc["2016-01-31":"2026-12-31"], "x")
    return {"full_cagr": rf["cagr"], "full_sharpe": rf["sharpe"], "full_mdd": rf["mdd"],
            "oos_cagr": oa.get("cagr"), "oos_sharpe": oa.get("sharpe"), "oos_mdd": oa.get("mdd")}


# ---- placebo 추가 시드 ----
fn = RES / "v3_r12_placebo.csv"
pl_old = pd.read_csv(fn) if fn.exists() else pd.DataFrame()
done = set(pl_old["seed"].astype(int).tolist()) if len(pl_old) else set()
new = []
for s in range(s0, s1):
    if s in done:
        continue
    rng = np.random.default_rng(1000 + s)
    W = tilt_rows("placebo", rng=rng)
    o, m = L.run_bt(W, p, cost=NET, **CFG)
    r = summarize(o["nav"]); r["seed"] = s; new.append(r)
    print("placebo", s, flush=True)
if new:
    pl = pd.concat([pl_old, pd.DataFrame(new)], ignore_index=True).drop_duplicates("seed").sort_values("seed")
    pl.to_csv(fn, index=False)
else:
    pl = pl_old
Wfin = tilt_rows("final")
o_fin, _ = L.run_bt(Wfin, p, cost=NET, **CFG)
fin = summarize(o_fin["nav"])
pct = {"n_seeds": int(len(pl)),
       "placebo_oos_sharpe_mean": float(pl["oos_sharpe"].mean()), "placebo_oos_sharpe_sd": float(pl["oos_sharpe"].std(ddof=1)),
       "placebo_oos_sharpe_min": float(pl["oos_sharpe"].min()), "placebo_oos_sharpe_max": float(pl["oos_sharpe"].max()),
       "final_oos_sharpe": fin["oos_sharpe"], "pctile_final_oos_sharpe": float((pl["oos_sharpe"] < fin["oos_sharpe"]).mean() * 100),
       "placebo_oos_cagr_mean": float(pl["oos_cagr"].mean()), "final_oos_cagr": fin["oos_cagr"],
       "pctile_final_oos_cagr": float((pl["oos_cagr"] < fin["oos_cagr"]).mean() * 100),
       "placebo_oos_mdd_median": float(pl["oos_mdd"].median()), "final_oos_mdd": fin["oos_mdd"],
       "pctile_final_oos_mdd": float((pl["oos_mdd"] > fin["oos_mdd"]).mean() * 100),
       "placebo_full_sharpe_mean": float(pl["full_sharpe"].mean()), "final_full_sharpe": fin["full_sharpe"],
       "pctile_final_full_sharpe": float((pl["full_sharpe"] < fin["full_sharpe"]).mean() * 100),
       "placebo_full_cagr_mean": float(pl["full_cagr"].mean()), "final_full_cagr": fin["full_cagr"],
       "pctile_final_full_cagr": float((pl["full_cagr"] < fin["full_cagr"]).mean() * 100),
       "placebo_full_mdd_median": float(pl["full_mdd"].median()), "final_full_mdd": fin["full_mdd"],
       "pctile_final_full_mdd": float((pl["full_mdd"] > fin["full_mdd"]).mean() * 100),
       "placebo_pass_oos_share": float(((pl["oos_cagr"] >= oos_b["cagr"] - 0.01) & (pl["oos_sharpe"] >= oos_b["sharpe"]) & (pl["oos_mdd"] > oos_b["mdd"])).mean() * 100),
       "placebo_pass_full_share": float(((pl["full_cagr"] >= kb["cagr"] - 0.01) & (pl["full_sharpe"] >= kb["sharpe"]) & (pl["full_mdd"] > kb["mdd"])).mean() * 100)}
pd.DataFrame([pct]).to_csv(RES / "v3_r12_placebo_summary.csv", index=False)
print("PLACEBO", json.dumps(pct, indent=1), flush=True)

# ---- 유동성: 규모 1억/10억/100억, 리밸런스 거래금액(드리프트 반영) 기준 ----
weights = {}
for a, b in q_pairs:
    if a.year < 2016:
        continue
    sel = select_final(a)
    if sel is None:
        continue
    z = L.factor_z(f, a, sel.index.tolist())
    w = sel * np.exp(0.5 * z.reindex(sel.index).fillna(0.0)); w = w / w.sum()
    w = E2._cap_weights(w, 0.30)
    weights[b] = w
exec_dates = sorted(weights.keys())
lq = []
for i, b in enumerate(exec_dates):
    w = weights[b]
    adv = to20.loc[exec_dates[i]]  # 신호일 기준 20일 평균 거래대금(원). 실행일 b의 to20은 b 기준이므로 b의 직전 거래일 사용
    d = close.index[close.index.get_loc(b) - 1] if b in close.index else None
    adv = to20.loc[d, w.index].astype(float) if d is not None else adv.reindex(w.index).astype(float)
    if i == 0:
        trade = w  # 전액 신규 매수
    else:
        prev_b = exec_dates[i - 1]; wp = weights[prev_b]
        d0 = close.index[close.index.get_loc(prev_b) - 1]; d1 = close.index[close.index.get_loc(b) - 1]
        growth = (close.loc[d1] / close.loc[d0]).reindex(wp.index)
        drift = wp * growth.fillna(1.0); drift = drift / drift.sum()
        allc = sorted(set(w.index) | set(drift.index))
        trade = (w.reindex(allc).fillna(0.0) - drift.reindex(allc).fillna(0.0)).abs()
        adv = adv.reindex(allc).fillna(np.nan)
    for size_eok in [1, 10, 100]:
        pct_adv = trade.fillna(0.0) * size_eok * 1e8 / adv
        pos_pct = w * size_eok * 1e8 / adv.reindex(w.index)
        lq.append({"exec_date": b.strftime("%Y-%m-%d"), "size_eok": size_eok,
                   "sum_trade_pct_adv": float(pct_adv.replace([np.inf, -np.inf], np.nan).sum()),
                   "max_trade_pct_adv": float(pct_adv.replace([np.inf, -np.inf], np.nan).max()),
                   "max_pos_pct_adv": float(pos_pct.replace([np.inf, -np.inf], np.nan).max())})
lqd = pd.DataFrame(lq); lqd.to_csv(RES / "v3_r12_liquidity.csv", index=False)
lq_sum = lqd.groupby("size_eok").agg(sum_trade_pct_adv_median=("sum_trade_pct_adv", "median"),
                                      sum_trade_pct_adv_p95=("sum_trade_pct_adv", lambda x: np.percentile(x, 95)),
                                      max_trade_pct_adv_median=("max_trade_pct_adv", "median"),
                                      max_trade_pct_adv_p95=("max_trade_pct_adv", lambda x: np.percentile(x, 95)),
                                      max_trade_pct_adv_max=("max_trade_pct_adv", "max"),
                                      max_pos_pct_adv_median=("max_pos_pct_adv", "median")).reset_index()
lq_sum.to_csv(RES / "v3_r12_liquidity_summary.csv", index=False)
print("LIQUIDITY (리밸런스 거래금액 기준, ADV 대비 %)")
print(lq_sum.round(3).to_string(index=False), flush=True)
