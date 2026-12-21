"""v3 R11: 최종 후보(FINAL_cap30) 순수 검증(후보 교체·탐색 없음).

1) 비용 분해(수수료·거래세·슬리피지, 연환산 / 평균 NAV)
2) OOS 시작월 민감도(2016-01~2016-12 시작 12개)
3) 롤링 36개월 Sharpe/초과수익 vs KOSPI200
4) 통계 검정: 월 초과수익 t값, HAC(Newey-West lag 3) 알파 t값
5) 다중검정 보정 Deflated Sharpe Ratio (Bailey & López de Prado 2014) — R1~R9 시도 변형 수 N 기준
6) 재현성: 캐시 없이 FINAL_cap30 가중·NAV 재계산 후 캐시와 비교
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
import v3_lib as V3  # noqa: E402
from engine import CostModel, kospi_tax_rate, metrics as metrics_v1  # noqa: E402

RES = ROOT / "results"
CACHE = RES / "v3_cache"

navF = pd.read_csv(CACHE / "FINAL_cap30__net.csv", index_col=0, parse_dates=True).iloc[:, 0]
mF = json.loads((CACHE / "FINAL_cap30__net.json").read_text())
nav = pd.read_csv(RES / "v3_r5_nav.csv", index_col=0, parse_dates=True)
kB = nav["KOSPI200"]
pd.DataFrame({"FINAL_cap30": navF, "KOSPI200": kB}).to_csv(RES / "v3_r11_nav.csv")
yrs = (navF.index[-1] - navF.index[0]).days / 365.25
avg_nav = float(navF.mean())

out = {}
out["cost_breakdown"] = {
    "years": yrs, "avg_nav": avg_nav,
    "commission_pct_yr": mF.get("commission_krw", 0) / avg_nav / yrs * 100,
    "tax_pct_yr": mF.get("tax_krw", 0) / avg_nav / yrs * 100,
    "slippage_pct_yr": mF.get("slippage_krw", 0) / avg_nav / yrs * 100,
}
out["cost_breakdown"]["total_pct_yr"] = sum(v for k, v in out["cost_breakdown"].items() if k.endswith("_pct_yr"))

# 2) OOS 시작월 민감도
rs_m = V3.monthly_ret(navF); rb_m = V3.monthly_ret(kB).reindex(rs_m.index).fillna(0.0)
rows = []
for k in range(12):
    st = pd.Timestamp("2016-01-31") + pd.offsets.MonthEnd(k)
    a = V3.monthly_metrics(rs_m.loc[st:], f"start_{st:%Y-%m}")
    b = V3.monthly_metrics(rb_m.loc[st:], "bench")
    rows.append({"start": f"{st:%Y-%m}", "months": len(rs_m.loc[st:]), "strategy_cagr": a["cagr"], "bench_cagr": b["cagr"],
                 "strategy_sharpe": a["sharpe"], "bench_sharpe": b["sharpe"], "strategy_mdd": a["mdd"], "bench_mdd": b["mdd"],
                 "pass_OOS": (a["cagr"] >= b["cagr"] - 0.01) and (a["sharpe"] >= b["sharpe"]) and (a["mdd"] > b["mdd"])})
start_df = pd.DataFrame(rows); start_df.to_csv(RES / "v3_r11_start_sensitivity.csv", index=False)

# 3) 롤링 36개월
roll = pd.DataFrame({"s": rs_m, "b": rb_m})
r_s = roll["s"].rolling(36).apply(lambda x: x.mean() / x.std() * np.sqrt(12), raw=True)
r_b = roll["b"].rolling(36).apply(lambda x: x.mean() / x.std() * np.sqrt(12), raw=True)
ex36 = (roll["s"] - roll["b"]).rolling(36).sum()
rstat = pd.DataFrame({"s_roll36_sharpe": r_s, "b_roll36_sharpe": r_b, "ex36_cum": ex36}).dropna()
rstat.to_csv(RES / "v3_r11_rolling36.csv")
r_oos = rstat.loc["2018-12-31":]
roll_summary = {"n_windows": len(rstat), "s_median": rstat["s_roll36_sharpe"].median(), "s_min": rstat["s_roll36_sharpe"].min(),
                "b_median": rstat["b_roll36_sharpe"].median(), "share_s_gt_b": float((rstat["s_roll36_sharpe"] > rstat["b_roll36_sharpe"]).mean()),
                "share_ex_pos": float((rstat["ex36_cum"] > 0).mean()), "worst_ex36": float(rstat["ex36_cum"].min()),
                "oos_n_windows": len(r_oos),
                "oos_share_s_gt_b": float((r_oos["s_roll36_sharpe"] > r_oos["b_roll36_sharpe"]).mean()) if len(r_oos) else np.nan,
                "oos_share_ex_pos": float((r_oos["ex36_cum"] > 0).mean()) if len(r_oos) else np.nan,
                "oos_s_median": float(r_oos["s_roll36_sharpe"].median()) if len(r_oos) else np.nan}

# 4) 통계 검정
ex = (rs_m - rb_m).to_numpy()
t_ex = ex.mean() / ex.std(ddof=1) * np.sqrt(len(ex))


def nw_t(y, x, lag=3):
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X.T * e) @ (X @ e * 1.0) / len(x) if False else None
    # Newey-West
    S = np.zeros((2, 2))
    for i in range(len(x)):
        xi = X[i][:, None]
        S += e[i] ** 2 * (xi @ xi.T)
    for l in range(1, lag + 1):
        w = 1 - l / (lag + 1)
        for i in range(l, len(x)):
            xi = X[i][:, None]; xj = X[i - l][:, None]
            S += w * e[i] * e[i - l] * (xi @ xj.T + xj @ xi.T)
    V = XtX_inv @ S @ XtX_inv
    return beta[1], beta[1] / np.sqrt(V[1, 1]), beta[0], beta[0] / np.sqrt(V[0, 0])


beta_m, t_beta_nw, alpha_m, t_alpha_nw = nw_t(rs_m.to_numpy(), rb_m.to_numpy(), lag=3)
rs_o = rs_m.loc["2016-01-31":]; rb_o = rb_m.reindex(rs_o.index).fillna(0.0); ex_o = (rs_o - rb_o).to_numpy()
t_ex_o = ex_o.mean() / ex_o.std(ddof=1) * np.sqrt(len(ex_o))
beta_o, t_beta_nw_o, alpha_m_o, t_alpha_nw_o = nw_t(rs_o.to_numpy(), rb_o.to_numpy(), lag=3)
stats = {"full_n": len(ex), "full_t_excess": t_ex, "full_beta_nw": beta_m, "full_t_beta_nw": t_beta_nw,
         "full_alpha_ann_nw": alpha_m * 12, "full_t_alpha_nw": t_alpha_nw,
         "oos_n": len(ex_o), "oos_mean_excess_ann": ex_o.mean() * 12, "oos_t_excess": t_ex_o,
         "oos_beta_nw": beta_o, "oos_alpha_ann_nw": alpha_m_o * 12, "oos_t_alpha_nw": t_alpha_nw_o}

# 5) Deflated Sharpe Ratio
# 시도 변형 수 N: R1~R9에서 평가한 서로 다른 전략 수(대조군·진단 포함) = 표에서 집계
trial_map = {}
for f, col in [("v3_r3_table.csv", "oos_sharpe"), ("v3_r4_table.csv", "oos_sharpe"), ("v3_r5_table.csv", "oos_sharpe"),
               ("v3_r7_table.csv", "oos_sharpe"), ("v3_r9_table.csv", "oos_sharpe"), ("v3_r10_table.csv", "oos_sharpe")]:
    d = pd.read_csv(RES / f)
    if col in d.columns:
        for _, r in d.iterrows():
            if pd.notna(r.get(col)):
                trial_map.setdefault(str(r["strategy"]), float(r[col]))
for f in ["v3_r1_oos_metrics.csv", "v3_r2_oos_metrics.csv"]:
    d = pd.read_csv(RES / f)
    d = d[d["window"].astype(str).str.contains("OOS")]
    for _, r in d.iterrows():
        if pd.notna(r.get("sharpe")):
            trial_map.setdefault(str(r["strategy"]), float(r["sharpe"]))
trial_map.pop("KOSPI200", None)
trial_sr = np.array(list(trial_map.values()))
N = len(trial_sr)
OOS_sr = rs_m.loc["2016-01-31":].to_numpy()
SR_M_FULL = rs_m.to_numpy().mean() / rs_m.to_numpy().std(ddof=1)
SR_M = OOS_sr.mean() / OOS_sr.std(ddof=1)  # OOS 월간(비연환산) Sharpe
gamma_em = 0.5772156649
skew_f = float(pd.Series(rs_m.to_numpy()).skew()); kurt_f = float(pd.Series(rs_m.to_numpy()).kurt() + 3.0)
skew_o = float(pd.Series(OOS_sr).skew()); kurt_o = float(pd.Series(OOS_sr).kurt() + 3.0)


def dsr(sr_m, N, trial_sr_ann, T, skew_, kurt_):
    var_sr = np.var(trial_sr_ann / np.sqrt(12), ddof=1)  # monthly SR 분산
    sr0 = np.sqrt(var_sr) * ((1 - gamma_em) * norm.ppf(1 - 1 / N) + gamma_em * norm.ppf(1 - 1 / (N * np.e)))
    z = (sr_m - sr0) * np.sqrt(T - 1) / np.sqrt(1 - skew_ * sr_m + (kurt_ - 1) / 4 * sr_m ** 2)
    return {"T": T, "N_trials": N, "trial_ann_sr_sd": float(np.sqrt(np.var(trial_sr_ann, ddof=1))), "sr0_ann": float(sr0 * np.sqrt(12)),
            "sr_obs_ann": float(sr_m * np.sqrt(12)), "dsr_prob": float(norm.cdf(z)), "z": float(z)}


dsr_oos = dsr(SR_M, N, trial_sr, len(OOS_sr), skew_o, kurt_o)
dsr_full = dsr(SR_M_FULL, N, trial_sr, len(rs_m), skew_f, kurt_f)

# 6) 재현성: 캐시 없이 가중·NAV 재계산 비교
p = V3.load_panels_f32()
f = V3.build_features_f32(p)
L.attach_mcap(f, p["mcap"])
close = p["close"]; sd, ed = L.calendar(close)
pairs = [(a, b) for a, b in zip(sd, ed) if b >= pd.Timestamp(L.BT_START)]
q_pairs = [(a, b) for a, b in pairs if a.month in (3, 6, 9, 12)]
to_daily = (p["close"] * V3.split_factor_daily(p) * p["volume"]).astype(np.float32)
p.pop("volume", None); gc.collect()
to20 = to_daily.rolling(20, min_periods=10).mean()
light_e = L.regime_exposure(f, sd, ed, light=0.5)["e"]
pred = pd.read_csv(RES / "v3_ml_predictions.csv", parse_dates=["sd"], dtype={"code": str})
pred_by_sd = {a: g.set_index("code")["pred_ridge"].astype(float) for a, g in pred.groupby("sd")}
rows = {}
for a, b in q_pairs:
    uni = L.universe_at(f, a)
    if len(uni) < 50:
        continue
    mc = p["mcap"].loc[a, uni].astype(float)
    ann = to20.loc[a, uni].astype(float) * 252.0
    r = (mc / ann).replace([np.inf, -np.inf], np.nan)
    ok = r.notna() & (r > 0) & (r <= 5.0) & (mc > 0)
    sel = mc[ok].sort_values(ascending=False).head(100)
    if len(sel) < 30:
        continue
    v = f["vol60"].loc[a, sel.index].astype(float).dropna()
    if len(v) >= 50:
        sel = sel.drop(v.nlargest(20).index)
    if a.year >= 2016 and a in pred_by_sd:
        pm = pred_by_sd[a].reindex(sel.index).dropna()
        if len(pm) >= 60:
            sel = sel.drop(pm.nsmallest(30).index)
    z = L.factor_z(f, a, sel.index.tolist())
    if z.notna().sum() < 30:
        continue
    w = sel * np.exp(0.5 * z.reindex(sel.index).fillna(0.0))
    rows[b] = w / w.sum()
W = pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)
NET = CostModel(tax_fn=kospi_tax_rate, label="net")
out2, _ = L.run_bt(W, p, cost=NET, partial=1.0, band_rel=0.2, band_abs=0.0005, exposure=light_e, max_weight=0.30, min_trade=0.05)
nav_re = out2["nav"]
cmp = pd.concat([navF.rename("cached"), nav_re.rename("recomputed")], axis=1).dropna()
repro = {"n_days": len(cmp), "max_abs_diff": float((cmp["cached"] - cmp["recomputed"]).abs().max()),
         "final_cached": float(cmp["cached"].iloc[-1]), "final_recomputed": float(cmp["recomputed"].iloc[-1])}

# 출력·저장
print("== COST BREAKDOWN =="); print(json.dumps(out["cost_breakdown"], indent=1))
print("\n== START-MONTH SENSITIVITY =="); print(start_df.round(3).to_string(index=False))
print("\n== ROLLING 36M =="); print(json.dumps(roll_summary, indent=1))
print("\n== STATS =="); print(json.dumps(stats, indent=1))
print("\n== DEFLATED SHARPE =="); print(json.dumps({"oos": dsr_oos, "full": dsr_full}, indent=1))
print("\n== REPRODUCIBILITY =="); print(json.dumps(repro, indent=1))
pd.DataFrame([{**out["cost_breakdown"]}]).to_csv(RES / "v3_r11_cost_breakdown.csv", index=False)
pd.DataFrame([{**stats, **{f"oos_dsr_{k}": v for k, v in dsr_oos.items()}, **{f"full_dsr_{k}": v for k, v in dsr_full.items()},
               **{f"roll_{k}": v for k, v in roll_summary.items()}, **{f"repro_{k}": v for k, v in repro.items()}}]).to_csv(RES / "v3_r11_summary.csv", index=False)
