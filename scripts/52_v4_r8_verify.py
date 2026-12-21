"""v4 R8: 동결 주 후보 FINAL_cap30_fix 순수 검증 (새 변형 없음).

- 비용 분해, OOS 시작월 민감도, 롤링36 Sharpe/초과수익, NW 알파 t, 재현성, placebo(40회), 유동성, 연도별 수익률, drawdown 에피소드.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
import v4_lib as V4  # noqa: E402
import engine_v2 as E2  # noqa: E402
from engine import metrics as metrics_v1  # noqa: E402

RES = ROOT / "results"
BASE_CFG = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, min_trade=0.05, max_weight=0.30)
SEEDS = 40


def nw_t(y, x, lag=3):
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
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


def main():
    ctx = V4.make_ctx()
    p, f, close = ctx["p"], ctx["f"], ctx["close"]
    knav = L.idx_nav(p, "idx_k200")
    W = V4.build_weights(ctx, screen="ridge")
    out, m = L.run_bt(W, p, cost=V4.NET, exposure=ctx["light_e"], **BASE_CFG)
    nav = out["nav"]
    navr = pd.read_csv(RES / "v4_r5_nav_FINAL_cap30_fix.csv", index_col=0, parse_dates=True).iloc[:, 0]
    cmp = pd.concat([nav.rename("recomputed"), navr.rename("saved")], axis=1).dropna()
    repro = {"n_days": len(cmp), "max_abs_diff": float((cmp["recomputed"] - cmp["saved"]).abs().max()),
             "final_saved": float(cmp["saved"].iloc[-1])}
    # 1) 비용 분해
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    avg_nav = float(nav.mean())
    cb = {"years": yrs, "avg_nav": avg_nav,
          "commission_pct_yr": m.get("commission_krw", 0) / avg_nav / yrs * 100,
          "tax_pct_yr": m.get("tax_krw", 0) / avg_nav / yrs * 100,
          "slippage_pct_yr": m.get("slippage_krw", 0) / avg_nav / yrs * 100}
    cb["total_pct_yr"] = cb["commission_pct_yr"] + cb["tax_pct_yr"] + cb["slippage_pct_yr"]
    print("== COST ==", json.dumps({k: round(v, 4) for k, v in cb.items()}, indent=1))

    # 2) 시작월 민감도
    rs_m = V4.V3.monthly_ret(nav); rb_m = V4.V3.monthly_ret(knav).reindex(rs_m.index).fillna(0.0)
    rows = []
    for k in range(12):
        st = pd.Timestamp("2016-01-31") + pd.offsets.MonthEnd(k)
        a = V4.V3.monthly_metrics(rs_m.loc[st:], "s"); b = V4.V3.monthly_metrics(rb_m.loc[st:], "b")
        rows.append({"start": f"{st:%Y-%m}", "months": len(rs_m.loc[st:]), "s_cagr": a["cagr"], "b_cagr": b["cagr"],
                     "s_sharpe": a["sharpe"], "b_sharpe": b["sharpe"], "s_mdd": a["mdd"], "b_mdd": b["mdd"],
                     "pass_OOS": bool((a["cagr"] >= b["cagr"] - 0.01) and (a["sharpe"] >= b["sharpe"]) and (a["mdd"] > b["mdd"]))})
    stdf = pd.DataFrame(rows); stdf.to_csv(RES / "v4_r8_start_sensitivity.csv", index=False)
    print("\n== START SENSITIVITY ==\n", stdf.round(3).to_string(index=False))

    # 3) 롤링 36
    roll = pd.DataFrame({"s": rs_m, "b": rb_m})
    r_s = roll["s"].rolling(36).apply(lambda x: x.mean() / x.std() * np.sqrt(12) if x.std() > 0 else np.nan, raw=True)
    r_b = roll["b"].rolling(36).apply(lambda x: x.mean() / x.std() * np.sqrt(12) if x.std() > 0 else np.nan, raw=True)
    ex36 = (roll["s"] - roll["b"]).rolling(36).sum()
    rstat = pd.DataFrame({"s_roll36_sharpe": r_s, "b_roll36_sharpe": r_b, "ex36_cum": ex36}).dropna()
    rstat.to_csv(RES / "v4_r8_rolling36.csv")
    r_oos = rstat.loc["2018-12-31":]
    rollsum = {"n_windows": len(rstat), "share_s_gt_b": float((rstat["s_roll36_sharpe"] > rstat["b_roll36_sharpe"]).mean()),
               "share_ex_pos": float((rstat["ex36_cum"] > 0).mean()), "worst_ex36": float(rstat["ex36_cum"].min()),
               "oos_n_windows": len(r_oos), "oos_share_s_gt_b": float((r_oos["s_roll36_sharpe"] > r_oos["b_roll36_sharpe"]).mean()),
               "oos_share_ex_pos": float((r_oos["ex36_cum"] > 0).mean())}
    print("\n== ROLLING 36 ==\n", json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in rollsum.items()}, indent=1))

    # 4) NW 통계
    rs = rs_m.to_numpy(); rb = rb_m.to_numpy()
    beta_f, tb_f, alpha_f, ta_f = nw_t(rs, rb)
    rs_o = rs_m.loc["2016-01-31":].to_numpy(); rb_o = rb_m.reindex(rs_m.loc["2016-01-31":].index).to_numpy()
    beta_o, tb_o, alpha_o, ta_o = nw_t(rs_o, rb_o)
    ex = rs - rb; ex_o = rs_o - rb_o
    stats = {"full_t_excess": float(ex.mean() / ex.std(ddof=1) * np.sqrt(len(ex))),
             "full_alpha_ann_nw": float(alpha_f * 12), "full_t_alpha_nw": float(ta_f), "full_beta_nw": float(beta_f),
             "oos_n": len(rs_o), "oos_t_excess": float(ex_o.mean() / ex_o.std(ddof=1) * np.sqrt(len(ex_o))),
             "oos_mean_excess_ann": float(ex_o.mean() * 12), "oos_alpha_ann_nw": float(alpha_o * 12), "oos_t_alpha_nw": float(ta_o),
             "oos_beta_nw": float(beta_o), "oos_t_beta_nw": float(tb_o)}
    print("\n== NW STATS ==\n", json.dumps({k: round(v, 3) for k, v in stats.items()}, indent=1))

    # 5) 연도별 수익률
    yr_s = (1 + rs_m).groupby(rs_m.index.year).prod() - 1
    yr_b = (1 + rb_m).groupby(rb_m.index.year).prod() - 1
    ydf = pd.DataFrame({"year": yr_s.index, "strategy": yr_s.values, "bench": yr_b.reindex(yr_s.index).values})
    ydf.to_csv(RES / "v4_r8_yearly.csv", index=False)
    print("\n== YEARLY ==\n", ydf.round(3).to_string(index=False))

    # 6) drawdown 에피소드 (NAV 일별)
    navd = nav.dropna()
    peak = navd.cummax(); dd = navd / peak - 1
    eps = []
    in_dd = False; pk_date = navd.index[0]; tr_date = None
    for d, v in dd.items():
        if not in_dd and v < -1e-9:
            in_dd = True; tr_date = d; pk_val = peak.loc[d]
        if in_dd and v <= dd.loc[tr_date: d].min() + 1e-15:
            pass
        if in_dd and abs(v) < 1e-12:
            seg = dd.loc[tr_date:d]
            eps.append({"peak_or_start": pk_date.date(), "trough": seg.idxmin().date(), "depth": float(seg.min()), "recovery": d.date()})
            in_dd = False
        pk_date = d if abs(v) < 1e-12 else pk_date
    if in_dd:
        seg = dd.loc[tr_date:]
        eps.append({"peak_or_start": pk_date.date(), "trough": seg.idxmin().date(), "depth": float(seg.min()), "recovery": "ongoing"})
    epdf = pd.DataFrame(eps).sort_values("depth").head(8).reset_index(drop=True)
    epdf.to_csv(RES / "v4_r8_drawdowns.csv", index=False)
    print("\n== TOP DRAWDOWNS (daily NAV) ==\n", epdf.to_string(index=False))

    # 7) 유동성
    to20 = ctx["to20"]
    lq = []
    for a, b in ctx["q_pairs"]:
        if a.year < 2016 or b not in W.index:
            continue
        w = W.loc[b]; w = w[w > 0].astype(float); w = w / w.sum(); w = E2._cap_weights(w, 0.30)
        adv = to20.loc[a, w.index].astype(float)
        for size_eok in [10, 100, 1000]:
            pct = (w * size_eok * 1e8) / adv * 100.0
            lq.append({"sd": a.strftime("%Y-%m"), "size_eok": size_eok, "max_pos_pct_adv": float(pct.max()),
                       "adv_weighted_median_eok": float(np.average(adv, weights=w) / 1e8)})
    lqdf = pd.DataFrame(lq)
    lqdf.to_csv(RES / "v4_r8_liquidity.csv", index=False)
    lqs = lqdf.groupby("size_eok").agg(adv_weighted_median_eok=("adv_weighted_median_eok", "median"),
                                       max_pos_pct_adv_median=("max_pos_pct_adv", "median"),
                                       max_pos_pct_adv_p95=("max_pos_pct_adv", lambda x: np.percentile(x, 95)),
                                       max_pos_pct_adv_max=("max_pos_pct_adv", "max")).reset_index()
    lqs.to_csv(RES / "v4_r8_liquidity_summary.csv", index=False)
    print("\n== LIQUIDITY ==\n", lqs.round(3).to_string(index=False))

    # 8) placebo 40회 (vol 상위 20 + ML 하위 30, 같은 개수 무작위 제외)
    pred = pd.read_csv(RES / "v3_ml_predictions.csv", parse_dates=["sd"], dtype={"code": str})
    pred_by_sd = {a: g.set_index("code")["pred_ridge"].astype(float) for a, g in pred.groupby("sd")}
    n_base = len(W)
    def summarize(navx):
        r = metrics_v1(navx); ro = V4.V3.oos_monthly(navx)
        oa = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS25_END], "x")
        return {"full_cagr": r["cagr"], "full_sharpe": r["sharpe"], "full_mdd": r["mdd"],
                "oos_cagr": oa.get("cagr"), "oos_sharpe": oa.get("sharpe"), "oos_mdd": oa.get("mdd")}
    fin = summarize(nav)
    recs = []
    for s in range(SEEDS):
        rng = np.random.default_rng(5000 + s)
        rows = {}
        for a, b in ctx["q_pairs"]:
            sel = V4.clean_mcap(ctx, a)
            if sel is None:
                continue
            idx = list(sel.index)
            pick = rng.choice(len(idx), size=min(20, max(0, len(idx) - 40)), replace=False)
            sel = sel.iloc[[i for i in range(len(idx)) if i not in set(pick)]]
            if a.year >= 2016 and a in pred_by_sd and len(sel) > 50:
                idx2 = list(sel.index)
                pick2 = rng.choice(len(idx2), size=min(30, len(idx2) - 35), replace=False)
                sel = sel.iloc[[i for i in range(len(idx2)) if i not in set(pick2)]]
            if len(sel) < 25:
                continue
            z = L.factor_z(f, a, sel.index.tolist())
            if z.notna().sum() < 20:
                continue
            w = sel * np.exp(0.5 * z.reindex(sel.index).fillna(0.0))
            rows[b] = w / w.sum()
        Wp = pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)
        o, _ = L.run_bt(Wp, p, cost=V4.NET, exposure=ctx["light_e"], **BASE_CFG)
        rr = summarize(o["nav"]); rr["seed"] = s
        recs.append(rr)
        if (s + 1) % 10 == 0:
            print("placebo", s + 1, flush=True)
    pl = pd.DataFrame(recs); pl.to_csv(RES / "v4_r8_placebo.csv", index=False)
    pct = {"n_seeds": SEEDS, "placebo_oos_sharpe_mean": float(pl["oos_sharpe"].mean()), "placebo_oos_sharpe_sd": float(pl["oos_sharpe"].std(ddof=1)),
           "placebo_oos_sharpe_min": float(pl["oos_sharpe"].min()), "placebo_oos_sharpe_max": float(pl["oos_sharpe"].max()),
           "pctile_final_oos_sharpe": float((pl["oos_sharpe"] < fin["oos_sharpe"]).mean() * 100),
           "placebo_oos_cagr_mean": float(pl["oos_cagr"].mean()), "pctile_final_oos_cagr": float((pl["oos_cagr"] < fin["oos_cagr"]).mean() * 100),
           "placebo_full_sharpe_mean": float(pl["full_sharpe"].mean()), "pctile_final_full_sharpe": float((pl["full_sharpe"] < fin["full_sharpe"]).mean() * 100),
           "placebo_oos_mdd_mean": float(pl["oos_mdd"].mean()), "pctile_final_oos_mdd": float((pl["oos_mdd"] < fin["oos_mdd"]).mean() * 100)}
    pd.DataFrame([pct]).to_csv(RES / "v4_r8_placebo_summary.csv", index=False)
    print("\n== PLACEBO ==\n", json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in pct.items()}, indent=1))

    pd.DataFrame([{**cb, **stats, **repro, **{("roll_" + k): v for k, v in rollsum.items()}, **pct}]).to_csv(RES / "v4_r8_summary.csv", index=False)
    print("\nDONE R8", flush=True)


if __name__ == "__main__":
    main()
