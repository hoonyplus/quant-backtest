"""v4 R7: 비대칭/Convexity 변형 4개(BullTilt, ConvexTilt, T_ON+GateDepth04, T_ON+CleanTop120) + STREV IC 진단."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
import v4_lib as V4  # noqa: E402
from engine import metrics as metrics_v1  # noqa: E402

RES = ROOT / "results"
BASE_CFG = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, min_trade=0.05)


def main():
    ctx = V4.make_ctx()
    p, f, close = ctx["p"], ctx["f"], ctx["close"]
    knav = L.idx_nav(p, "idx_k200")
    rk = metrics_v1(knav); ro = V4.V3.oos_monthly(knav)
    ko = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS25_END], "K"); k24 = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS16_24_END], "K")
    k26 = V4.V3.monthly_metrics(ro.loc["2025-01-31":V4.OOS25_END], "K")
    krow = {"cagr_full": rk["cagr"], "sharpe_full": rk["sharpe"], "mdd_full": rk["mdd"], "oos_cagr": ko["cagr"],
            "oos_sharpe": ko["sharpe"], "oos_mdd": ko["mdd"], "oos1624_cagr": k24["cagr"], "oos1624_sharpe": k24["sharpe"],
            "oos2526_cagr": k26["cagr"], "oos2526_sharpe": k26["sharpe"]}
    for kk, v in V4.extended_metrics(knav, knav).items():
        krow["full_" + kk] = v
    for kk, v in V4.extended_metrics(knav, knav, start=V4.OOS_START).items():
        krow["oos_" + kk] = v

    log_open = np.log(p["open_ff"].where(p["open_ff"] > 0)); log_close = np.log(close.where(close > 0))
    on126 = (log_open - log_close.shift(1)).astype(np.float32).rolling(126, min_periods=100).sum().astype(np.float32)

    def z4_for(a, sel):
        z3 = L.factor_z(f, a, sel.index.tolist())
        zs = -L.rank_z(on126.loc[a, sel.index.tolist()].astype(float))
        parts = pd.concat([z3.rename("a"), zs.rename("b")], axis=1)
        z4 = parts.mean(axis=1)
        z4[parts.notna().sum(axis=1) < 2] = np.nan
        return z4

    W_base = V4.build_weights(ctx, screen="ridge")
    # T_ON
    rows_T = {}
    for a, b in ctx["q_pairs"]:
        sel = V4.select_final(ctx, a, screen="ridge")
        if sel is None or len(sel) < 25:
            continue
        z4 = z4_for(a, sel)
        w = sel * np.exp(0.5 * z4.reindex(sel.index).fillna(0.0))
        rows_T[b] = w / w.sum()
    W_T = pd.DataFrame.from_dict(rows_T, orient="index").fillna(0.0)

    # 1) BullTilt
    rows_bull = {}
    gate = ctx["light_e"]
    for a, b in ctx["q_pairs"]:
        sel = V4.select_final(ctx, a, screen="ridge")
        if sel is None or len(sel) < 25:
            continue
        z3 = L.factor_z(f, a, sel.index.tolist())
        if z3.notna().sum() < 20:
            continue
        lam = 0.5 if float(gate.get(b, 1.0)) < 1.0 else 0.7
        w = sel * np.exp(lam * z3.reindex(sel.index).fillna(0.0))
        rows_bull[b] = w / w.sum()
    W_bull = pd.DataFrame.from_dict(rows_bull, orient="index").fillna(0.0)

    # 2) ConvexTilt (T_ON z4 > 0에 λ 추가)
    rows_cvx = {}
    for a, b in ctx["q_pairs"]:
        sel = V4.select_final(ctx, a, screen="ridge")
        if sel is None or len(sel) < 25:
            continue
        z4 = z4_for(a, sel).reindex(sel.index).fillna(0.0)
        w = sel * np.exp(0.5 * z4 + 0.5 * z4.clip(lower=0.0))
        rows_cvx[b] = w / w.sum()
    W_cvx = pd.DataFrame.from_dict(rows_cvx, orient="index").fillna(0.0)

    # 4) T_ON + CleanTop120
    rows_ct = {}
    for a, b in ctx["q_pairs"]:
        sel = V4.select_final(ctx, a, screen="ridge", topn=120)
        if sel is None or len(sel) < 25:
            continue
        z4 = z4_for(a, sel)
        w = sel * np.exp(0.5 * z4.reindex(sel.index).fillna(0.0))
        rows_ct[b] = w / w.sum()
    W_ct = pd.DataFrame.from_dict(rows_ct, orient="index").fillna(0.0)

    e04 = L.regime_exposure(f, ctx["sd"], ctx["ed"], light=0.4)["e"]

    def run_eval(nm, W, exposure, max_weight=0.30):
        out, m = L.run_bt(W, p, cost=V4.NET, exposure=exposure, max_weight=max_weight, **BASE_CFG)
        r = V4.summarize(out["nav"], nm, m)
        for kk, v in V4.extended_metrics(out["nav"], knav).items():
            r["full_" + kk] = v
        for kk, v in V4.extended_metrics(out["nav"], knav, start=V4.OOS_START).items():
            r["oos_" + kk] = v
        return out, r

    specs = [("FINAL_cap30_fix", W_base, ctx["light_e"]),
             ("T_ON_cap30_fix", W_T, ctx["light_e"]),
             ("BullTilt07", W_bull, ctx["light_e"]),
             ("ConvexTilt", W_cvx, ctx["light_e"]),
             ("T_ON_GateDepth04", W_T, e04),
             ("T_ON_CleanTop120", W_ct, ctx["light_e"])]
    rows, navs = [], {}
    for nm, W, ex in specs:
        out, r = run_eval(nm, W, ex)
        rows.append(r); navs[nm] = out["nav"]
        print(nm, "full %.2f/%.3f/%.1f oos %.2f/%.3f/%.1f SortinoO %.2f CalmarO %.2f up %.2f dn %.2f effN %.1f" % (
            r["cagr_full"] * 100, r["sharpe_full"], r["mdd_full"] * 100, r["oos_cagr"] * 100, r["oos_sharpe"], r["oos_mdd"] * 100,
            r["oos_sortino"], r["oos_calmar"], r["oos_up_capture"], r["oos_down_capture"], r["avg_eff_n"]), flush=True)
    rows.append(krow)
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "v4_r7_table.csv", index=False)
    ver = []
    for _, r in tab[tab["strategy"] != "KOSPI200"].iterrows():
        ver.append({"strategy": r["strategy"], "oos_sharpe": r["oos_sharpe"], "meets_0.662": bool(r["oos_sharpe"] >= 0.662),
                    "pass_2016_2024_vs_bench": bool(r["oos1624_cagr"] >= krow["oos1624_cagr"] and r["oos1624_sharpe"] >= krow["oos1624_sharpe"]),
                    "pass_full_line": bool(r["cagr_full"] >= krow["cagr_full"] - 0.01 and r["sharpe_full"] >= krow["sharpe_full"] and r["mdd_full"] > krow["mdd_full"]),
                    "pass_oos_line": bool(r["oos_cagr"] >= krow["oos_cagr"] - 0.01 and r["oos_sharpe"] >= krow["oos_sharpe"] and r["oos_mdd"] > krow["oos_mdd"])})
    vdf = pd.DataFrame(ver); vdf.to_csv(RES / "v4_r7_verdict.csv", index=False)
    pd.set_option("display.width", 400)
    print("\n=== R7 verdict ===")
    print(vdf.round(3).to_string(index=False))
    for nm in navs:
        navs[nm].to_csv(RES / f"v4_r7_nav_{nm}.csv", header=["nav"])

    # 5) STREV IC 진단 (단기반전 = -r21)
    sd_all = [d for d in ctx["sd"] if d >= pd.Timestamp("2010-01-01")]
    q_sd = [d for d in sd_all if d.month in (3, 6, 9, 12)]
    next_q = {q_sd[i]: q_sd[i + 1] for i in range(len(q_sd) - 1)}
    det = []
    for d in q_sd:
        nd = next_q.get(d)
        if nd is None:
            continue
        uni = L.universe_at(f, d)
        if len(uni) < 50:
            continue
        x = -f["r21"].loc[d, uni].astype(float)
        fwd = close.loc[nd, uni].values / close.loc[d, uni].values - 1.0
        df = pd.DataFrame({"x": x.values, "fwd": fwd}, index=uni).dropna()
        if len(df) < 30:
            continue
        ic = spearmanr(df["x"], df["fwd"]).statistic
        # 잔차 IC: z3 + log mcap
        cov = pd.DataFrame({"z_mom": L.rank_z(f["r252_21"].loc[d, uni]), "z_lv": L.rank_z(-f["vol60"].loc[d, uni]),
                            "z_tr": L.rank_z(f["ma_gap"].loc[d, uni]), "log_mcap": np.log(p["mcap"].loc[d, uni].astype(float).clip(lower=1.0))})
        sub = pd.concat([df, cov], axis=1).dropna()
        resid_ic = np.nan
        if len(sub) >= 40:
            X = np.column_stack([np.ones(len(sub)), sub[["z_mom", "z_lv", "z_tr", "log_mcap"]].to_numpy(float)])
            beta = np.linalg.lstsq(X, sub["x"].to_numpy(float), rcond=None)[0]
            res = sub["x"].to_numpy(float) - X @ beta
            resid_ic = spearmanr(res, sub["fwd"]).statistic
        det.append({"sd": d, "year": d.year, "ic": ic, "resid_ic": resid_ic})
    dd = pd.DataFrame(det)
    out_rows = []
    for lab, sub in [("Q_2010_2015_선택", dd[dd["year"] <= 2015]), ("Q_2016_2026_진단", dd[dd["year"] >= 2016])]:
        x = sub["ic"].to_numpy(); rr = sub["resid_ic"].to_numpy()
        out_rows.append({"period": lab, "n": len(x), "ic_mean": x.mean(), "t_simple": x.mean() / x.std(ddof=1) * np.sqrt(len(x)),
                         "resid_ic_mean": rr.mean(), "resid_t": rr.mean() / rr.std(ddof=1) * np.sqrt(len(rr))})
    st = pd.DataFrame(out_rows)
    st.to_csv(RES / "v4_r7_strev_ic.csv", index=False)
    print("\n=== STREV(-r21) IC (진단) ===")
    print(st.round(4).to_string(index=False))
    print("\nDONE R7", flush=True)


if __name__ == "__main__":
    main()
