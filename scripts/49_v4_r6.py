"""v4 R6 (A): ON_126 가중 이웃, REG_G 게이트 깊이 이웃, CleanTop 이웃 (ML 재학습은 50_v4_r6_ml.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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

    W_base = V4.build_weights(ctx, screen="ridge")
    W_T = V4.build_weights(ctx, screen="ridge")  # placeholder; rebuilt below with ON weight

    def build_tw(w_on):
        rows = {}
        for a, b in ctx["q_pairs"]:
            sel = V4.select_final(ctx, a, screen="ridge")
            if sel is None or len(sel) < 25:
                continue
            z3 = L.factor_z(f, a, sel.index.tolist())
            zs = -L.rank_z(on126.loc[a, sel.index.tolist()].astype(float))
            parts = pd.concat([z3.rename("a"), zs.rename("b")], axis=1)
            z = (parts["a"] + w_on * parts["b"]) / (1.0 + w_on)
            z[parts.notna().sum(axis=1) < 2] = np.nan
            w = sel * np.exp(0.5 * z.reindex(sel.index).fillna(0.0))
            rows[b] = w / w.sum()
        return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)

    def run_eval(nm, W, exposure, max_weight=0.30, cost=V4.NET):
        out, m = L.run_bt(W, p, cost=cost, exposure=exposure, max_weight=max_weight, **BASE_CFG)
        r = V4.summarize(out["nav"], nm, m)
        for kk, v in V4.extended_metrics(out["nav"], knav).items():
            r["full_" + kk] = v
        for kk, v in V4.extended_metrics(out["nav"], knav, start=V4.OOS_START).items():
            r["oos_" + kk] = v
        return out, r

    rows, navs = [], {}
    # BASE (기준)
    out0, r0 = run_eval("FINAL_cap30_fix", W_base, ctx["light_e"])
    rows.append(r0); navs["FINAL_cap30_fix"] = out0["nav"]
    # T_ON 기준
    W_T = build_tw(1.0)
    outT, rT = run_eval("T_ON_cap30_fix", W_T, ctx["light_e"])
    rows.append(rT); navs["T_ON_cap30_fix"] = outT["nav"]
    # ON 가중 이웃
    for w_on in [0.5, 2.0]:
        W = build_tw(w_on)
        out, r = run_eval(f"ONweight{w_on}", W, ctx["light_e"])
        rows.append(r); navs[f"ONweight{w_on}"] = out["nav"]
    # 게이트 깊이 이웃
    for eg in [0.4, 0.6, 0.7]:
        e = L.regime_exposure(f, ctx["sd"], ctx["ed"], light=eg)["e"]
        out, r = run_eval(f"GateDepth{eg}", W_base, e)
        rows.append(r); navs[f"GateDepth{eg}"] = out["nav"]
        print("GateDepth", eg, "active months", int((e < 1).sum()), flush=True)
    # CleanTop 이웃
    for tn in [80, 120]:
        W = V4.build_weights(ctx, screen="ridge", topn=tn)
        out, r = run_eval(f"CleanTop{tn}", W, ctx["light_e"])
        rows.append(r); navs[f"CleanTop{tn}"] = out["nav"]

    for nm, r in zip([r["strategy"] for r in rows], rows):
        print(nm, "full %.2f/%.3f/%.1f oos %.2f/%.3f/%.1f SortinoO %.2f CalmarO %.2f" % (
            r["cagr_full"] * 100, r["sharpe_full"], r["mdd_full"] * 100, r["oos_cagr"] * 100, r["oos_sharpe"], r["oos_mdd"] * 100,
            r["oos_sortino"], r["oos_calmar"]), flush=True)

    rows.append(krow)
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "v4_r6_table.csv", index=False)
    # verdict vs 기준선 FINAL_cap30_fix: 교체 기준 OOS Sharpe ≥ 0.662 + 스트레스 유지(별도) + 2016~24 벤치 이상
    ver = []
    for _, r in tab[tab["strategy"] != "KOSPI200"].iterrows():
        ver.append({"strategy": r["strategy"], "oos_sharpe": r["oos_sharpe"],
                    "meets_0.662": bool(r["oos_sharpe"] >= 0.662),
                    "pass_2016_2024_vs_bench": bool(r["oos1624_cagr"] >= krow["oos1624_cagr"] and r["oos1624_sharpe"] >= krow["oos1624_sharpe"]),
                    "pass_full_line": bool(r["cagr_full"] >= krow["cagr_full"] - 0.01 and r["sharpe_full"] >= krow["sharpe_full"] and r["mdd_full"] > krow["mdd_full"]),
                    "pass_oos_line": bool(r["oos_cagr"] >= krow["oos_cagr"] - 0.01 and r["oos_sharpe"] >= krow["oos_sharpe"] and r["oos_mdd"] > krow["oos_mdd"])})
    vdf = pd.DataFrame(ver)
    vdf.to_csv(RES / "v4_r6_verdict.csv", index=False)
    pd.set_option("display.width", 400)
    print("\n=== R6 verdict ===")
    print(vdf.round(3).to_string(index=False))
    for nm in navs:
        navs[nm].to_csv(RES / f"v4_r6_nav_{nm}.csv", header=["nav"])
    print("DONE R6 part A", flush=True)


if __name__ == "__main__":
    main()
