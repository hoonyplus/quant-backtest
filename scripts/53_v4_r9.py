"""v4 R9: 동결 후보 강건성 기록 — 리밸런스 시점 1개월 이동, 모멘텀 lookback 9-1/15-1, 저변동 창 40/90.

교체 후보 아님(기록 전용). strict cap30, 비용 동일.
"""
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
BASE_CFG = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, min_trade=0.05, max_weight=0.30)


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

    mom9 = (close.shift(21) / close.shift(189) - 1.0).astype(np.float32)
    mom15 = (close.shift(21) / close.shift(315) - 1.0).astype(np.float32)
    f = dict(f); f["mom9_1"] = mom9; f["mom15_1"] = mom15

    def factor_z_custom(sd, uni, mom_key, vol_key):
        z_m = L.rank_z(f[mom_key].loc[sd, uni])
        z_l = L.rank_z(-f[vol_key].loc[sd, uni])
        z_t = L.rank_z(f["ma_gap"].loc[sd, uni])
        parts = pd.concat([z_m.rename("m"), z_l.rename("l"), z_t.rename("t")], axis=1)
        z = parts.mean(axis=1)
        z[parts.notna().sum(axis=1) < 2] = np.nan
        return z

    def build(q_signal_months, mom_key="r252_21", vol_key="vol60", screen_vol_key="vol60"):
        rows = {}
        for a, b in ctx["q_pairs"] if q_signal_months == (3, 6, 9, 12) else [(a, b) for a, b in ctx["pairs"] if a.month in q_signal_months]:
            sel = V4.clean_mcap(ctx, a)
            if sel is None:
                continue
            v = f[screen_vol_key].loc[a, sel.index].astype(float).dropna()
            if len(v) >= 50:
                sel = sel.drop(v.nlargest(20).index)
            if a.year >= 2016 and a in ctx["pred_by_sd"]:
                pm = ctx["pred_by_sd"][a].reindex(sel.index).dropna()
                if len(pm) >= 60:
                    sel = sel.drop(pm.nsmallest(30).index)
            if len(sel) < 25:
                continue
            z = factor_z_custom(a, sel.index.tolist(), mom_key, vol_key)
            if z.notna().sum() < 20:
                continue
            w = sel * np.exp(0.5 * z.reindex(sel.index).fillna(0.0))
            rows[b] = w / w.sum()
        return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)

    def run_eval(nm, W, exposure=None):
        ex = ctx["light_e"] if exposure is None else exposure
        out, m = L.run_bt(W, p, cost=V4.NET, exposure=ex, **BASE_CFG)
        r = V4.summarize(out["nav"], nm, m)
        for kk, v in V4.extended_metrics(out["nav"], knav).items():
            r["full_" + kk] = v
        for kk, v in V4.extended_metrics(out["nav"], knav, start=V4.OOS_START).items():
            r["oos_" + kk] = v
        return out, r

    rows = []
    out, r0 = run_eval("FINAL_cap30_fix", V4.build_weights(ctx, screen="ridge"))
    rows.append(r0)
    for nm, qm, mk, vk, svk in [
        ("RebalanceShift1M", (2, 5, 8, 11), "r252_21", "vol60", "vol60"),
        ("Mom9_1", (3, 6, 9, 12), "mom9_1", "vol60", "vol60"),
        ("Mom15_1", (3, 6, 9, 12), "mom15_1", "vol60", "vol60"),
        ("VolWin40", (3, 6, 9, 12), "r252_21", "vol40", "vol40"),
        ("VolWin90", (3, 6, 9, 12), "r252_21", "vol90", "vol90"),
    ]:
        W = build(qm, mk, vk, svk)
        out, r = run_eval(nm, W)
        rows.append(r)
        print(nm, "full %.2f/%.3f/%.1f oos %.2f/%.3f/%.1f SortinoO %.2f up %.2f dn %.2f" % (
            r["cagr_full"] * 100, r["sharpe_full"], r["mdd_full"] * 100, r["oos_cagr"] * 100, r["oos_sharpe"], r["oos_mdd"] * 100,
            r["oos_sortino"], r["oos_up_capture"], r["oos_down_capture"]), flush=True)
        out["nav"].to_csv(RES / f"v4_r9_nav_{nm}.csv", header=["nav"])

    rows.append(krow)
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "v4_r9_table.csv", index=False)
    pd.set_option("display.width", 400)
    cols = ["strategy", "cagr_full", "sharpe_full", "mdd_full", "oos_cagr", "oos_sharpe", "oos_mdd", "oos1624_cagr", "oos1624_sharpe",
            "oos2526_cagr", "oos2526_sharpe", "ann_turnover", "avg_eff_n", "oos_sortino", "oos_calmar", "oos_up_capture", "oos_down_capture"]
    print("\n=== R9 robustness (기록용, 교체 없음) ===")
    print(tab[[c for c in cols if c in tab.columns]].round(3).to_string(index=False))
    print("DONE R9", flush=True)


if __name__ == "__main__":
    main()
