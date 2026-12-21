"""v4 R11: 동결 후보 강건성(기록 전용) — 유니버스 150/250, 밴드 0.1/0.3, partial 0.8."""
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
BASE = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, min_trade=0.05, max_weight=0.30)


def main():
    ctx = V4.make_ctx()
    p, f, close = ctx["p"], ctx["f"], ctx["close"]
    knav = L.idx_nav(p, "idx_k200")
    to20 = ctx["to20"]

    def clean_mcap(a, topn=100, K=5.0, ulimit=200):
        uni = f["universe_mask"].loc[a] & (f["rank_mcap"].loc[a] <= ulimit)
        uni = uni[uni].index.tolist()
        if len(uni) < 50:
            return None
        mc = p["mcap"].loc[a, uni].astype(float)
        ann = to20.loc[a, uni].astype(float) * 252.0
        ratio = (mc / ann).replace([np.inf, -np.inf], np.nan)
        ok = ratio.notna() & (ratio > 0) & (ratio <= K) & (mc > 0)
        sel = mc[ok].sort_values(ascending=False).head(topn)
        return sel if len(sel) >= 30 else None

    def make_w(ulimit=200, topn=100):
        rows = {}
        for a, b in ctx["q_pairs"]:
            sel = clean_mcap(a, topn, 5.0, ulimit)
            if sel is None:
                continue
            v = f["vol60"].loc[a, sel.index].astype(float).dropna()
            if len(v) >= 50:
                sel = sel.drop(v.nlargest(20).index)
            if a.year >= 2016 and a in ctx["pred_by_sd"]:
                pm = ctx["pred_by_sd"][a].reindex(sel.index).dropna()
                if len(pm) >= 60:
                    sel = sel.drop(pm.nsmallest(30).index)
            if len(sel) < 25:
                continue
            z = L.factor_z(f, a, sel.index.tolist())
            if z.notna().sum() < 20:
                continue
            w = sel * np.exp(0.5 * z.reindex(sel.index).fillna(0.0))
            rows[b] = w / w.sum()
        return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)

    def run_eval(nm, W, cfg):
        out, m = L.run_bt(W, p, cost=V4.NET, exposure=ctx["light_e"], **cfg)
        r = V4.summarize(out["nav"], nm, m)
        for kk, v in V4.extended_metrics(out["nav"], knav).items():
            r["full_" + kk] = v
        for kk, v in V4.extended_metrics(out["nav"], knav, start=V4.OOS_START).items():
            r["oos_" + kk] = v
        return out, r

    rk = metrics_v1(knav); ro = V4.V3.oos_monthly(knav)
    ko = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS25_END], "K"); k24 = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS16_24_END], "K")
    k26 = V4.V3.monthly_metrics(ro.loc["2025-01-31":V4.OOS25_END], "K")
    krow = {"cagr_full": rk["cagr"], "sharpe_full": rk["sharpe"], "mdd_full": rk["mdd"], "oos_cagr": ko["cagr"],
            "oos_sharpe": ko["sharpe"], "oos_mdd": ko["mdd"], "oos1624_cagr": k24["cagr"], "oos1624_sharpe": k24["sharpe"],
            "oos2526_cagr": k26["cagr"], "oos2526_sharpe": k26["sharpe"]}

    W_base = make_w(200)
    rows = []
    _, r0 = run_eval("FINAL_cap30_fix", W_base, BASE); rows.append(r0)
    print("FINAL_cap30_fix", "%.2f/%.3f/%.1f oos %.2f/%.3f/%.1f" % (r0["cagr_full"] * 100, r0["sharpe_full"], r0["mdd_full"] * 100, r0["oos_cagr"] * 100, r0["oos_sharpe"], r0["oos_mdd"] * 100), flush=True)
    specs = [("Univ150", make_w(150), BASE), ("Univ250", make_w(250), BASE),
             ("Band01", W_base, dict(BASE, band_rel=0.1)), ("Band03", W_base, dict(BASE, band_rel=0.3)),
             ("Partial08", W_base, dict(BASE, partial=0.8))]
    for nm, W, cfg in specs:
        out, r = run_eval(nm, W, cfg); rows.append(r)
        print(nm, "%.2f/%.3f/%.1f oos %.2f/%.3f/%.1f turn %.2f cost %.3f%%p" % (
            r["cagr_full"] * 100, r["sharpe_full"], r["mdd_full"] * 100, r["oos_cagr"] * 100, r["oos_sharpe"], r["oos_mdd"] * 100,
            r.get("ann_turnover", np.nan), r.get("cost_paid_pct_yr", np.nan)), flush=True)
    rows.append(krow)
    tab = pd.DataFrame(rows); tab.to_csv(RES / "v4_r11_table.csv", index=False)
    print("DONE R11", flush=True)


if __name__ == "__main__":
    main()
