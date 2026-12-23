"""v5 R2 진단 — V_screen 이웃(10/30%) 감도, 연도별 수익률, drawdown 에피소드, 제외 종목 통계.

보조 진단(승격 판정에 사용하지 않음; 보고서 기록용). DSR 시행 횟수에는 이웃 2개를 가산(N=111).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
import v4_lib as V4  # noqa: E402
from engine import metrics as metrics_v1  # noqa: E402
import importlib.util  # noqa: E402

RES = ROOT / "results"
BASE_CFG = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, min_trade=0.05)
HOLDOUT_START = "2020-01-31"


def load_v5e():
    spec = importlib.util.spec_from_file_location("v5exp", ROOT / "scripts" / "66_v5_experiments.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def build_screen(ctx, fund, pct, diag):
    f = ctx["f"]
    rows = {}
    for a, b in ctx["q_pairs"]:
        sel = V4.select_final(ctx, a, screen="ridge")
        if sel is None or len(sel) < 25:
            continue
        z3 = L.factor_z(f, a, sel.index.tolist())
        zs = load_v5e().fund_z_at(fund, f, a)
        zv = zs["zV"].reindex(sel.index) if len(zs) else pd.Series(index=sel.index, dtype=float)
        avail = zv.dropna()
        if len(avail) >= 25:
            n_drop = max(1, int(round(pct * len(avail))))
            sel2 = sel.drop(avail.nsmallest(n_drop).index)
            if a >= pd.Timestamp("2016-01-01"):
                diag.append({"sd": a, "pct": pct, "n_drop": n_drop, "dropped": ",".join(avail.nsmallest(n_drop).index)})
        else:
            sel2 = sel
        if len(sel2) >= 25:
            z3b = L.factor_z(f, a, sel2.index.tolist())
            w = sel2 * np.exp(0.5 * z3b.reindex(sel2.index).fillna(0.0))
            rows[b] = w / w.sum()
        else:
            w = sel * np.exp(0.5 * z3.reindex(sel.index).fillna(0.0))
            rows[b] = w / w.sum()
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def yearly_ret(nav):
    m = nav.resample("YE").last()
    r = m.pct_change()
    r.iloc[0] = m.iloc[0] / nav.iloc[0] - 1
    r.index = r.index.year
    return r * 100


def dd_episodes(nav, top=5):
    dd = nav / nav.cummax() - 1
    eps = []
    in_dd = False
    peak = nav.index[0]
    for i, d in enumerate(nav.index):
        if not in_dd and dd.iloc[i] < 0:
            in_dd = True
            peak = nav.index[i - 1] if i > 0 else d
        elif in_dd and dd.iloc[i] >= -1e-12:
            seg = nav.loc[peak:d]
            eps.append({"peak": peak.date(), "trough": seg.idxmin().date(), "recover": d.date(), "mdd": float(seg.min() / seg.iloc[0] - 1)})
            in_dd = False
    if in_dd:
        seg = nav.loc[peak:]
        eps.append({"peak": peak.date(), "trough": seg.idxmin().date(), "recover": None, "mdd": float(seg.min() / seg.iloc[0] - 1)})
    eps = sorted(eps, key=lambda x: x["mdd"])[:top]
    return eps


def main():
    v5e = load_v5e()
    ctx = V4.make_ctx()
    p, f, cal = ctx["p"], ctx["f"], ctx["cal"]
    fund, discl = v5e.fund_panels()
    knav = L.idx_nav(p, "idx_k200")
    W_base = v5e.build_variant_weights(ctx, fund, discl, "BASE", [])
    diag = []
    W_s10 = build_screen(ctx, fund, 0.10, diag)
    W_s20 = build_screen(ctx, fund, 0.20, diag)
    W_s30 = build_screen(ctx, fund, 0.30, diag)

    navs = {}
    out, m = L.run_bt(W_base, p, cost=V4.NET, exposure=ctx["light_e"], max_weight=0.30, **BASE_CFG)
    navs["FINAL_cap30_fix"] = out["nav"]
    for nm, W in [("V_screen10", W_s10), ("V_screen20", W_s20), ("V_screen30", W_s30)]:
        out, m = L.run_bt(W, p, cost=V4.NET, exposure=ctx["light_e"], max_weight=0.30, **BASE_CFG)
        navs[nm] = out["nav"]
        r = V4.summarize(out["nav"], nm, m)
        r["hold"] = V4.V3.monthly_metrics(V4.V3.oos_monthly(out["nav"]).loc[HOLDOUT_START:V4.OOS25_END], nm)
        print(nm, "full %.2f/%.3f/%.1f OOS %.2f/%.3f/%.1f hold %.2f/%.3f" % (
            r["cagr_full"] * 100, r["sharpe_full"], r["mdd_full"] * 100, r["oos_cagr"] * 100, r["oos_sharpe"],
            r["oos_mdd"] * 100, r["hold"]["cagr"] * 100, r["hold"]["sharpe"]), flush=True)
    # V_screen20은 위에서 재계산된 nav 사용(R2 저장 nav와 일치 확인)
    v20_saved = pd.read_csv(RES / "v5_nav_V5_V_screen20.csv", index_col=0, parse_dates=True).iloc[:, 0]
    print("V_screen20 recompute max diff:", float((navs["V_screen20"] - v20_saved.reindex(navs["V_screen20"].index)).abs().max()))
    v20 = navs["V_screen20"]

    yr = pd.DataFrame({nm: yearly_ret(nav) for nm, nav in navs.items()})
    yr["KOSPI200"] = yearly_ret(knav)
    yr.to_csv(RES / "v5_r2_yearly.csv")
    print("\n=== yearly returns (%) ===")
    print(yr.round(1).to_string())

    eps = {"FINAL_cap30_fix": dd_episodes(navs["FINAL_cap30_fix"]), "V_screen20": dd_episodes(v20)}
    print("\n=== top drawdown episodes ===")
    for nm, e in eps.items():
        print(nm)
        for x in e:
            print("  ", x)
    (RES / "v5_r2_drawdowns.json").write_text(json.dumps(eps, ensure_ascii=False, indent=1, default=str))

    dg = pd.DataFrame(diag)
    dg[dg["pct"] == 0.2] if (dg["pct"] == 0.2).any() else None
    summ = dg.groupby("pct")["n_drop"].agg(["mean", "min", "max"]).round(2)
    print("\nexcluded per rebalance by pct:", summ.to_dict("index"))
    # V_screen20 제외 빈도
    d20 = dg[np.isclose(dg["pct"], 0.2)]
    print("V_screen20 avg excluded:", round(d20["n_drop"].mean(), 2) if len(d20) else "n/a")
    fr = pd.Series([c for s in dg[dg.pct == 0.3]["dropped"] for c in s.split(",") if c]).value_counts()
    meta = pd.read_csv(ROOT / "data" / "panel_meta.csv", dtype={"Unnamed: 0": str})
    nm_map = dict(zip(meta["Unnamed: 0"].str.zfill(8), meta["name"]))
    fr20 = pd.Series([c for s in dg[np.isclose(dg.pct, 0.2)]["dropped"] if s for c in s.split(",") if c]).value_counts()
    print("top excluded codes (screen20):", {c: int(v) for c, v in fr20.head(10).items()})

    print("\nDONE diag", flush=True)


if __name__ == "__main__":
    main()
