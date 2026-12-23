"""v5 R2 이웃 진단 — V_screen 10/20/30% 전체 지표·부트스트랩·스트레스·DSR(N=111).

보조 진단(승격 판정 아님). results/v5_r2_screen_neighbors.csv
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


def main():
    v5e = load_v5e()
    import importlib.util as iu
    spec = iu.spec_from_file_location("r2", ROOT / "scripts" / "67_v5_r2.py")
    r2 = iu.module_from_spec(spec)
    spec.loader.exec_module(r2)

    ctx = V4.make_ctx()
    p, cal = ctx["p"], ctx["cal"]
    fund, discl = v5e.fund_panels()
    knav = L.idx_nav(p, "idx_k200")

    def run(W, nm):
        out, m = L.run_bt(W, p, cost=V4.NET, exposure=ctx["light_e"], max_weight=0.30, **BASE_CFG)
        r = V4.summarize(out["nav"], nm, m)
        exo = V4.extended_metrics(out["nav"], knav, start=V4.OOS_START)
        for k, v in exo.items():
            r["oos_" + k] = v
        hm = V4.V3.monthly_metrics(V4.V3.oos_monthly(out["nav"]).loc[HOLDOUT_START:V4.OOS25_END], nm)
        r["hold_cagr"], r["hold_sharpe"], r["hold_mdd"] = hm.get("cagr"), hm.get("sharpe"), hm.get("mdd")
        t2m, t2x = v5e.top2_conc(W)
        r["top2_mean"], r["top2_max"] = t2m, t2x
        return out["nav"], r, m

    # weights
    import importlib.util as iu2
    spec68 = iu2.spec_from_file_location("d68", ROOT / "scripts" / "68_v5_r2_diag.py")
    d68 = iu2.module_from_spec(spec68)
    spec68.loader.exec_module(d68)
    Ws = {"FINAL_cap30_fix": v5e.build_variant_weights(ctx, fund, discl, "BASE", [])}
    for pct, nm in [(0.10, "V_screen10"), (0.20, "V_screen20"), (0.30, "V_screen30")]:
        Ws[nm] = d68.build_screen(ctx, fund, pct, [])

    rows, navs = [], {}
    for nm, W in Ws.items():
        nav, r, m = run(W, nm)
        navs[nm] = nav
        rows.append(r)
        if nm.startswith("V_screen"):
            nav.to_csv(RES / f"v5_nav_{nm}.csv", header=["nav"])  # v5.1: 짝지은 부트스트랩(70번) 재사용용
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "v5_r2_screen_neighbors.csv", index=False)

    # bootstrap OOS + stress delay1 slip03
    bt = {}
    for nm, nav in navs.items():
        bt[nm] = v5e.boot_pair(nav, knav, start=V4.OOS_START)
    def shift_series(s, n=1):
        out = []
        for d in s.index:
            pos = cal.get_loc(d)
            out.append(cal[pos + n] if pos + n < len(cal) else pd.NaT)
        return pd.Series(s.values, index=pd.DatetimeIndex(out)).dropna()
    def shift_w(W, n=1):
        W2 = W.copy(); W2.index = V4.shift_exec(ctx, W.index, n)
        return W2[~W2.index.isna()]
    ed = shift_series(ctx["light_e"], 1); ed = ed[~ed.index.duplicated()]
    st = {}
    for nm, W in Ws.items():
        out, m = L.run_bt(shift_w(W, 1), p, cost=V4.SLIP03, exposure=ed, max_weight=0.30, **BASE_CFG)
        r = V4.summarize(out["nav"], nm, m)
        st[nm] = r
    for nm in Ws:
        tab.loc[tab["strategy"] == nm, "boot_p_alpha"] = bt[nm]["p_alpha_gt0"]
        tab.loc[tab["strategy"] == nm, "stress_oos_sharpe"] = st[nm]["oos_sharpe"]
        tab.loc[tab["strategy"] == nm, "stress_oos_cagr"] = st[nm]["oos_cagr"]
        tab.loc[tab["strategy"] == nm, "stress_oos_mdd"] = st[nm]["oos_mdd"]
    tab.to_csv(RES / "v5_r2_screen_neighbors.csv", index=False)

    # DSR N=111 (v4 registry + R1 6 + R2 2 + neighbors 2)
    trial = {}
    for fn, col in [("v3_r3_table.csv", "oos_sharpe"), ("v3_r4_table.csv", "oos_sharpe"), ("v3_r5_table.csv", "oos_sharpe"),
                    ("v3_r7_table.csv", "oos_sharpe"), ("v3_r9_table.csv", "oos_sharpe"), ("v3_r10_table.csv", "oos_sharpe")]:
        fp = RES / fn
        if fp.exists():
            d = pd.read_csv(fp)
            if col in d.columns:
                for _, r in d.iterrows():
                    if pd.notna(r.get(col)):
                        trial.setdefault("v3:" + str(r["strategy"]), float(r[col]))
    for fn in ["v3_r1_oos_metrics.csv", "v3_r2_oos_metrics.csv"]:
        fp = RES / fn
        if fp.exists():
            d = pd.read_csv(fp)
            if "window" in d.columns:
                d = d[d["window"].astype(str).str.contains("OOS")]
            for _, r in d.iterrows():
                if pd.notna(r.get("sharpe")):
                    trial.setdefault("v3:" + str(r["strategy"]), float(r["sharpe"]))
    for fn in ["v4_r1_table.csv", "v4_r3_gate_table.csv", "v4_r3_apply_table.csv", "v4_r4_robust_table.csv",
               "v4_r6_table.csv", "v4_r7_table.csv", "v4_r10_table.csv"]:
        d = pd.read_csv(RES / fn)
        for _, r in d.iterrows():
            if str(r.get("strategy")) in ("KOSPI200", "nan") or pd.isna(r.get("oos_sharpe")):
                continue
            trial.setdefault("v4:" + str(r["strategy"]), float(r["oos_sharpe"]))
    for fn, pref in [("v5_ablation_table.csv", "v5r1"), ("v5_r2_table.csv", "v5r2")]:
        d = pd.read_csv(RES / fn)
        for _, r in d.iterrows():
            if str(r["strategy"]).startswith("V5_"):
                trial[pref + ":" + str(r["strategy"])] = float(r["oos_sharpe"])
    for nm in ["V_screen10", "V_screen30"]:
        trial["v5neighbor:" + nm] = float(tab.loc[tab["strategy"] == nm, "oos_sharpe"].iloc[0])
    trial_sr = np.array(list(trial.values()))
    N = len(trial_sr)
    g = 0.5772156649

    def dsr(sr_m, N_, tr, T, sk, ku):
        var = np.var(tr / np.sqrt(12), ddof=1)
        sr0 = np.sqrt(var) * ((1 - g) * norm.ppf(1 - 1 / N_) + g * norm.ppf(1 - 1 / (N_ * np.e)))
        z = (sr_m - sr0) * np.sqrt(T - 1) / np.sqrt(1 - sk * sr_m + (ku - 1) / 4 * sr_m ** 2)
        return float(norm.cdf(z)), float(sr0 * np.sqrt(12))

    dsr_rows = []
    for nm in Ws:
        rs = V4.V3.monthly_ret(navs[nm])
        for scope in ["oos", "full"]:
            r_ = rs.loc[V4.OOS_START:].to_numpy() if scope == "oos" else rs.to_numpy()
            sr_m = r_.mean() / r_.std(ddof=1)
            dprob, sr0 = dsr(sr_m, N, trial_sr, len(r_), float(pd.Series(r_).skew()), float(pd.Series(r_).kurt() + 3.0))
            dsr_rows.append({"strategy": nm, "scope": scope, "N_trials": N, "sr0_ann": sr0,
                             "sr_obs_ann": sr_m * np.sqrt(12), "dsr_prob": dprob})
    ddf = pd.DataFrame(dsr_rows)
    ddf.to_csv(RES / "v5_r2_screen_neighbors_dsr.csv", index=False)

    cols = ["strategy", "cagr_full", "sharpe_full", "mdd_full", "oos_cagr", "oos_sharpe", "oos_mdd",
            "oos1624_cagr", "oos1624_sharpe", "oos2526_cagr", "oos2526_sharpe", "hold_cagr", "hold_sharpe", "hold_mdd",
            "oos_sortino", "oos_calmar", "oos_down_capture", "ann_turnover", "cost_paid_pct_yr", "top2_mean",
            "boot_p_alpha", "stress_oos_cagr", "stress_oos_sharpe", "stress_oos_mdd"]
    show = tab[cols].copy()
    for c in ["cagr_full", "mdd_full", "oos_cagr", "oos_mdd", "oos1624_cagr", "oos2526_cagr", "hold_cagr", "hold_mdd",
              "oos_down_capture", "cost_paid_pct_yr", "top2_mean", "stress_oos_cagr", "stress_oos_mdd"]:
        show[c] = (show[c].astype(float) * 100).round(2)
    for c in ["sharpe_full", "oos_sharpe", "oos1624_sharpe", "oos2526_sharpe", "hold_sharpe", "oos_sortino",
              "oos_calmar", "ann_turnover", "boot_p_alpha", "stress_oos_sharpe"]:
        show[c] = show[c].astype(float).round(3)
    pd.set_option("display.width", 400)
    print(show.to_string(index=False))
    print("\n=== DSR N=%d ===" % N)
    print(ddf.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
