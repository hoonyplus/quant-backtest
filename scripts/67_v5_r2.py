"""v5 R2 — 가치(V) 틸트 강도·스크린 2변형 (사전등록: results/v5_r2_preregistration.md).

- V_tilt1: z4 = z3 + zV (exp(0.5·z4) = 0.5·z3 + 0.5·zV), 결측 zV → z3만.
- V_screen20: 선택 50 중 zV 가용 종목 하위 20% 제외 후 z3 가중.
- 평가·판정·부트스트랩·스트레스·DSR(N=109) 동일 프로토콜.

산출: results/v5_r2_table.csv, v5_r2_bootstrap.csv, v5_r2_stress.csv, v5_r2_verdict.csv,
      v5_r2_dsr.csv, v5_r2_nav_{name}.csv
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
import engine_v2 as E2  # noqa: E402
from engine import metrics as metrics_v1  # noqa: E402
import importlib.util  # noqa: E402

RES = ROOT / "results"
OD = ROOT / "data" / "opendart"
BASE_CFG = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, min_trade=0.05)
HOLDOUT_START = "2020-01-31"

# 66_v5_experiments.py의 헬퍼 재사용
spec = importlib.util.spec_from_file_location("v5exp", ROOT / "scripts" / "66_v5_experiments.py")
v5e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v5e)


def build_r2_weights(ctx, fund, discl, kind, diag):
    f = ctx["f"]
    rows = {}
    for a, b in ctx["q_pairs"]:
        sel = V4.select_final(ctx, a, screen="ridge")
        if sel is None or len(sel) < 25:
            continue
        z3 = L.factor_z(f, a, sel.index.tolist())
        if z3.notna().sum() < 20:
            continue
        zs = v5e.fund_z_at(fund, f, a)
        zv = zs["zV"].reindex(sel.index) if len(zs) else pd.Series(index=sel.index, dtype=float)
        diag.append({"sd": a, "n_sel": len(sel), "cov_V": float(zv.notna().mean())})
        if kind == "V_tilt1":
            z4 = z3.reindex(sel.index).astype(float).copy()
            ok = zv.notna()
            z4[ok] = z4[ok] + zv[ok]
            w = sel * np.exp(0.5 * z4.fillna(z3.reindex(sel.index).fillna(0.0)))
            rows[b] = w / w.sum()
        elif kind == "V_screen20":
            avail = zv.dropna()
            if len(avail) >= 25:
                n_drop = max(1, int(round(0.2 * len(avail))))
                sel2 = sel.drop(avail.nsmallest(n_drop).index)
            else:
                sel2 = sel
            if len(sel2) >= 25:
                z3b = L.factor_z(f, a, sel2.index.tolist())
                w = sel2 * np.exp(0.5 * z3b.reindex(sel2.index).fillna(0.0))
                rows[b] = w / w.sum()
            else:
                w = sel * np.exp(0.5 * z3.reindex(sel.index).fillna(0.0))
                rows[b] = w / w.sum()
        else:
            raise ValueError(kind)
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def main():
    ctx = V4.make_ctx()
    p, f, close, cal = ctx["p"], ctx["f"], ctx["close"], ctx["cal"]
    fund, discl = v5e.fund_panels()
    knav = L.idx_nav(p, "idx_k200")
    rk = metrics_v1(knav)
    ro = V4.V3.oos_monthly(knav)
    ko = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS25_END], "K")
    k24 = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS16_24_END], "K")
    k26 = V4.V3.monthly_metrics(ro.loc["2025-01-31":V4.OOS25_END], "K")
    kh_ = V4.V3.monthly_metrics(ro.loc[HOLDOUT_START:V4.OOS25_END], "K")

    diag = []
    W_base = v5e.build_variant_weights(ctx, fund, discl, "BASE", [])
    Ws = {"FINAL_cap30_fix": W_base}
    for k in ["V_tilt1", "V_screen20"]:
        Ws["V5_" + k] = build_r2_weights(ctx, fund, discl, k, diag)
    pd.DataFrame(diag).to_csv(RES / "v5_r2_weight_coverage.csv", index=False)

    def run_eval(nm, W, exposure, cost=V4.NET):
        out, m = L.run_bt(W, p, cost=cost, exposure=exposure, max_weight=0.30, **BASE_CFG)
        r = V4.summarize(out["nav"], nm, m)
        for kk, v in V4.extended_metrics(out["nav"], knav).items():
            r["full_" + kk] = v
        for kk, v in V4.extended_metrics(out["nav"], knav, start=V4.OOS_START).items():
            r["oos_" + kk] = v
        rmo = V4.V3.oos_monthly(out["nav"]).loc[HOLDOUT_START:V4.OOS25_END]
        hm = V4.V3.monthly_metrics(rmo, nm)
        r["hold_cagr"], r["hold_sharpe"], r["hold_mdd"] = hm.get("cagr"), hm.get("sharpe"), hm.get("mdd")
        t2m, t2x = v5e.top2_conc(W)
        r["top2_mean"], r["top2_max"] = t2m, t2x
        return out, r

    rows, navs = [], {}
    for nm, W in Ws.items():
        out, r = run_eval(nm, W, ctx["light_e"])
        navs[nm] = out["nav"]
        rows.append(r)
        print(nm, "full %.2f/%.3f/%.1f OOS %.2f/%.3f/%.1f hold %.2f/%.3f Sortino %.2f" % (
            r["cagr_full"] * 100, r["sharpe_full"], r["mdd_full"] * 100, r["oos_cagr"] * 100, r["oos_sharpe"],
            r["oos_mdd"] * 100, r["hold_cagr"] * 100, r["hold_sharpe"], r["oos_sortino"]), flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "v5_r2_table.csv", index=False)
    for nm, nav in navs.items():
        nav.to_csv(RES / f"v5_nav_{nm}.csv", header=["nav"])

    bt = []
    for nm, nav in navs.items():
        bt.append({"strategy": nm, "scope": "oos", **v5e.boot_pair(nav, knav, start=V4.OOS_START)})
        bt.append({"strategy": nm, "scope": "hold2020", **v5e.boot_pair(nav, knav, start=HOLDOUT_START)})
    btd = pd.DataFrame(bt)
    btd.to_csv(RES / "v5_r2_bootstrap.csv", index=False)

    def shift_series(s, n=1):
        out = []
        for d in s.index:
            pos = cal.get_loc(d)
            out.append(cal[pos + n] if pos + n < len(cal) else pd.NaT)
        return pd.Series(s.values, index=pd.DatetimeIndex(out)).dropna()

    def shift_w(W, n=1):
        W2 = W.copy()
        W2.index = V4.shift_exec(ctx, W.index, n)
        return W2[~W2.index.isna()]

    ed = shift_series(ctx["light_e"], 1)
    ed = ed[~ed.index.duplicated()]
    srows = []
    for nm, W in Ws.items():
        out, r = run_eval(f"{nm}__delay1_slip03", shift_w(W, 1), ed, cost=V4.SLIP03)
        srows.append(r)
        print("stress", nm, "OOS %.2f/%.3f/%.1f" % (r["oos_cagr"] * 100, r["oos_sharpe"], r["oos_mdd"] * 100), flush=True)
    stress = pd.DataFrame(srows)
    stress.to_csv(RES / "v5_r2_stress.csv", index=False)

    base_row = tab[tab["strategy"] == "FINAL_cap30_fix"].iloc[0]
    st_base = stress[stress["strategy"] == "FINAL_cap30_fix__delay1_slip03"].iloc[0]
    bt_oos = btd[btd["scope"] == "oos"].set_index("strategy")
    verdict = []
    for _, r in tab.iterrows():
        nm = r["strategy"]
        if nm == "FINAL_cap30_fix":
            continue
        st = stress[stress["strategy"] == nm + "__delay1_slip03"].iloc[0]
        v = {"strategy": nm, "oos_sharpe_gain": float(r["oos_sharpe"] - base_row["oos_sharpe"]),
             "rule1_sharpe_plus002": bool(r["oos_sharpe"] >= base_row["oos_sharpe"] + 0.02),
             "rule1_oos_cagr_ge": bool(r["oos_cagr"] >= base_row["oos_cagr"]),
             "rule1_oos_mdd_ok": bool(r["oos_mdd"] >= base_row["oos_mdd"] - 1e-9),
             "r2_1624_ge": bool(r["oos1624_sharpe"] >= base_row["oos1624_sharpe"] and r["oos1624_cagr"] >= base_row["oos1624_cagr"]),
             "r2_stress_ok": bool(st["oos_sharpe"] >= st_base["oos_sharpe"] + 0.02 and st["oos_cagr"] >= st_base["oos_cagr"] - 0.005 and st["oos_mdd"] >= st_base["oos_mdd"] - 0.02),
             "r2_boot_p_ge_base": bool(bt_oos.loc[nm, "p_alpha_gt0"] >= bt_oos.loc["FINAL_cap30_fix", "p_alpha_gt0"]),
             "r2_holdout_plus002": bool(r["hold_sharpe"] >= base_row["hold_sharpe"] + 0.02),
             "hold_sharpe_gain": float(r["hold_sharpe"] - base_row["hold_sharpe"])}
        v["PROMOTE"] = bool(v["rule1_sharpe_plus002"] and v["rule1_oos_cagr_ge"] and v["rule1_oos_mdd_ok"] and
                            v["r2_1624_ge"] and v["r2_stress_ok"] and v["r2_boot_p_ge_base"] and v["r2_holdout_plus002"])
        verdict.append(v)
    vd = pd.DataFrame(verdict)
    vd.to_csv(RES / "v5_r2_verdict.csv", index=False)

    # DSR: v4 레지스트리 + v5 R1 6 + R2 2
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
        fp = RES / fn
        if fp.exists():
            d = pd.read_csv(fp)
            for _, r in d.iterrows():
                if str(r.get("strategy")) in ("KOSPI200", "nan") or pd.isna(r.get("oos_sharpe")):
                    continue
                key = "v4:" + str(r["strategy"])
                if key not in trial:
                    trial[key] = float(r["oos_sharpe"])
    r1 = pd.read_csv(RES / "v5_ablation_table.csv")
    for _, r in r1.iterrows():
        if str(r["strategy"]).startswith("V5_"):
            trial["v5r1:" + str(r["strategy"])] = float(r["oos_sharpe"])
    for _, r in tab.iterrows():
        if str(r["strategy"]).startswith("V5_"):
            trial["v5r2:" + str(r["strategy"])] = float(r["oos_sharpe"])
    trial_sr = np.array(list(trial.values()))
    N = len(trial_sr)
    gamma_em = 0.5772156649

    def dsr(sr_m, N_, trial_sr_ann, T, skew_, kurt_):
        var_sr = np.var(trial_sr_ann / np.sqrt(12), ddof=1)
        sr0 = np.sqrt(var_sr) * ((1 - gamma_em) * norm.ppf(1 - 1 / N_) + gamma_em * norm.ppf(1 - 1 / (N_ * np.e)))
        z = (sr_m - sr0) * np.sqrt(T - 1) / np.sqrt(1 - skew_ * sr_m + (kurt_ - 1) / 4 * sr_m ** 2)
        return {"T": int(T), "N_trials": int(N_), "sr0_ann": float(sr0 * np.sqrt(12)), "sr_obs_ann": float(sr_m * np.sqrt(12)),
                "dsr_prob": float(norm.cdf(z)), "z": float(z)}

    dout = []
    for nm, nav in navs.items():
        rs = V4.V3.monthly_ret(nav)
        for scope in ["oos", "full"]:
            r_ = rs.loc[V4.OOS_START:].to_numpy() if scope == "oos" else rs.to_numpy()
            sr_m = r_.mean() / r_.std(ddof=1)
            dout.append({"strategy": nm, "scope": scope, **dsr(sr_m, N, trial_sr, len(r_), float(pd.Series(r_).skew()),
                                                                float(pd.Series(r_).kurt() + 3.0))})
    pd.DataFrame(dout).to_csv(RES / "v5_r2_dsr.csv", index=False)

    pd.set_option("display.width", 400)
    cols = ["strategy", "cagr_full", "sharpe_full", "mdd_full", "oos_cagr", "oos_sharpe", "oos_mdd",
            "oos1624_cagr", "oos1624_sharpe", "oos2526_cagr", "oos2526_sharpe", "hold_cagr", "hold_sharpe", "hold_mdd",
            "oos_sortino", "oos_calmar", "oos_up_capture", "oos_down_capture", "ann_turnover", "avg_eff_n",
            "cost_paid_pct_yr", "top2_mean", "top2_max"]
    show = tab[[c for c in cols if c in tab.columns]].copy()
    for c in ["cagr_full", "mdd_full", "oos_cagr", "oos_mdd", "oos1624_cagr", "oos2526_cagr", "hold_cagr", "hold_mdd",
              "oos_up_capture", "oos_down_capture", "cost_paid_pct_yr", "top2_mean", "top2_max"]:
        show[c] = (show[c].astype(float) * 100).round(2)
    for c in ["sharpe_full", "oos_sharpe", "oos1624_sharpe", "oos2526_sharpe", "hold_sharpe", "oos_sortino",
              "oos_calmar", "ann_turnover", "avg_eff_n"]:
        show[c] = show[c].astype(float).round(3)
    print("\n=== v5 R2 table ===")
    print(show.to_string(index=False))
    print("\n=== R2 verdict ===")
    print(vd.to_string(index=False))
    print("\n=== bootstrap (R2) ===")
    print(btd.round(3).to_string(index=False))
    print("\n=== DSR N=%d ===" % N)
    print(pd.DataFrame(dout).round(4).to_string(index=False))
    print("\nDONE R2", flush=True)


if __name__ == "__main__":
    main()
