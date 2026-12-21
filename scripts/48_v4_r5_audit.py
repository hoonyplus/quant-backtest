"""v4 R5: 상한(_cap_weights) 버그 수정 후 감사 재검증 + 최종 후보 결정.

- engine_v2._cap_weights 수정(엄격 상한) 후 cap이 쓰인 변형을 재계산한다(새 변형 아님 → DSR N에 미가산).
- 검증: FINAL_cap30(strict30), T_ON(strict30), S_ON(strict30), cap20/25/35 이웃(BASE·T_ON), FastDD, CapRelax40.
- FINAL_strict30·T_ON_strict30: 스트레스(delay1+slip0.3, slip2x), 부트스트랩, Deflated Sharpe(N=82).
- 최종 후보: 사전 규칙상 T_ON의 strict BASE 대비 OOS Sharpe +0.009 < +0.02 → 교체 불가.
  주 후보 = 수정된 FINAL_cap30(strict30). T_ON은 대안(페이퍼 병행).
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

RES = ROOT / "results"
BASE_CFG = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, min_trade=0.05)


def main():
    ctx = V4.make_ctx()
    p, f, close, cal = ctx["p"], ctx["f"], ctx["close"], ctx["cal"]
    knav = L.idx_nav(p, "idx_k200")
    rk = metrics_v1(knav)
    ro = V4.V3.oos_monthly(knav)
    ko = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS25_END], "K")
    k24 = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS16_24_END], "K")
    k26 = V4.V3.monthly_metrics(ro.loc["2025-01-31":V4.OOS25_END], "K")
    krow = {"cagr_full": rk["cagr"], "sharpe_full": rk["sharpe"], "mdd_full": rk["mdd"],
            "oos_cagr": ko["cagr"], "oos_sharpe": ko["sharpe"], "oos_mdd": ko["mdd"],
            "oos1624_cagr": k24["cagr"], "oos1624_sharpe": k24["sharpe"],
            "oos2526_cagr": k26["cagr"], "oos2526_sharpe": k26["sharpe"]}
    exf = V4.extended_metrics(knav, knav); exo = V4.extended_metrics(knav, knav, start=V4.OOS_START)
    for kk, v in exf.items():
        krow["full_" + kk] = v
    for kk, v in exo.items():
        krow["oos_" + kk] = v

    # ---------- 가중치 ----------
    log_open = np.log(p["open_ff"].where(p["open_ff"] > 0))
    log_close = np.log(close.where(close > 0))
    on_ret = (log_open - log_close.shift(1)).astype(np.float32)
    on126 = on_ret.rolling(126, min_periods=100).sum().astype(np.float32)

    W_base = V4.build_weights(ctx, screen="ridge")
    rows_T, rows_S = {}, {}
    for a, b in ctx["q_pairs"]:
        sel = V4.select_final(ctx, a, screen="ridge")
        if sel is None or len(sel) < 25:
            continue
        z3 = L.factor_z(f, a, sel.index.tolist())
        zs_on = L.rank_z(on126.loc[a, sel.index.tolist()].astype(float))
        # T_ON
        parts = pd.concat([z3.rename("a"), (-zs_on).rename("b")], axis=1)
        z4 = parts.mean(axis=1)
        z4[parts.notna().sum(axis=1) < 2] = np.nan
        w = sel * np.exp(0.5 * z4.reindex(sel.index).fillna(0.0))
        rows_T[b] = w / w.sum()
        # S_ON
        if zs_on.notna().sum() >= 50:
            sel2 = sel.drop(zs_on.nlargest(20).index)
            if len(sel2) >= 25:
                z3b = L.factor_z(f, a, sel2.index.tolist())
                if z3b.notna().sum() >= 20:
                    w2 = sel2 * np.exp(0.5 * z3b.reindex(sel2.index).fillna(0.0))
                    rows_S[b] = w2 / w2.sum()
    W_T = pd.DataFrame.from_dict(rows_T, orient="index").fillna(0.0)
    W_S = pd.DataFrame.from_dict(rows_S, orient="index").fillna(0.0)

    def cap_check(W, cap):
        mx_pre, mx_post = [], []
        for b, row in W.iterrows():
            w = row[row > 0].astype(float); w = w / w.sum()
            mx_pre.append(float(w.max()))
            mx_post.append(float(E2._cap_weights(w, cap).max()))
        return max(mx_pre), max(mx_post)

    def run_eval(nm, W, exposure, max_weight=0.30, cost=V4.NET):
        out, m = L.run_bt(W, p, cost=cost, exposure=exposure, max_weight=max_weight, **BASE_CFG)
        r = V4.summarize(out["nav"], nm, m)
        ex_f = V4.extended_metrics(out["nav"], knav)
        ex_o = V4.extended_metrics(out["nav"], knav, start=V4.OOS_START)
        for kk, v in ex_f.items():
            r["full_" + kk] = v
        for kk, v in ex_o.items():
            r["oos_" + kk] = v
        return out, r

    # FastDD exposure
    idx_close = p["idx_k200"]["close"]
    dd = idx_close / idx_close.rolling(252, min_periods=150).max() - 1.0
    state = 0
    fd_map = {}
    for a, b in ctx["pairs"]:
        if b < pd.Timestamp(V4.BT_START):
            continue
        dv = dd.get(a, np.nan)
        if state == 0 and np.isfinite(dv) and dv <= -0.10:
            state = 1
        elif state == 1 and np.isfinite(dv) and dv >= -0.05:
            state = 0
        fd_map[b] = 0.5 if state == 1 else 1.0
    fd_e = pd.Series(fd_map)

    # CapRelax40 (strict cap로 미리 상한 적용; 게이트 미발동 40%, 발동 30%)
    cr_rows = {}
    for b, row in W_T.iterrows():
        w = row[row > 0].astype(float); w = w / w.sum()
        gate_active = float(ctx["light_e"].get(b, 1.0)) < 1.0
        cap = 0.30 if gate_active else 0.40
        cr_rows[b] = E2._cap_weights(w, cap)
    W_CR = pd.DataFrame.from_dict(cr_rows, orient="index").fillna(0.0)

    specs = [
        ("FINAL_cap30_fix", W_base, ctx["light_e"], 0.30),
        ("FINAL_cap25_fix", W_base, ctx["light_e"], 0.25),
        ("FINAL_cap20_fix", W_base, ctx["light_e"], 0.20),
        ("FINAL_cap35_fix", W_base, ctx["light_e"], 0.35),
        ("T_ON_cap30_fix", W_T, ctx["light_e"], 0.30),
        ("T_ON_cap25_fix", W_T, ctx["light_e"], 0.25),
        ("T_ON_cap20_fix", W_T, ctx["light_e"], 0.20),
        ("T_ON_cap35_fix", W_T, ctx["light_e"], 0.35),
        ("S_ON_cap30_fix", W_S, ctx["light_e"], 0.30),
        ("FastDD_fix", W_T, fd_e, 0.30),
        ("CapRelax40_fix", W_CR, ctx["light_e"], None),
    ]
    rows = []
    navs = {}
    caprows = []
    for nm, W, ex, cap in specs:
        out, r = run_eval(nm, W, ex, max_weight=cap)
        rows.append(r)
        navs[nm] = out["nav"]
        if cap is not None:
            mx_pre, mx_post = cap_check(W, cap)
            caprows.append({"strategy": nm, "cap": cap, "max_weight_pre_cap": mx_pre, "max_weight_after_fix": mx_post})
        print(nm, "full %.2f/%.3f/%.1f oos %.2f/%.3f/%.1f SortinoO %.2f CalmarO %.2f" % (
            r["cagr_full"] * 100, r["sharpe_full"], r["mdd_full"] * 100, r["oos_cagr"] * 100, r["oos_sharpe"], r["oos_mdd"] * 100,
            r["oos_sortino"], r["oos_calmar"]), flush=True)
    for nm in ["FINAL_cap30_fix", "T_ON_cap30_fix", "S_ON_cap30_fix", "FastDD_fix", "CapRelax40_fix"]:
        navs[nm].to_csv(RES / f"v4_r5_nav_{nm}.csv", header=["nav"])

    rows.append(krow)
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "v4_r5_audit_table.csv", index=False)
    pd.DataFrame(caprows).to_csv(RES / "v4_r5_cap_check.csv", index=False)
    pd.set_option("display.width", 400)
    cols = ["strategy", "cagr_full", "sharpe_full", "mdd_full", "oos_cagr", "oos_sharpe", "oos_mdd",
            "oos1624_cagr", "oos1624_sharpe", "oos2526_cagr", "oos2526_sharpe", "ann_turnover", "avg_eff_n", "avg_cash",
            "cost_paid_pct_yr", "oos_sortino", "oos_calmar", "oos_up_capture", "oos_down_capture", "full_sortino", "full_calmar"]
    print("\n=== R5 audit table ===")
    print(tab[[c for c in cols if c in tab.columns]].round(3).to_string(index=False))
    print("\n=== cap check ===")
    print(pd.DataFrame(caprows).round(4).to_string(index=False), flush=True)

    # ---------- 스트레스 (FINAL_fix, T_ON_fix) ----------
    def shift_series(s, n=1):
        out = []
        for d in s.index:
            pos = cal.get_loc(d)
            out.append(cal[pos + n] if pos + n < len(cal) else pd.NaT)
        return pd.Series(s.values, index=pd.DatetimeIndex(out)).dropna()

    def shift_w(W, n=1):
        W2 = W.copy(); W2.index = V4.shift_exec(ctx, W.index, n)
        return W2[~W2.index.isna()]

    srows = []
    for nm, W in [("FINAL_cap30_fix", W_base), ("T_ON_cap30_fix", W_T)]:
        Wd = shift_w(W, 1)
        ed = shift_series(ctx["light_e"], 1); ed = ed[~ed.index.duplicated()]
        for tag, Wx, exx, cost in [("delay1_slip03", Wd, ed, V4.SLIP03), ("slip03", W, ctx["light_e"], V4.SLIP03),
                                    ("slip2x", W, ctx["light_e"], V4.SLIP2)]:
            out, r = run_eval(f"{nm}__{tag}", Wx, exx, max_weight=0.30, cost=cost)
            srows.append(r)
            print("stress", nm, tag, "full %.2f/%.3f/%.1f OOS %.2f/%.3f/%.1f" % (
                r["cagr_full"] * 100, r["sharpe_full"], r["mdd_full"] * 100, r["oos_cagr"] * 100, r["oos_sharpe"], r["oos_mdd"] * 100), flush=True)
    pd.DataFrame(srows).to_csv(RES / "v4_r5_stress.csv", index=False)

    # ---------- 부트스트랩 ----------
    def boot_pair(nav, bench, n_boot=2000, block=12, seed=12345, start=None):
        ra = V4.V3.monthly_ret(nav).dropna(); rb = V4.V3.monthly_ret(bench).dropna()
        idx = ra.index.intersection(rb.index)
        if start is not None:
            idx = idx[idx >= pd.Timestamp(start)]
        a, b = ra.loc[idx].to_numpy(), rb.loc[idx].to_numpy()
        n = len(a); rng = np.random.default_rng(seed); nb = int(np.ceil(n / block))
        alphas, srs = np.empty(n_boot), np.empty(n_boot)
        for i in range(n_boot):
            st = rng.integers(0, n - block + 1, size=nb)
            seg = np.concatenate([np.arange(s, s + block) for s in st])[:n]
            aa, bb = a[seg], b[seg]
            alphas[i] = (aa - bb).mean() * 12.0
            srs[i] = aa.mean() / aa.std(ddof=1) * np.sqrt(12.0) - bb.mean() / bb.std(ddof=1) * np.sqrt(12.0)
        return {"alpha_ann": float((a - b).mean() * 12.0), "alpha_ci_lo": float(np.percentile(alphas, 2.5)),
                "alpha_ci_hi": float(np.percentile(alphas, 97.5)), "p_alpha_gt0": float((alphas > 0).mean()),
                "sharpe_obs": float(a.mean() / a.std(ddof=1) * np.sqrt(12.0)),
                "sharpe_diff_ci_lo": float(np.percentile(srs, 2.5)), "sharpe_diff_ci_hi": float(np.percentile(srs, 97.5)),
                "p_sharpe_diff_gt0": float((srs > 0).mean()), "n_months": n}

    bt = []
    for nm in ["FINAL_cap30_fix", "T_ON_cap30_fix"]:
        bt.append({"strategy": nm, "scope": "full", **boot_pair(navs[nm], knav)})
        bt.append({"strategy": nm, "scope": "oos", **boot_pair(navs[nm], knav, start=V4.OOS_START)})
    btd = pd.DataFrame(bt)
    btd.to_csv(RES / "v4_r5_bootstrap.csv", index=False)
    print("\n=== bootstrap ===")
    print(btd.round(3).to_string(index=False), flush=True)

    # ---------- Deflated Sharpe (N=82 그대로: R4 trial map) ----------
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
    for fn in ["v4_r1_table.csv", "v4_r3_gate_table.csv", "v4_r3_apply_table.csv", "v4_r4_robust_table.csv"]:
        d = pd.read_csv(RES / fn)
        for _, r in d.iterrows():
            if str(r["strategy"]) != "KOSPI200" and pd.notna(r.get("oos_sharpe")):
                trial["v4:" + str(r["strategy"])] = float(r["oos_sharpe"])
    trial_sr = np.array(list(trial.values())); N = len(trial_sr)
    gamma_em = 0.5772156649

    def dsr(sr_m, N_, trial_sr_ann, T, skew_, kurt_):
        var_sr = np.var(trial_sr_ann / np.sqrt(12), ddof=1)
        sr0 = np.sqrt(var_sr) * ((1 - gamma_em) * norm.ppf(1 - 1 / N_) + gamma_em * norm.ppf(1 - 1 / (N_ * np.e)))
        z = (sr_m - sr0) * np.sqrt(T - 1) / np.sqrt(1 - skew_ * sr_m + (kurt_ - 1) / 4 * sr_m ** 2)
        return {"T": T, "N_trials": N_, "sr0_ann": float(sr0 * np.sqrt(12)), "sr_obs_ann": float(sr_m * np.sqrt(12)),
                "dsr_prob": float(norm.cdf(z)), "z": float(z)}

    dout = []
    for nm in ["FINAL_cap30_fix", "T_ON_cap30_fix"]:
        rs_m = V4.V3.monthly_ret(navs[nm])
        for scope in ["oos", "full"]:
            r_ = rs_m.loc[V4.OOS_START:].to_numpy() if scope == "oos" else rs_m.to_numpy()
            sr_m = r_.mean() / r_.std(ddof=1)
            sk = float(pd.Series(r_).skew()); ku = float(pd.Series(r_).kurt() + 3.0)
            dout.append({"strategy": nm, "scope": scope, **dsr(sr_m, N, trial_sr, len(r_), sk, ku)})
    pd.DataFrame(dout).to_csv(RES / "v4_r5_deflated_sharpe.csv", index=False)
    print("\n=== DSR ===")
    print(pd.DataFrame(dout).round(4).to_string(index=False), flush=True)

    # ---------- 최신 목표비중 (2026-09-30 신호, strict30) ----------
    a = pd.Timestamp("2026-09-30")
    sel = V4.select_final(ctx, a, screen="ridge")
    z = L.factor_z(f, a, sel.index.tolist())
    w = sel * np.exp(0.5 * z.reindex(sel.index).fillna(0.0)); w = w / w.sum()
    w = E2._cap_weights(w, 0.30)
    e = float(ctx["light_e"].loc[ctx["light_e"].index[ctx["light_e"].index >= pd.Timestamp("2026-09-30")][0]]) if True else 1.0
    meta = pd.read_csv(ROOT / "data" / "panel_meta.csv", dtype={"Unnamed: 0": str}).set_index("Unnamed: 0")["name"]
    tw = pd.DataFrame({"code": w.index, "name": [meta.get(c, c) for c in w.index], "weight_pct": (w.values * 100).round(2)}).sort_values("weight_pct", ascending=False)
    tw["signal_date"] = "2026-09-30"; tw["max_weight_check"] = tw["weight_pct"].max()
    tw.to_csv(RES / "v4_r5_target_weights_2026-09-30.csv", index=False)
    print("\n=== latest target weights (2026-09-30, strict30) max %.2f%% ===" % tw["weight_pct"].max())
    print(tw.head(10).to_string(index=False))
    print("\nDONE R5", flush=True)


if __name__ == "__main__":
    main()
