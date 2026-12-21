"""v4 R4: T_ON 강건성(이웃·부트스트랩·유동성·Deflated Sharpe) + 비대칭 변형(FastDD, CapRelax).

사전등록: results/v4_r4_preregistration.md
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

    # ---------- ON 창별 일별 행렬 ----------
    log_open = np.log(p["open_ff"].where(p["open_ff"] > 0))
    log_close = np.log(close.where(close > 0))
    on_ret = (log_open - log_close.shift(1)).astype(np.float32)
    on_mats = {w: on_ret.rolling(w, min_periods=int(w * 0.8)).sum().astype(np.float32) for w in [63, 126, 189, 252]}

    def build_W(window=126, lam=0.5):
        rows = {}
        on = on_mats[window]
        for a, b in ctx["q_pairs"]:
            sel = V4.select_final(ctx, a, screen="ridge")
            if sel is None or len(sel) < 25:
                continue
            z3 = L.factor_z(f, a, sel.index.tolist())
            zs = -L.rank_z(on.loc[a, sel.index.tolist()].astype(float))
            parts = pd.concat([z3.rename("a"), zs.rename("b")], axis=1)
            z4 = parts.mean(axis=1)
            z4[parts.notna().sum(axis=1) < 2] = np.nan
            w = sel * np.exp(lam * z4.reindex(sel.index).fillna(0.0))
            rows[b] = w / w.sum()
        return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)

    W_T = build_W(126, 0.5)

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

    # ---------- 1) T_ON 강건성 이웃 ----------
    rows = []
    specs = [("T_ON", 126, 0.5, 0.30)]
    for w in [63, 189, 252]:
        specs.append((f"T_ON_w{w}", w, 0.5, 0.30))
    for lam in [0.4, 0.6]:
        specs.append((f"T_ON_lam{int(lam*10)}", 126, lam, 0.30))
    for cap in [0.20, 0.25, 0.35]:
        specs.append((f"T_ON_cap{int(cap*100)}", 126, 0.5, cap))

    nav_T = None
    for nm, w, lam, cap in specs:
        W = W_T if (w == 126 and lam == 0.5 and cap == 0.30) else build_W(w, lam)
        out, r = run_eval(nm, W, ctx["light_e"], max_weight=cap)
        rows.append(r)
        if nm == "T_ON":
            nav_T = out["nav"]
            nav_T.to_csv(RES / "v4_r4_nav_T_ON.csv", header=["nav"])
        print(nm, "full %.2f/%.3f/%.1f oos %.2f/%.3f/%.1f" % (r["cagr_full"] * 100, r["sharpe_full"], r["mdd_full"] * 100,
                                                            r["oos_cagr"] * 100, r["oos_sharpe"], r["oos_mdd"] * 100), flush=True)
    tab = pd.DataFrame(rows)
    ver = []
    for _, r in tab.iterrows():
        v = V4.verdict_row(r, krow)
        v["oos_sharpe_ge_0.55"] = bool(r["oos_sharpe"] >= 0.55)
        ver.append(v)
    tab.to_csv(RES / "v4_r4_robust_table.csv", index=False)
    pd.DataFrame(ver).to_csv(RES / "v4_r4_robust_verdict.csv", index=False)
    print("\n=== robust verdict ===")
    print(pd.DataFrame(ver).to_string(index=False))

    # ---------- 부트스트랩 (T_ON vs KOSPI200) ----------
    def boot_pair(nav, bench, n_boot=2000, block=12, seed=12345, start=None):
        ra = V4.V3.monthly_ret(nav).dropna()
        rb = V4.V3.monthly_ret(bench).dropna()
        idx = ra.index.intersection(rb.index)
        if start is not None:
            idx = idx[idx >= pd.Timestamp(start)]
        a, b = ra.loc[idx].to_numpy(), rb.loc[idx].to_numpy()
        n = len(a)
        rng = np.random.default_rng(seed)
        nb = int(np.ceil(n / block))
        alphas, srs, srd = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
        for i in range(n_boot):
            st = rng.integers(0, n - block + 1, size=nb)
            seg = np.concatenate([np.arange(s, s + block) for s in st])[:n]
            aa, bb = a[seg], b[seg]
            alphas[i] = (aa - bb).mean() * 12.0
            srs[i] = aa.mean() / aa.std(ddof=1) * np.sqrt(12.0) - bb.mean() / bb.std(ddof=1) * np.sqrt(12.0)
            srd[i] = aa.mean() / aa.std(ddof=1) * np.sqrt(12.0)
        return {"alpha_ann": float((a - b).mean() * 12.0), "alpha_ci_lo": float(np.percentile(alphas, 2.5)),
                "alpha_ci_hi": float(np.percentile(alphas, 97.5)), "p_alpha_gt0": float((alphas > 0).mean()),
                "sharpe_obs": float(a.mean() / a.std(ddof=1) * np.sqrt(12.0)),
                "sharpe_diff_ci_lo": float(np.percentile(srs, 2.5)), "sharpe_diff_ci_hi": float(np.percentile(srs, 97.5)),
                "p_sharpe_diff_gt0": float((srs > 0).mean()), "n_months": n}

    bt = [{"strategy": "T_ON", "scope": "full", **boot_pair(nav_T, knav)},
          {"strategy": "T_ON", "scope": "oos", **boot_pair(nav_T, knav, start=V4.OOS_START)}]
    btd = pd.DataFrame(bt)
    btd.to_csv(RES / "v4_r4_bootstrap.csv", index=False)
    print("\n=== bootstrap T_ON ===")
    print(btd.round(3).to_string(index=False), flush=True)

    # ---------- 유동성/용량 ----------
    to20 = ctx["to20"]
    lq = []
    for a, b in ctx["q_pairs"]:
        if b not in W_T.index:
            continue
        if a.year < 2016:
            continue
        w = W_T.loc[b]
        w = w[w > 0]
        w = E2._cap_weights(w, 0.30)
        adv = to20.loc[a, w.index].astype(float)
        for size_eok in [10, 100, 1000]:
            pos = w * size_eok * 1e8
            pct = pos / adv * 100.0
            lq.append({"sd": a.strftime("%Y-%m"), "size_eok": size_eok, "max_pos_pct_adv": float(pct.max()),
                       "adv_weighted_median_eok": float(np.average(adv, weights=w) / 1e8), "name_max": str(w.idxmax())})
    lqd = pd.DataFrame(lq)
    lqd.to_csv(RES / "v4_r4_liquidity.csv", index=False)
    lqs = lqd.groupby("size_eok").agg(adv_weighted_median_eok=("adv_weighted_median_eok", "median"),
                                       max_pos_pct_adv_median=("max_pos_pct_adv", "median"),
                                       max_pos_pct_adv_p95=("max_pos_pct_adv", lambda x: np.percentile(x, 95)),
                                       max_pos_pct_adv_max=("max_pos_pct_adv", "max")).reset_index()
    lqs.to_csv(RES / "v4_r4_liquidity_summary.csv", index=False)
    print("\n=== liquidity ===")
    print(lqs.round(3).to_string(index=False), flush=True)

    # ---------- Deflated Sharpe (v3 고유 67 + v4 신규) ----------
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
    v3_n = len([k_ for k_ in trial if k_.startswith("v3:")])
    for fn, keep in [("v4_r1_table.csv", None), ("v4_r3_gate_table.csv", None), ("v4_r3_apply_table.csv", None), ("v4_r4_robust_table.csv", None)]:
        d = pd.read_csv(RES / fn)
        for _, r in d.iterrows():
            if str(r["strategy"]) != "KOSPI200" and pd.notna(r.get("oos_sharpe")):
                trial["v4:" + str(r["strategy"])] = float(r["oos_sharpe"])
    trial_sr = np.array(list(trial.values()))
    N = len(trial_sr)
    rs_m = V4.V3.monthly_ret(nav_T)
    OOS_sr = rs_m.loc[V4.OOS_START:].to_numpy()
    SR_M_FULL = rs_m.to_numpy().mean() / rs_m.to_numpy().std(ddof=1)
    SR_M = OOS_sr.mean() / OOS_sr.std(ddof=1)
    gamma_em = 0.5772156649
    skew_o = float(pd.Series(OOS_sr).skew()); kurt_o = float(pd.Series(OOS_sr).kurt() + 3.0)
    skew_f = float(pd.Series(rs_m.to_numpy()).skew()); kurt_f = float(pd.Series(rs_m.to_numpy()).kurt() + 3.0)

    def dsr(sr_m, N_, trial_sr_ann, T, skew_, kurt_):
        var_sr = np.var(trial_sr_ann / np.sqrt(12), ddof=1)
        sr0 = np.sqrt(var_sr) * ((1 - gamma_em) * norm.ppf(1 - 1 / N_) + gamma_em * norm.ppf(1 - 1 / (N_ * np.e)))
        z = (sr_m - sr0) * np.sqrt(T - 1) / np.sqrt(1 - skew_ * sr_m + (kurt_ - 1) / 4 * sr_m ** 2)
        return {"T": T, "N_trials": N_, "v3_trials": v3_n, "sr0_ann": float(sr0 * np.sqrt(12)), "sr_obs_ann": float(sr_m * np.sqrt(12)),
                "dsr_prob": float(norm.cdf(z)), "z": float(z)}

    dsr_o = dsr(SR_M, N, trial_sr, len(OOS_sr), skew_o, kurt_o)
    dsr_f = dsr(SR_M_FULL, N, trial_sr, len(rs_m), skew_f, kurt_f)
    pd.DataFrame([{"scope": "oos", **dsr_o}, {"scope": "full", **dsr_f}]).to_csv(RES / "v4_r4_deflated_sharpe.csv", index=False)
    print("\n=== Deflated Sharpe T_ON ===")
    print(json.dumps({"oos": dsr_o, "full": dsr_f}, indent=1), flush=True)

    # ---------- 2) FastDD ----------
    idx_close = p["idx_k200"]["close"]
    rollmax = idx_close.rolling(252, min_periods=150).max()
    dd = idx_close / rollmax - 1.0
    state = 0
    switches = 0
    fd_map = {}
    active_months = 0
    for a, b in ctx["pairs"]:
        if b < pd.Timestamp(V4.BT_START):
            continue
        dval = dd.get(a, np.nan)
        if state == 0 and np.isfinite(dval) and dval <= -0.10:
            state = 1; switches += 1
        elif state == 1 and np.isfinite(dval) and dval >= -0.05:
            state = 0; switches += 1
        fd_map[b] = 0.5 if state == 1 else 1.0
        active_months += (1 if state == 1 else 0)
    fd_e = pd.Series(fd_map)
    print("\nFastDD: active months", active_months, "/", len(fd_e), "switches", switches, flush=True)
    fd_e.to_csv(RES / "v4_r4_fastdd_exposure.csv", header=["e"])
    out_fd, r_fd = run_eval("FastDD", W_T, fd_e, max_weight=0.30)
    out_fd["nav"].to_csv(RES / "v4_r4_nav_FastDD.csv", header=["nav"])

    # ---------- 3) CapRelax ----------
    gate_at = ctx["light_e"]
    rows_cr = {}
    bind_share = 0
    n_rebal = 0
    max_w_list, effn_list, sam_max = [], [], []
    for b, row in W_T.iterrows():
        w = row[row > 0].astype(float)
        w = w / w.sum()
        gate_active = float(gate_at.get(b, 1.0)) < 1.0
        cap = 0.30 if gate_active else 0.40
        over = float(w.max()) > cap + 1e-12
        bind_share += int(over); n_rebal += 1
        w2 = E2._cap_weights(w, cap) if over else w
        rows_cr[b] = w2
        max_w_list.append(float(w2.max())); effn_list.append(1.0 / float((w2 ** 2).sum()))
        sam_max.append(float(w2.get("005930", 0.0)))
    W_CR = pd.DataFrame.from_dict(rows_cr, orient="index").fillna(0.0)
    out_cr, r_cr = run_eval("CapRelax40", W_CR, gate_at, max_weight=None)
    out_cr["nav"].to_csv(RES / "v4_r4_nav_CapRelax40.csv", header=["nav"])
    conc = {"rebalances": n_rebal, "cap40_binding_share": bind_share / max(n_rebal, 1),
            "max_single_weight_mean": float(np.mean(max_w_list)), "max_single_weight_max": float(np.max(max_w_list)),
            "avg_eff_n_caprelax": float(np.mean(effn_list)), "samsung_max_weight": float(np.max(sam_max)),
            "samsung_mean_weight": float(np.mean(sam_max))}
    # T_ON base concentration (cap30)
    t_max, t_eff, t_sam = [], [], []
    for b, row in W_T.iterrows():
        w = row[row > 0].astype(float); w = w / w.sum(); w = E2._cap_weights(w, 0.30)
        t_max.append(float(w.max())); t_eff.append(1.0 / float((w ** 2).sum())); t_sam.append(float(w.get("005930", 0.0)))
    conc_base = {"rebalances": len(t_max), "cap40_binding_share": np.nan,
                 "max_single_weight_mean": float(np.mean(t_max)), "max_single_weight_max": float(np.max(t_max)),
                 "avg_eff_n_caprelax": float(np.mean(t_eff)), "samsung_max_weight": float(np.max(t_sam)),
                 "samsung_mean_weight": float(np.mean(t_sam))}
    pd.DataFrame([{"strategy": "T_ON_cap30", **conc_base}, {"strategy": "CapRelax40", **conc}]).to_csv(RES / "v4_r4_concentration.csv", index=False)
    print("\n=== concentration ===")
    print(pd.DataFrame([{"strategy": "T_ON_cap30", **conc_base}, {"strategy": "CapRelax40", **conc}]).round(3).to_string(index=False))

    # ---------- 비대칭 변형 표 ----------
    asym = pd.DataFrame([tab[tab["strategy"] == "T_ON"].iloc[0], pd.Series(r_fd), pd.Series(r_cr)])
    asym.to_csv(RES / "v4_r4_asym_table.csv", index=False)
    pd.set_option("display.width", 400)
    print("\n=== asym table ===")
    cols = ["strategy", "cagr_full", "sharpe_full", "mdd_full", "oos_cagr", "oos_sharpe", "oos_mdd", "oos1624_cagr", "oos1624_sharpe",
            "oos2526_cagr", "oos2526_sharpe", "ann_turnover", "avg_eff_n", "avg_cash", "oos_sortino", "oos_calmar", "oos_up_capture", "oos_down_capture", "full_sortino", "full_calmar"]
    print(asym[[c for c in cols if c in asym.columns]].round(3).to_string(index=False))
    print("\nDONE R4", flush=True)


if __name__ == "__main__":
    main()
