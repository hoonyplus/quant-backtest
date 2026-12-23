"""v5 실험 — OpenDART 재무·공시 피처 ablation (사전등록: results/v5_preregistration.md).

- 기준선: FINAL_cap30_fix 재현(2026-12-22 v4 R5 수치와 일치 확인).
- 변형 6개: Q_tilt, Q_screen20, G_tilt, V_tilt, D_excl180, D_pen180.
- 동일 조건: strict cap 30%, REG_G 노출, 비용 NET(수수료 0.015%+슬리피지 0.1%+거래세), 밴드/partial/min_trade 동일.
- 판정: OOS Sharpe ≥ 기준선+0.02(0.662), OOS CAGR/MDD 유지, 2016~2024·스트레스·부트스트랩·2020~2026 홀드아웃.

산출: results/v5_ablation_table.csv, v5_bootstrap.csv, v5_stress.csv, v5_verdict.csv,
      v5_nav_{name}.csv, v5_baseline_repro.json, v5_holdout.csv, v5_dsr.csv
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
OD = ROOT / "data" / "opendart"
BASE_CFG = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, min_trade=0.05)
HOLDOUT_START = "2020-01-31"


def fund_panels():
    fund = pd.read_parquet(OD / "fund_pit.parquet")
    discl = pd.read_parquet(OD / "discl_pit.parquet")
    fund["sd"] = pd.to_datetime(fund["sd"])
    discl["sd"] = pd.to_datetime(discl["sd"])
    fund = fund.set_index(["sd", "code"])
    discl = discl.set_index(["sd", "code"])
    return fund, discl


def fund_z_at(fund, f, a):
    """신호일 a의 유니버스(in_universe) 단면 순위 z 합성 Q/G/V (사전등록 정의)."""
    uni = L.universe_at(f, a)
    if len(uni) < 30 or a not in fund.index.get_level_values(0):
        return pd.DataFrame(columns=["zQ", "zG", "zV"])
    try:
        sub = fund.xs(a, level="sd").reindex(uni)
    except KeyError:
        return pd.DataFrame(columns=["zQ", "zG", "zV"])
    out = pd.DataFrame(index=uni)
    rz = lambda s, sign=1: L.rank_z(s.astype(float) * sign, clip=2.5)
    zq = pd.concat([rz(sub["roe"]), rz(sub["opm"]), rz(sub["debt_ratio"], -1)], axis=1)
    zg = pd.concat([rz(sub["rev_yoy"]), rz(sub["op_yoy"])], axis=1)
    zv = pd.concat([rz(sub["ep"]), rz(sub["bp"])], axis=1)
    out["zQ"] = zq.mean(axis=1, skipna=True)  # 모두 NaN이면 NaN
    out["zG"] = zg.mean(axis=1, skipna=True)
    out["zV"] = zv.mean(axis=1, skipna=True)
    out["has_fund"] = sub[["roe", "opm", "debt_ratio"]].notna().any(axis=1).values
    return out


def combine_tilt(z3, zf, lam=0.5):
    """z4 = mean(z3, zf) — zf 결측 종목은 z3 그대로. 반환: z3 인덱스에 맞춘 z4."""
    zf = zf.reindex(z3.index)
    z4 = pd.concat([z3.rename("a"), zf.rename("b")], axis=1).mean(axis=1, skipna=True)
    z4[zf.isna()] = z3[zf.isna()]
    return z4


def build_variant_weights(ctx, fund, discl, kind, diag):
    f, p = ctx["f"], ctx["p"]
    rows = {}
    for a, b in ctx["q_pairs"]:
        sel = V4.select_final(ctx, a, screen="ridge")
        if sel is None or len(sel) < 25:
            continue
        z3 = L.factor_z(f, a, sel.index.tolist())
        if z3.notna().sum() < 20:
            continue
        zs = fund_z_at(fund, f, a)
        zq = zs["zQ"].reindex(sel.index) if len(zs) else pd.Series(index=sel.index, dtype=float)
        zg = zs["zG"].reindex(sel.index) if len(zs) else pd.Series(index=sel.index, dtype=float)
        zv = zs["zV"].reindex(sel.index) if len(zs) else pd.Series(index=sel.index, dtype=float)
        try:
            dl = discl.xs(a, level="sd").reindex(sel.index)
        except KeyError:
            dl = pd.DataFrame(index=sel.index)
        dil = dl["dil_180"].fillna(0).astype(float) if "dil_180" in dl.columns else pd.Series(0.0, index=sel.index)
        diag.append({"sd": a, "n_sel": len(sel), "cov_Q": float(zq.notna().mean()), "cov_G": float(zg.notna().mean()),
                     "cov_V": float(zv.notna().mean()), "n_dil": int((dil > 0).sum())})
        if kind == "BASE":
            w = sel * np.exp(0.5 * z3.reindex(sel.index).fillna(0.0))
            rows[b] = w / w.sum()
        elif kind == "Q_tilt":
            z4 = combine_tilt(z3, zq)
            w = sel * np.exp(0.5 * z4.reindex(sel.index).fillna(0.0))
            rows[b] = w / w.sum()
        elif kind == "G_tilt":
            z4 = combine_tilt(z3, zg)
            w = sel * np.exp(0.5 * z4.reindex(sel.index).fillna(0.0))
            rows[b] = w / w.sum()
        elif kind == "V_tilt":
            z4 = combine_tilt(z3, zv)
            w = sel * np.exp(0.5 * z4.reindex(sel.index).fillna(0.0))
            rows[b] = w / w.sum()
        elif kind == "Q_screen20":
            avail = zq.dropna()
            if len(avail) >= 25:
                n_drop = max(1, int(round(0.2 * len(avail))))
                drop = avail.nsmallest(n_drop).index
                sel2 = sel.drop(drop)
            else:
                sel2 = sel
            if len(sel2) >= 25:
                z3b = L.factor_z(f, a, sel2.index.tolist())
                w = sel2 * np.exp(0.5 * z3b.reindex(sel2.index).fillna(0.0))
                rows[b] = w / w.sum()
            else:
                w = sel * np.exp(0.5 * z3.reindex(sel.index).fillna(0.0))
                rows[b] = w / w.sum()
        elif kind == "D_excl180":
            sel2 = sel[dil.reindex(sel.index).fillna(0).values == 0]
            if len(sel2) >= 25:
                z3b = L.factor_z(f, a, sel2.index.tolist())
                w = sel2 * np.exp(0.5 * z3b.reindex(sel2.index).fillna(0.0))
                rows[b] = w / w.sum()
            else:
                w = sel * np.exp(0.5 * z3.reindex(sel.index).fillna(0.0))
                rows[b] = w / w.sum()
        elif kind == "D_pen180":
            pen = np.where(dil.reindex(sel.index).fillna(0).values > 0, 0.5, 1.0)
            w = sel * np.exp(0.5 * z3.reindex(sel.index).fillna(0.0)) * pen
            rows[b] = w / w.sum()
        else:
            raise ValueError(kind)
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def top2_conc(W, cap=0.30):
    t2 = []
    for _, row in W.iterrows():
        w = row[row > 0].astype(float)
        w = w / w.sum()
        w = E2._cap_weights(w, cap)
        t2.append(float(w.nlargest(2).sum()))
    return (float(np.mean(t2)), float(np.max(t2))) if t2 else (np.nan, np.nan)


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


def main():
    ctx = V4.make_ctx()
    p, f, close, cal = ctx["p"], ctx["f"], ctx["close"], ctx["cal"]
    fund, discl = fund_panels()
    knav = L.idx_nav(p, "idx_k200")
    rk = metrics_v1(knav)
    ro = V4.V3.oos_monthly(knav)
    ko = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS25_END], "KOSPI200")
    k24 = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS16_24_END], "K")
    k26 = V4.V3.monthly_metrics(ro.loc["2025-01-31":V4.OOS25_END], "K")
    kh_ = V4.V3.monthly_metrics(ro.loc[HOLDOUT_START:V4.OOS25_END], "K")
    krow = {"strategy": "KOSPI200", "cagr_full": rk["cagr"], "sharpe_full": rk["sharpe"], "mdd_full": rk["mdd"],
            "oos_cagr": ko["cagr"], "oos_sharpe": ko["sharpe"], "oos_mdd": ko["mdd"],
            "oos1624_cagr": k24["cagr"], "oos1624_sharpe": k24["sharpe"],
            "oos2526_cagr": k26["cagr"], "oos2526_sharpe": k26["sharpe"],
            "hold_cagr": kh_["cagr"], "hold_sharpe": kh_["sharpe"], "hold_mdd": kh_["mdd"]}
    exf = V4.extended_metrics(knav, knav)
    exo = V4.extended_metrics(knav, knav, start=V4.OOS_START)
    for kk, v in exf.items():
        krow["full_" + kk] = v
    for kk, v in exo.items():
        krow["oos_" + kk] = v

    diag = []
    kinds = ["BASE", "Q_tilt", "Q_screen20", "G_tilt", "V_tilt", "D_excl180", "D_pen180"]
    Ws = {k: build_variant_weights(ctx, fund, discl, k, diag) for k in kinds}
    dg = pd.DataFrame(diag)
    dg.to_csv(RES / "v5_weight_coverage.csv", index=False)

    def run_eval(nm, W, exposure, max_weight=0.30, cost=V4.NET):
        out, m = L.run_bt(W, p, cost=cost, exposure=exposure, max_weight=max_weight, **BASE_CFG)
        r = V4.summarize(out["nav"], nm, m)
        ex_f = V4.extended_metrics(out["nav"], knav)
        ex_o = V4.extended_metrics(out["nav"], knav, start=V4.OOS_START)
        for kk, v in ex_f.items():
            r["full_" + kk] = v
        for kk, v in ex_o.items():
            r["oos_" + kk] = v
        # 2020~2026 홀드아웃
        rmo = V4.V3.oos_monthly(out["nav"]).loc[HOLDOUT_START:V4.OOS25_END]
        hm = V4.V3.monthly_metrics(rmo, nm)
        r["hold_cagr"], r["hold_sharpe"], r["hold_mdd"] = hm.get("cagr"), hm.get("sharpe"), hm.get("mdd")
        return out, r, m

    rows, navs, mets = [], {}, {}
    for k in kinds:
        nm = "FINAL_cap30_fix" if k == "BASE" else f"V5_{k}"
        out, r, m = run_eval(nm, Ws[k], ctx["light_e"])
        navs[nm] = out["nav"]
        mets[nm] = m
        t2m, t2x = top2_conc(Ws[k])
        r["top2_mean"], r["top2_max"] = t2m, t2x
        # 보유종목 중 펀더멘털 커버리지(신호 시점)
        rows.append(r)
        print(nm, "full %.2f/%.3f/%.1f | OOS %.2f/%.3f/%.1f | Sortino %.2f | hold %.2f/%.3f" % (
            r["cagr_full"] * 100, r["sharpe_full"], r["mdd_full"] * 100, r["oos_cagr"] * 100, r["oos_sharpe"],
            r["oos_mdd"] * 100, r["oos_sortino"], r["hold_cagr"] * 100, r["hold_sharpe"]), flush=True)
    rows.append(krow)
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "v5_ablation_table.csv", index=False)

    # 기준선 재현 확인
    base = tab[tab["strategy"] == "FINAL_cap30_fix"].iloc[0]
    repro = {"cagr_full": float(base["cagr_full"]), "sharpe_full": float(base["sharpe_full"]),
             "mdd_full": float(base["mdd_full"]), "oos_cagr": float(base["oos_cagr"]),
             "oos_sharpe": float(base["oos_sharpe"]), "oos_mdd": float(base["oos_mdd"]),
             "expected": {"cagr_full": 0.0888, "sharpe_full": 0.526, "mdd_full": -0.3817,
                          "oos_cagr": 0.1403, "oos_sharpe": 0.642, "oos_mdd": -0.2875},
             "saved_nav_max_abs_diff": None}
    old = pd.read_csv(RES / "v4_r5_nav_FINAL_cap30_fix.csv", index_col=0, parse_dates=True).iloc[:, 0]
    repro["saved_nav_max_abs_diff"] = float((navs["FINAL_cap30_fix"] - old.reindex(navs["FINAL_cap30_fix"].index)).abs().max())
    (RES / "v5_baseline_repro.json").write_text(json.dumps(repro, ensure_ascii=False, indent=2))

    for nm, nav in navs.items():
        nav.to_csv(RES / f"v5_nav_{nm}.csv", header=["nav"])

    # ---------- 부트스트랩 (OOS) ----------
    bt = []
    for nm, nav in navs.items():
        bt.append({"strategy": nm, "scope": "oos", **boot_pair(nav, knav, start=V4.OOS_START)})
        bt.append({"strategy": nm, "scope": "hold2020", **boot_pair(nav, knav, start=HOLDOUT_START)})
    btd = pd.DataFrame(bt)
    btd.to_csv(RES / "v5_bootstrap.csv", index=False)
    print("\n=== bootstrap ===")
    print(btd.round(3).to_string(index=False), flush=True)

    # ---------- 스트레스: 지연 1일 + 슬리피지 0.3% ----------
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
    for k in kinds:
        nm = "FINAL_cap30_fix" if k == "BASE" else f"V5_{k}"
        out, r, m_ = run_eval(f"{nm}__delay1_slip03", shift_w(Ws[k], 1), ed, cost=V4.SLIP03)
        srows.append(r)
        print("stress", nm, "full %.2f/%.3f/%.1f OOS %.2f/%.3f/%.1f" % (
            r["cagr_full"] * 100, r["sharpe_full"], r["mdd_full"] * 100, r["oos_cagr"] * 100,
            r["oos_sharpe"], r["oos_mdd"] * 100), flush=True)
    pd.DataFrame(srows).to_csv(RES / "v5_stress.csv", index=False)

    # ---------- 판정 ----------
    k = {"cagr_full": float(krow["cagr_full"]), "sharpe_full": float(krow["sharpe_full"]), "mdd_full": float(krow["mdd_full"]),
         "oos_cagr": float(krow["oos_cagr"]), "oos_sharpe": float(krow["oos_sharpe"]), "oos_mdd": float(krow["oos_mdd"]),
         "oos1624_cagr": float(krow["oos1624_cagr"]), "oos1624_sharpe": float(krow["oos1624_sharpe"])}
    base_row = tab[tab["strategy"] == "FINAL_cap30_fix"].iloc[0]
    stress = pd.DataFrame(srows)
    bt_oos = btd[btd["scope"] == "oos"].set_index("strategy")
    verdict = []
    for _, r in tab.iterrows():
        if r["strategy"] == "KOSPI200":
            continue
        nm = r["strategy"]
        if nm == "FINAL_cap30_fix":
            verdict.append({"strategy": nm, "is_baseline": True})
            continue
        v = V4.verdict_row(r, base_row)
        st = stress[stress["strategy"] == nm + "__delay1_slip03"].iloc[0]
        st_base = stress[stress["strategy"] == "FINAL_cap30_fix__delay1_slip03"].iloc[0]
        v.update({
            "strategy": nm,
            "oos_sharpe_gain": float(r["oos_sharpe"] - base_row["oos_sharpe"]),
            "rule1_sharpe_plus002": bool(r["oos_sharpe"] >= base_row["oos_sharpe"] + 0.02),
            "rule1_oos_cagr_ge": bool(r["oos_cagr"] >= base_row["oos_cagr"]),
            "rule1_oos_mdd_ok": bool(r["oos_mdd"] >= base_row["oos_mdd"] - 1e-9),
            "r2_1624_ge": bool(r["oos1624_sharpe"] >= base_row["oos1624_sharpe"] and r["oos1624_cagr"] >= base_row["oos1624_cagr"]),
            "r2_stress_ok": bool(st["oos_sharpe"] >= st_base["oos_sharpe"] + 0.02 and st["oos_cagr"] >= st_base["oos_cagr"] - 0.005 and st["oos_mdd"] >= st_base["oos_mdd"] - 0.02),
            "r2_boot_p_ge_base": bool(bt_oos.loc[nm, "p_alpha_gt0"] >= bt_oos.loc["FINAL_cap30_fix", "p_alpha_gt0"]),
            "r2_holdout_plus002": bool(r["hold_sharpe"] >= base_row["hold_sharpe"] + 0.02),
            "hold_sharpe_gain": float(r["hold_sharpe"] - base_row["hold_sharpe"]),
        })
        v["PROMOTE"] = bool(v["rule1_sharpe_plus002"] and v["rule1_oos_cagr_ge"] and v["rule1_oos_mdd_ok"] and
                            v["r2_1624_ge"] and v["r2_stress_ok"] and v["r2_boot_p_ge_base"] and v["r2_holdout_plus002"])
        verdict.append(v)
    vd = pd.DataFrame(verdict)
    vd.to_csv(RES / "v5_verdict.csv", index=False)

    # D_excl180 진단: 제외된 종목 빈도
    excl_rows = []
    for a, b in ctx["q_pairs"]:
        sel = V4.select_final(ctx, a, screen="ridge")
        if sel is None or len(sel) < 25:
            continue
        try:
            dl = discl.xs(a, level="sd").reindex(sel.index)
            ex = dl[dl["dil_180"].fillna(0) > 0]
            for code in ex.index:
                excl_rows.append({"sd": a, "code": code, "dil_180": int(ex.loc[code, "dil_180"])})
        except KeyError:
            pass
    exdf = pd.DataFrame(excl_rows)
    if len(exdf):
        meta = pd.read_csv(ROOT / "data" / "panel_meta.csv", dtype={"Unnamed: 0": str})
        nm_map = dict(zip(meta["Unnamed: 0"].str.zfill(6), meta["name"]))
        exdf["name"] = exdf["code"].map(nm_map)
        exdf.to_csv(RES / "v5_d_excl180_exclusions.csv", index=False)
        print("\nD_excl180 excluded stock-quarters:", len(exdf), "unique:", exdf["code"].nunique())
        print(exdf.groupby(["code", "name"]).size().sort_values(ascending=False).head(12).to_string())
    print("\n=== weight coverage per rebalance (mean) ===")
    print(dg[['n_sel', 'cov_Q', 'cov_G', 'cov_V', 'n_dil']].mean().round(3).to_dict())
    print("first 6 / last 4 rows:")
    print(pd.concat([dg.head(6), dg.tail(4)]).round(2).to_string(index=False))

    # ---------- Deflated Sharpe (N=106: v4 레지스트리 100 + v5 6변형) ----------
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
        if not fp.exists():
            continue
        d = pd.read_csv(fp)
        for _, r in d.iterrows():
            if str(r.get("strategy")) in ("KOSPI200", "nan") or pd.isna(r.get("oos_sharpe")):
                continue
            key = "v4:" + str(r["strategy"])
            if key not in trial:
                trial[key] = float(r["oos_sharpe"])
    for nm in [f"V5_{k}" for k in kinds[1:]]:
        row = tab[tab["strategy"] == nm].iloc[0]
        trial["v5:" + nm] = float(row["oos_sharpe"])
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
    for nm in ["FINAL_cap30_fix"] + [f"V5_{k}" for k in kinds[1:]]:
        rs = V4.V3.monthly_ret(navs[nm])
        for scope in ["oos", "full"]:
            r_ = rs.loc[V4.OOS_START:].to_numpy() if scope == "oos" else rs.to_numpy()
            sr_m = r_.mean() / r_.std(ddof=1)
            sk = float(pd.Series(r_).skew())
            ku = float(pd.Series(r_).kurt() + 3.0)
            dout.append({"strategy": nm, "scope": scope, **dsr(sr_m, N, trial_sr, len(r_), sk, ku)})
    pd.DataFrame(dout).to_csv(RES / "v5_dsr.csv", index=False)

    pd.set_option("display.width", 400)
    cols = ["strategy", "cagr_full", "sharpe_full", "mdd_full", "oos_cagr", "oos_sharpe", "oos_mdd",
            "oos1624_cagr", "oos1624_sharpe", "oos2526_cagr", "oos2526_sharpe", "hold_cagr", "hold_sharpe", "hold_mdd",
            "oos_sortino", "oos_calmar", "oos_up_capture", "oos_down_capture", "oos_skew_monthly",
            "ann_turnover", "avg_eff_n", "avg_cash", "cost_paid_pct_yr", "top2_mean", "top2_max"]
    show = tab[[c for c in cols if c in tab.columns]].copy()
    for c in ["cagr_full", "mdd_full", "oos_cagr", "oos_mdd", "oos1624_cagr", "oos2526_cagr", "hold_cagr", "hold_mdd",
              "oos_up_capture", "oos_down_capture", "cost_paid_pct_yr", "top2_mean", "top2_max"]:
        if c in show.columns:
            show[c] = (show[c].astype(float) * 100).round(2)
    for c in ["sharpe_full", "oos_sharpe", "oos1624_sharpe", "oos2526_sharpe", "hold_sharpe", "oos_sortino",
              "oos_calmar", "oos_skew_monthly", "ann_turnover", "avg_eff_n", "avg_cash"]:
        if c in show.columns:
            show[c] = show[c].astype(float).round(3)
    print("\n=== v5 ablation table ===")
    print(show.to_string(index=False))
    print("\n=== verdict ===")
    print(vd.to_string(index=False))
    print("\n=== DSR (N=%d) ===" % N)
    print(pd.DataFrame(dout).round(4).to_string(index=False))
    print("\n=== baseline repro ===")
    print(json.dumps(repro, ensure_ascii=False, indent=1))
    print("\nDONE v5", flush=True)


if __name__ == "__main__":
    main()
