"""v6 — 가치 스크린 재검증(축 A) + 좁은 희석 변형(축 C) + 커버리지 분리 진단.

사전등록: results/v6_preregistration.md §2~§3.
사전등록 변형(5): V_screen20_v6, V_screen30_v6 (v5 정의 그대로 재검증), Dn_excl180, Dn_pen180, V30_Dn_pen180.
진단(승격 대상 아님, 2): V_screen20_nofin, V_screen30_nofin — 금융업 48종목 EP/BP를 모든 연도에 결측 처리해
  가치 스크린 커버리지를 2016~2023 수준으로 고정한 재평가(2024년 점프의 커버리지 착시 분리).

산출:
- results/v6_screen_table.csv, v6_screen_stress.csv, v6_screen_bootstrap.csv,
  v6_screen_paired_bootstrap.csv, v6_screen_verdict.csv, v6_screen_yearly.csv
- results/v6_coverage_by_year.csv, v6_coverage_quarter.csv
- results/v6_2024_contrib.csv, v6_2024_screen_drops.csv
- results/v6_nav_{name}.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
import v4_lib as V4  # noqa: E402
import v6_lib as V6  # noqa: E402
import importlib.util  # noqa: E402

RES = ROOT / "results"
OD = ROOT / "data" / "opendart"
DATA = ROOT / "data"

FIN_CATS = {"증권", "은행", "손해보험", "생명보험", "카드", "기타금융", "창업투자"}

spec = importlib.util.spec_from_file_location("v5exp", ROOT / "scripts" / "66_v5_experiments.py")
v5e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v5e)


def load_fin_codes():
    ind = json.loads((DATA / "naver_industry.json").read_text())
    fin = sorted([c for c, v in ind.items() if v.get("industryName") in FIN_CATS])
    names = {c: v.get("itemName") for c, v in ind.items()}
    return fin, ind, names


def fund_z_at_masked(fund, f, a, fin_codes=None):
    """신호일 a 유니버스의 단면 순위 z 합성 Q/G/V. fin_codes가 있으면 그 종목의 ep/bp를 결측 처리."""
    uni = L.universe_at(f, a)
    if len(uni) < 30 or a not in fund.index.get_level_values(0):
        return pd.DataFrame(columns=["zQ", "zG", "zV"])
    try:
        sub = fund.xs(a, level="sd").reindex(uni).copy()
    except KeyError:
        return pd.DataFrame(columns=["zQ", "zG", "zV"])
    if fin_codes is not None:
        sub.loc[sub.index.isin(fin_codes), ["ep", "bp"]] = np.nan
    out = pd.DataFrame(index=uni)
    rz = lambda s, sign=1: L.rank_z(s.astype(float) * sign, clip=2.5)
    zq = pd.concat([rz(sub["roe"]), rz(sub["opm"]), rz(sub["debt_ratio"], -1)], axis=1)
    zg = pd.concat([rz(sub["rev_yoy"]), rz(sub["op_yoy"])], axis=1)
    zv = pd.concat([rz(sub["ep"]), rz(sub["bp"])], axis=1)
    out["zQ"] = zq.mean(axis=1, skipna=True)
    out["zG"] = zg.mean(axis=1, skipna=True)
    out["zV"] = zv.mean(axis=1, skipna=True)
    return out


def load_narrow():
    nar = pd.read_parquet(OD / "discl_narrow_pit.parquet")
    nar["sd"] = pd.to_datetime(nar["sd"])
    return nar.set_index(["sd", "code"])


def build_vscreen_weights(ctx, fund, pct, fin_codes=None, diag=None):
    """v5 V_screen과 같은 규칙: 선정 50 중 zV 가용 종목 하위 pct 제외 후 z3 가중."""
    f = ctx["f"]
    rows = {}
    for a, b in ctx["q_pairs"]:
        sel = V4.select_final(ctx, a, screen="ridge")
        if sel is None or len(sel) < 25:
            continue
        z3 = L.factor_z(f, a, sel.index.tolist())
        zs = fund_z_at_masked(fund, f, a, fin_codes)
        zv = zs["zV"].reindex(sel.index) if len(zs) else pd.Series(index=sel.index, dtype=float)
        avail = zv.dropna()
        if len(avail) >= 25:
            n_drop = max(1, int(round(pct * len(avail))))
            drop = avail.nsmallest(n_drop).index
            sel2 = sel.drop(drop)
        else:
            sel2 = sel
            drop = pd.Index([])
        if diag is not None and a.year >= 2016:
            diag.append({"sd": a, "n_sel": len(sel), "n_avail": int(len(avail)), "n_drop": int(len(drop)),
                         "dropped": ",".join(map(str, drop))})
        if len(sel2) >= 25:
            z3b = L.factor_z(f, a, sel2.index.tolist())
            w = sel2 * np.exp(0.5 * z3b.reindex(sel2.index).fillna(0.0))
            rows[b] = w / w.sum()
        else:
            w = sel * np.exp(0.5 * z3.reindex(sel.index).fillna(0.0))
            rows[b] = w / w.sum()
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def narrow_flags_at(nar, a, idx):
    try:
        g = nar.xs(a, level="sd").reindex(idx)
        return g["diln_180_flag"].fillna(0).astype(float)
    except KeyError:
        return pd.Series(0.0, index=idx)


def build_dn_weights(ctx, fund, nar, kind, diag=None):
    """축 C 변형: Dn_excl180 / Dn_pen180 / V30_Dn_pen180."""
    f = ctx["f"]
    rows = {}
    for a, b in ctx["q_pairs"]:
        sel = V4.select_final(ctx, a, screen="ridge")
        if sel is None or len(sel) < 25:
            continue
        z3 = L.factor_z(f, a, sel.index.tolist())
        if kind in ("V30_Dn_pen180", "Dn_excl180", "Dn_pen180") and kind.startswith("V30"):
            zs = fund_z_at_masked(fund, f, a, None)
            zv = zs["zV"].reindex(sel.index) if len(zs) else pd.Series(index=sel.index, dtype=float)
            avail = zv.dropna()
            if len(avail) >= 25:
                n_drop = max(1, int(round(0.30 * len(avail))))
                sel = sel.drop(avail.nsmallest(n_drop).index)
            if len(sel) < 25:
                sel = V4.select_final(ctx, a, screen="ridge")
                z3 = L.factor_z(f, a, sel.index.tolist())
        flag = narrow_flags_at(nar, a, sel.index)
        if diag is not None and a.year >= 2016:
            diag.append({"sd": a, "kind": kind, "n_sel": len(sel), "n_flagged": int((flag > 0).sum())})
        if kind == "Dn_excl180":
            sel2 = sel[flag.values == 0]
            if len(sel2) >= 25:
                z3b = L.factor_z(f, a, sel2.index.tolist())
                w = sel2 * np.exp(0.5 * z3b.reindex(sel2.index).fillna(0.0))
                rows[b] = w / w.sum()
            else:
                w = sel * np.exp(0.5 * z3.reindex(sel.index).fillna(0.0))
                rows[b] = w / w.sum()
        else:
            pen = np.where(flag.values > 0, 0.5, 1.0)
            if kind.startswith("V30"):
                z3b = L.factor_z(f, a, sel.index.tolist())
                w = sel * np.exp(0.5 * z3b.reindex(sel.index).fillna(0.0)) * pen
            else:
                w = sel * np.exp(0.5 * z3.reindex(sel.index).fillna(0.0)) * pen
            rows[b] = w / w.sum()
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def summarize_eval(ctx, nm, out, m, knav):
    r = V4.summarize(out["nav"], nm, m)
    for kk, v in V4.extended_metrics(out["nav"], knav).items():
        r["full_" + kk] = v
    for kk, v in V4.extended_metrics(out["nav"], knav, start=V4.OOS_START).items():
        r["oos_" + kk] = v
    hm = V4.V3.monthly_metrics(V4.V3.oos_monthly(out["nav"]).loc[V6.HOLDOUT_START:V4.OOS25_END], nm)
    r["hold_cagr"], r["hold_sharpe"], r["hold_mdd"] = hm.get("cagr"), hm.get("sharpe"), hm.get("mdd")
    r["n_trades"] = int(len(out["trades"])) if len(out["trades"]) else 0
    return r


def yearly_returns(nav):
    r = V4.V3.monthly_ret(nav)
    return (1 + r).groupby(r.index.year).prod() - 1


def daily_contrib(out, close, start, end):
    """일별 보유 주식의 수익 기여 근사: contrib_{i,t} = shares_{i,t-1}·(close_t − close_{t-1}) / nav_{t-1}."""
    tr = out["trades"]
    nav = out["nav"]
    cal = close.index
    codes = sorted(tr["code"].unique()) if len(tr) else []
    shares = pd.Series(0.0, index=codes, dtype=float)
    by_date = {d: g for d, g in tr.groupby("date")}
    dates = cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]
    prev = cal[cal < dates[0]]
    prev_pos = prev[-1] if len(prev) else None
    # 초기 보유: start 이전 모든 거래 반영
    for d in cal[cal < dates[0]]:
        if d in by_date:
            for _, r in by_date[d].iterrows():
                shares[r["code"]] += r["shares"] if r["side"] == "BUY" else -r["shares"]
    contrib = pd.Series(0.0, index=codes)
    held_days = pd.Series(0.0, index=codes)
    for i, d in enumerate(dates):
        # d 시가 거래 반영 후, d의 종가 수익은 d-1 종가→d 종가 기준(근사)
        pos_before = shares.copy()
        if d in by_date:
            for _, r in by_date[d].iterrows():
                shares[r["code"]] += r["shares"] if r["side"] == "BUY" else -r["shares"]
        # 전일 종가 대비 수익 기여(거래 전 보유 기준)
        pidx = cal.get_loc(d)
        if pidx > 0:
            dprev = cal[pidx - 1]
            if dprev in nav.index and np.isfinite(nav.loc[dprev]) and nav.loc[dprev] > 0:
                dc = close.loc[d] - close.loc[dprev]
                c_i = pos_before * dc.reindex(codes).fillna(0.0) / nav.loc[dprev]
                contrib += c_i
                held_days += (pos_before > 0).astype(float)
    return pd.DataFrame({"code": codes, "contrib": contrib.values, "days_held": held_days.values})


def main():
    ctx = V4.make_ctx()
    p, f, close, cal = ctx["p"], ctx["f"], ctx["close"], ctx["cal"]
    knav = L.idx_nav(p, "idx_k200")
    fund = pd.read_parquet(OD / "fund_pit.parquet")
    fund["sd"] = pd.to_datetime(fund["sd"])
    fund = fund.set_index(["sd", "code"])
    nar = load_narrow()
    fin_codes, ind_info, names = load_fin_codes()
    print("financial codes:", len(fin_codes), flush=True)

    # ---------- weights ----------
    Wbase = v5e.build_variant_weights(ctx, fund.reset_index().set_index(["sd", "code"]), pd.read_parquet(OD / "discl_pit.parquet").assign(sd=lambda d: pd.to_datetime(d["sd"])).set_index(["sd", "code"]), "BASE", [])
    diag_v = []
    Ws = {"FINAL_cap30_fix": Wbase}
    Ws["V_screen20_v6"] = build_vscreen_weights(ctx, fund, 0.20, None, diag_v)
    Ws["V_screen30_v6"] = build_vscreen_weights(ctx, fund, 0.30, None, diag_v)
    Ws["V_screen20_nofin"] = build_vscreen_weights(ctx, fund, 0.20, set(fin_codes), None)
    Ws["V_screen30_nofin"] = build_vscreen_weights(ctx, fund, 0.30, set(fin_codes), None)
    diag_dn = []
    Ws["Dn_excl180"] = build_dn_weights(ctx, fund, nar, "Dn_excl180", diag_dn)
    Ws["Dn_pen180"] = build_dn_weights(ctx, fund, nar, "Dn_pen180", diag_dn)
    Ws["V30_Dn_pen180"] = build_dn_weights(ctx, fund, nar, "V30_Dn_pen180", diag_dn)
    pd.DataFrame(diag_dn).to_csv(RES / "v6_dn_weight_diag.csv", index=False)

    # v5 NAV와 동일성 확인 (재검증 정의 동일)
    for nm, fn in [("V_screen20_v6", "v5_nav_V_screen20.csv"), ("V_screen30_v6", "v5_nav_V_screen30.csv")]:
        fp = RES / fn
        if fp.exists():
            old = pd.read_csv(fp, index_col=0, parse_dates=True).iloc[:, 0]
            print(fn, "saved rows", len(old), "index range", old.index.min().date(), old.index.max().date(), flush=True)

    # ---------- run ----------
    rows, navs, outs = [], {}, {}
    for nm, W in Ws.items():
        out, m = L.run_bt(W, p, cost=V6.NET, exposure=ctx["light_e"], max_weight=0.30, **V6.BASE_CFG)
        r = summarize_eval(ctx, nm, out, m, knav)
        t2m, t2x = V6.top2_conc(W)
        r["top2_mean"], r["top2_max"] = t2m, t2x
        rows.append(r)
        navs[nm], outs[nm] = out["nav"], out
        print(nm, "full %.2f/%.3f/%.1f | OOS %.2f/%.3f/%.1f | 16-24 %.2f/%.3f | hold %.2f/%.3f | turn %.2f cost %.2f" % (
            r["cagr_full"] * 100, r["sharpe_full"], r["mdd_full"] * 100, r["oos_cagr"] * 100, r["oos_sharpe"],
            r["oos_mdd"] * 100, r["oos1624_cagr"] * 100, r["oos1624_sharpe"], r["hold_cagr"] * 100, r["hold_sharpe"],
            r["ann_turnover"], r["cost_paid_pct_yr"]), flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "v6_screen_table.csv", index=False)
    for nm, nav in navs.items():
        nav.to_csv(RES / f"v6_nav_{nm}.csv", header=["nav"])

    # v5 NAV와 대조 (정의 동일성)
    for nm, fn in [("V_screen20_v6", "v5_nav_V_screen20.csv"), ("V_screen30_v6", "v5_nav_V_screen30.csv")]:
        fp = RES / fn
        if fp.exists():
            old = pd.read_csv(fp, index_col=0, parse_dates=True).iloc[:, 0]
            common = old.index.intersection(navs[nm].index)
            print(nm, "vs", fn, "max abs NAV diff:", float((old.reindex(common) - navs[nm].reindex(common)).abs().max()), flush=True)

    # ---------- stress ----------
    def shift_w(W, n=1):
        W2 = W.copy()
        W2.index = V4.shift_exec(ctx, W.index, n)
        return W2[~W2.index.isna()]

    ed = V6.shift_series(ctx["light_e"], cal, 1)
    srows = []
    for nm, W in Ws.items():
        out, m = L.run_bt(shift_w(W, 1), p, cost=V4.SLIP03, exposure=ed, max_weight=0.30, **V6.BASE_CFG)
        r = summarize_eval(ctx, nm + "__delay1_slip03", out, m, knav)
        srows.append(r)
        print("stress", nm, "OOS %.2f/%.3f/%.1f" % (r["oos_cagr"] * 100, r["oos_sharpe"], r["oos_mdd"] * 100), flush=True)
    stress = pd.DataFrame(srows)
    stress.to_csv(RES / "v6_screen_stress.csv", index=False)

    # ---------- bootstrap ----------
    bt = []
    for nm, nav in navs.items():
        bt.append({"strategy": nm, "scope": "oos", **V6.boot_pair(nav, knav, start=V4.OOS_START)})
        bt.append({"strategy": nm, "scope": "hold2020", **V6.boot_pair(nav, knav, start=V6.HOLDOUT_START)})
    btd = pd.DataFrame(bt)
    btd.to_csv(RES / "v6_screen_bootstrap.csv", index=False)

    rbase = V4.V3.monthly_ret(navs["FINAL_cap30_fix"])
    pbt = []
    for nm, nav in navs.items():
        if nm == "FINAL_cap30_fix":
            continue
        ra = V4.V3.monthly_ret(nav)
        for scope, start in [("oos", V4.OOS_START), ("hold2020", V6.HOLDOUT_START), ("full", None)]:
            pbt.append({"strategy": nm, "scope": scope, **V6.paired_boot(ra, rbase, start=start)})
    pbtd = pd.DataFrame(pbt)
    pbtd.to_csv(RES / "v6_screen_paired_bootstrap.csv", index=False)

    yr = pd.DataFrame({nm: yearly_returns(nav) for nm, nav in navs.items()})
    yr.index.name = "year"
    yr.to_csv(RES / "v6_screen_yearly.csv")

    # ---------- verdict (사전등록 변형 5) ----------
    base = tab[tab["strategy"] == "FINAL_cap30_fix"].iloc[0]
    st_base = stress[stress["strategy"] == "FINAL_cap30_fix__delay1_slip03"].iloc[0]
    bt_oos = btd[btd["scope"] == "oos"].set_index("strategy")
    pb_oos = pbtd[pbtd["scope"] == "oos"].set_index("strategy")
    verdict = []
    for nm in ["V_screen20_v6", "V_screen30_v6", "Dn_excl180", "Dn_pen180", "V30_Dn_pen180"]:
        r = tab[tab["strategy"] == nm].iloc[0]
        st = stress[stress["strategy"] == nm + "__delay1_slip03"].iloc[0]
        v = {"strategy": nm,
             "oos_sharpe_gain": float(r["oos_sharpe"] - base["oos_sharpe"]),
             "oos_cagr_diff_pp": float((r["oos_cagr"] - base["oos_cagr"]) * 100),
             "oos_mdd_diff_pp": float((r["oos_mdd"] - base["oos_mdd"]) * 100),
             "c1_sharpe_plus002": bool(r["oos_sharpe"] >= base["oos_sharpe"] + 0.02),
             "c2_oos_cagr_ge": bool(r["oos_cagr"] >= base["oos_cagr"] - 1e-12),
             "c2_oos_mdd_ok": bool(r["oos_mdd"] >= base["oos_mdd"] - 1e-12),
             "c3_1624_ge": bool(r["oos1624_sharpe"] >= base["oos1624_sharpe"] and r["oos1624_cagr"] >= base["oos1624_cagr"]),
             "c4_stress_ok": bool(st["oos_sharpe"] >= st_base["oos_sharpe"] + 0.02 and
                                  st["oos_cagr"] >= st_base["oos_cagr"] - 0.005 and
                                  st["oos_mdd"] >= st_base["oos_mdd"] - 0.02),
             "c5_boot_p_ge_base": bool(bt_oos.loc[nm, "p_alpha_gt0"] >= bt_oos.loc["FINAL_cap30_fix", "p_alpha_gt0"]),
             "c6_holdout_plus002": bool(r["hold_sharpe"] >= base["hold_sharpe"] + 0.02),
             "c7_paired_p_ge_090": bool(pb_oos.loc[nm, "p_diff_gt0"] >= 0.90),
             "paired_p_diff_gt0": float(pb_oos.loc[nm, "p_diff_gt0"]),
             "paired_diff_ann_pp": float(pb_oos.loc[nm, "diff_ann"] * 100)}
        v["PROMOTE"] = bool(v["c1_sharpe_plus002"] and v["c2_oos_cagr_ge"] and v["c2_oos_mdd_ok"] and v["c3_1624_ge"]
                            and v["c4_stress_ok"] and v["c5_boot_p_ge_base"] and v["c6_holdout_plus002"] and v["c7_paired_p_ge_090"])
        verdict.append(v)
    vd = pd.DataFrame(verdict)
    vd.to_csv(RES / "v6_screen_verdict.csv", index=False)

    # ---------- 커버리지·2024 점프 분리 진단 ----------
    # (1) 연도/분기별: 선정 50 종목 중 금융업 수, zV 유효율, V_screen30 제외 종목 중 금융업 수
    qrows = []
    for a, b in ctx["q_pairs"]:
        if a.year < 2016:
            continue
        sel = V4.select_final(ctx, a, screen="ridge")
        if sel is None or len(sel) < 25:
            continue
        zs = fund_z_at_masked(fund, f, a, None)
        zv = zs["zV"].reindex(sel.index) if len(zs) else pd.Series(index=sel.index, dtype=float)
        avail = zv.dropna()
        n_drop = max(1, int(round(0.30 * len(avail)))) if len(avail) >= 25 else 0
        drop = avail.nsmallest(n_drop).index if n_drop else pd.Index([])
        isfin = sel.index.isin(fin_codes)
        qrows.append({"sd": a, "year": a.year, "n_sel": len(sel),
                      "n_fin_in_sel": int(isfin.sum()),
                      "n_zv_valid": int(len(avail)),
                      "zv_cov_pct": len(avail) / len(sel) * 100,
                      "n_fin_zv_valid": int(sum(1 for c in sel.index[isfin] if c in avail.index)),
                      "n_drop": int(len(drop)),
                      "n_fin_dropped": int(sum(1 for c in drop if c in fin_codes))})
    qcov = pd.DataFrame(qrows)
    qcov.to_csv(RES / "v6_coverage_quarter.csv", index=False)
    ycov = qcov.groupby("year").agg(n_q=("sd", "size"), n_sel=("n_sel", "mean"), n_fin_in_sel=("n_fin_in_sel", "mean"),
                                    zv_cov_pct=("zv_cov_pct", "mean"), n_fin_zv_valid=("n_fin_zv_valid", "mean"),
                                    n_drop=("n_drop", "mean"), n_fin_dropped=("n_fin_dropped", "mean")).round(2).reset_index()
    ycov.to_csv(RES / "v6_coverage_by_year.csv", index=False)

    # (2) 2024년 기여 분해: V_screen30_v6 vs FINAL_cap30_fix (종목별 근사 기여)
    c30 = daily_contrib(outs["V_screen30_v6"], close, "2024-01-01", "2024-12-31")
    c20 = daily_contrib(outs["V_screen20_v6"], close, "2024-01-01", "2024-12-31")
    cbase = daily_contrib(outs["FINAL_cap30_fix"], close, "2024-01-01", "2024-12-31")
    cno30 = daily_contrib(outs["V_screen30_nofin"], close, "2024-01-01", "2024-12-31")
    cc = cbase[["code", "contrib", "days_held"]].rename(columns={"contrib": "contrib_base", "days_held": "days_base"})
    for nm, df_ in [("v30", c30), ("v20", c20), ("v30nofin", cno30)]:
        cc = cc.merge(df_[["code", "contrib", "days_held"]].rename(columns={"contrib": f"contrib_{nm}", "days_held": f"days_{nm}"}),
                      on="code", how="outer")
    cc = cc.fillna(0.0)
    cc["delta_v30_vs_base"] = cc["contrib_v30"] - cc["contrib_base"]
    cc["is_fin"] = cc["code"].isin(fin_codes)
    cc["name"] = cc["code"].map(names)
    cc = cc.sort_values("delta_v30_vs_base", key=lambda s: s.abs(), ascending=False)
    cc.to_csv(RES / "v6_2024_contrib.csv", index=False)

    # (3) 2024년 V_screen30 제외 종목 목록(분기별)
    d30 = pd.DataFrame(diag_v)  # sd별 n_avail/n_drop/dropped (V_screen20·30 섞임 → 30만 별도 계산)
    drops = []
    for a, b in ctx["q_pairs"]:
        if a.year == 2024:
            sel = V4.select_final(ctx, a, screen="ridge")
            if sel is None or len(sel) < 25:
                continue
            zs = fund_z_at_masked(fund, f, a, None)
            zv = zs["zV"].reindex(sel.index) if len(zs) else pd.Series(index=sel.index, dtype=float)
            avail = zv.dropna()
            nd = max(1, int(round(0.30 * len(avail)))) if len(avail) >= 25 else 0
            for c in avail.nsmallest(nd).index if nd else []:
                drops.append({"sd": a, "code": c, "name": names.get(c), "zV": float(zv.loc[c]),
                              "is_fin": bool(c in fin_codes)})
    pd.DataFrame(drops).to_csv(RES / "v6_2024_screen_drops.csv", index=False)

    pd.set_option("display.width", 460)
    print("\n=== screen table ===")
    cols = ["strategy", "cagr_full", "sharpe_full", "mdd_full", "oos_cagr", "oos_sharpe", "oos_mdd",
            "oos1624_cagr", "oos1624_sharpe", "hold_cagr", "hold_sharpe", "hold_mdd", "oos_sortino",
            "ann_turnover", "cost_paid_pct_yr"]
    print(tab[cols].round(3).to_string(index=False))
    print("\n=== verdict ===")
    print(vd.to_string(index=False))
    print("\n=== paired bootstrap (oos) ===")
    print(pbtd[pbtd["scope"] == "oos"].round(3).to_string(index=False))
    print("\n=== yearly returns ===")
    print((yr * 100).round(2).to_string())
    print("\n=== coverage by year ===")
    print(ycov.to_string(index=False))
    print("\n=== 2024 contrib top 15 ===")
    print(cc.head(15)[["code", "name", "is_fin", "contrib_base", "contrib_v30", "contrib_v30nofin", "delta_v30_vs_base"]].round(4).to_string(index=False))
    print("\n=== 2024 screen drops ===")
    print(pd.DataFrame(drops).to_string(index=False) if drops else "none")
    print("\nDONE screen recheck", flush=True)


if __name__ == "__main__":
    main()
