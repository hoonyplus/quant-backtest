"""v6 축 B — 리밸런스 주기 비교 (사전등록: results/v6_preregistration.md §1).

주기: Q(기준선, 분기) · FREQ_M(월간) · FREQ_2W(격주) · FREQ_W(주간) · FREQ_D(일간).
모든 주기에 기준선과 같은 선정 퍼널·가중·strict cap 30%·밴드·NET 비용·월간 REG_G 게이트를 적용한다.
Ridge 스크린은 월간 예측(v3_ml_predictions)을 신호일 이전 가장 최근 월말값으로 사용.

스테이지(긴 시뮬레이션은 주기별로 나눠 실행):
  --stage weights  : 주기별 신호일·목표비중 W 생성·캐시, 기준선 동일성 확인
  --stage sim      : 지정 주기(--freqs)의 NET 본실행(+--stress, --cost --cost-mult LAB)
  --stage finalize : 파트 결과 병합 → 부트스트랩·짝지은 부트스트랩·판정·연도별

산출: results/v6_freq_table.csv, v6_freq_stress.csv, v6_freq_bootstrap.csv, v6_freq_paired_bootstrap.csv,
      v6_freq_verdict.csv, v6_freq_yearly.csv, v6_freq_diag.csv, v6_freq_cost_sensitivity.csv,
      v6_nav_FREQ_*.csv, results/v6_cache/freq_W_*.parquet
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
import v4_lib as V4  # noqa: E402
import v6_lib as V6  # noqa: E402

RES = ROOT / "results"
CACHE = RES / "v6_cache"
CACHE.mkdir(parents=True, exist_ok=True)
FREQS = ["Q", "M", "2W", "W", "D"]
NAMES = {"Q": "FINAL_cap30_fix", "M": "FREQ_M", "2W": "FREQ_2W", "W": "FREQ_W", "D": "FREQ_D"}
COSTS = {"gross_0x": V6.GROSS, "half_0.5x": V6.HALF, "net_1x": V6.NET, "double_2x": V6.DOUBLE}


# ---------------- 신호일 ----------------
def build_signal_pairs(close, cal):
    """주기별 (신호일, 실행일) 목록. 달력 기반, 미래 정보 없음."""
    sd_m, ed_m = L.calendar(close)
    pairs = [(a, b) for a, b in zip(sd_m, ed_m) if b >= pd.Timestamp(L.BT_START) and b <= pd.Timestamp(L.BT_END)]
    q_pairs = [(a, b) for a, b in pairs if a.month in (3, 6, 9, 12)]
    # 주간: ISO 주(월~일) 마지막 거래일 → 다음 거래일
    iso = cal.isocalendar()
    wk_key = pd.Series(iso["year"].astype(str).values + "-" + iso["week"].astype(str).values, index=cal)
    wk_last = pd.Series(cal, index=cal).groupby(wk_key.values).max()
    pos = pd.Series(np.arange(len(cal)), index=cal)
    wk_pairs = []
    for a in pd.DatetimeIndex(sorted(wk_last.values)):
        p = int(pos[a])
        if p + 1 < len(cal):
            b = cal[p + 1]
            if pd.Timestamp(L.BT_START) <= b <= pd.Timestamp(L.BT_END):
                wk_pairs.append((a, b))
    tw_pairs = wk_pairs[::2]  # 짝수 번째 주간 신호(0,2,4,…) — 2주 간격
    # 일간: 매 거래일 종가 → 다음 거래일 시가
    d_pairs = [(cal[i], cal[i + 1]) for i in range(len(cal) - 1)
               if pd.Timestamp(L.BT_START) <= cal[i + 1] <= pd.Timestamp(L.BT_END)]
    return {"Q": q_pairs, "M": pairs, "2W": tw_pairs, "W": wk_pairs, "D": d_pairs}


# ---------------- 선정·가중 ----------------
def latest_pred(a, monthly_sd_arr, pred_by_sd):
    """신호일 a 이전(또는 당일) 가장 최근 월말 Ridge 예측."""
    if a.year < 2016 or len(monthly_sd_arr) == 0:
        return None
    idx = np.searchsorted(monthly_sd_arr, np.datetime64(a), side="right") - 1
    if idx < 0:
        return None
    return pred_by_sd.get(monthly_sd_arr[idx])


def select_final_freq(ctx, a, pm):
    """기준선과 같은 퍼널: clean_mcap top100 → vol60 상위 20 제외 → Ridge 하위 30 제외."""
    f = ctx["f"]
    sel = V4.clean_mcap(ctx, a, topn=100)
    if sel is None:
        return None
    v = f["vol60"].loc[a, sel.index].astype(float).dropna()
    if len(v) >= 50:  # vol_drop 20 + 30
        sel = sel.drop(v.nlargest(20).index)
    if pm is not None and a.year >= 2016:
        pmm = pm.reindex(sel.index).dropna()
        if len(pmm) >= 60:  # ml_drop 30 + 30
            sel = sel.drop(pmm.nsmallest(30).index)
    return sel


def build_weights(ctx, pairs, monthly_sd_arr, pred_by_sd):
    f = ctx["f"]
    rows = {}
    diag = []
    for a, b in pairs:
        pm = latest_pred(a, monthly_sd_arr, pred_by_sd)
        sel = select_final_freq(ctx, a, pm)
        if sel is None or len(sel) < 25:
            diag.append({"sd": a, "ok": False, "reason": "sel<25"})
            continue
        z = L.factor_z(f, a, sel.index.tolist())
        if z.notna().sum() < 20:
            diag.append({"sd": a, "ok": False, "reason": "z<20"})
            continue
        w = sel * np.exp(0.5 * z.reindex(sel.index).fillna(0.0))
        rows[b] = w / w.sum()
        diag.append({"sd": a, "ok": True, "n_sel": len(sel)})
    W = pd.DataFrame.from_dict(rows, orient="index").fillna(0.0) if rows else pd.DataFrame()
    W.index = pd.to_datetime(W.index)
    return W, pd.DataFrame(diag)


def stage_weights():
    ctx = V4.make_ctx()
    p, f, close, cal = ctx["p"], ctx["f"], ctx["close"], ctx["cal"]
    pred_by_sd = ctx["pred_by_sd"]
    monthly_sd_arr = np.array(sorted(pred_by_sd.keys()), dtype="datetime64[ns]")
    pairs_by = build_signal_pairs(close, cal)
    diag_rows = []
    for fr in FREQS:
        pairs = pairs_by[fr]
        W, dg = build_weights(ctx, pairs, monthly_sd_arr, pred_by_sd)
        W.to_parquet(CACHE / f"freq_W_{fr}.parquet")
        n_ok = int(dg["ok"].sum()) if len(dg) else 0
        diag_rows.append({"freq": fr, "name": NAMES[fr], "n_signal_dates": len(pairs), "n_rebal": len(W),
                          "n_skipped": int(len(dg) - n_ok) if len(dg) else 0,
                          "avg_n_sel": float(dg.loc[dg["ok"], "n_sel"].mean()) if n_ok else np.nan,
                          "first_rebal": str(W.index.min().date()) if len(W) else "",
                          "last_rebal": str(W.index.max().date()) if len(W) else ""})
        print(fr, "pairs", len(pairs), "W rows", len(W), "avg_sel",
              round(float(dg.loc[dg['ok'], 'n_sel'].mean()), 1) if n_ok else None, flush=True)
        if fr == "Q":
            Wq = V4.build_weights(ctx, screen="ridge")
            same_idx = Wq.index.equals(W.index)
            maxdiff = float((Wq.reindex_like(W) - W).abs().max().max()) if same_idx else np.nan
            print("  Q == V4.build_weights:", same_idx, "maxdiff", maxdiff, flush=True)
            dg.to_csv(RES / "v6_freq_diag_Q_signals.csv", index=False)
            diag_rows[-1]["q_matches_v4"] = bool(same_idx and (maxdiff < 1e-12 or np.isnan(maxdiff)))
    pd.DataFrame(diag_rows).to_csv(RES / "v6_freq_diag.csv", index=False)
    print(pd.DataFrame(diag_rows).to_string(index=False))


def load_W(fr):
    return pd.read_parquet(CACHE / f"freq_W_{fr}.parquet")


def load_exposure(ctx, fr):
    """월간 light_e를 주기 리밸런스일에도 ffill한 노출 벡터 (Q·M은 light_e 그대로)."""
    e = ctx["light_e"]
    if fr in ("Q", "M"):
        return e
    W = load_W(fr)
    return V6.make_exposure_ffill(e, W.index)


def run_freq(ctx, fr, W, exposure, cost):
    out, m = L.run_bt(W, ctx["p"], cost=cost, exposure=exposure, max_weight=0.30, **V6.BASE_CFG)
    return out, m


def summarize_eval(ctx, nm, out, m, knav):
    r = V4.summarize(out["nav"], nm, m)
    for kk, v in V4.extended_metrics(out["nav"], knav).items():
        r["full_" + kk] = v
    for kk, v in V4.extended_metrics(out["nav"], knav, start=V4.OOS_START).items():
        r["oos_" + kk] = v
    hm = V4.V3.monthly_metrics(V4.V3.oos_monthly(out["nav"]).loc[V6.HOLDOUT_START:V4.OOS25_END], nm)
    r["hold_cagr"], r["hold_sharpe"], r["hold_mdd"] = hm.get("cagr"), hm.get("sharpe"), hm.get("mdd")
    r["n_trades"] = int(len(out["trades"])) if len(out["trades"]) else 0
    r["n_rebal"] = int(out["rebal"]["is_rebal"].sum()) if len(out["rebal"]) else 0
    return r


def yearly_returns(nav):
    r = V4.V3.monthly_ret(nav)
    return (1 + r).groupby(r.index.year).prod() - 1


def stage_sim(freqs, do_main=True, do_stress=False, cost_labs=None):
    ctx = V4.make_ctx()
    p, cal = ctx["p"], ctx["cal"]
    knav = L.idx_nav(p, "idx_k200")
    for fr in freqs:
        nm = NAMES[fr]
        W = load_W(fr)
        E = load_exposure(ctx, fr)
        if do_main:
            out, m = run_freq(ctx, fr, W, E, V6.NET)
            out["nav"].to_csv(RES / f"v6_nav_{nm}.csv", header=["nav"])
            r = summarize_eval(ctx, nm, out, m, knav)
            r["freq"] = fr
            t2m, t2x = V6.top2_conc(W)
            r["top2_mean"], r["top2_max"] = t2m, t2x
            pd.DataFrame([r]).to_csv(CACHE / f"part_freq_main_{fr}.csv", index=False)
            print(nm, "full %.2f/%.3f/%.1f | OOS %.2f/%.3f/%.1f | 16-24 %.2f/%.3f | hold %.2f/%.3f | turn %.2f cost %.2f" % (
                r["cagr_full"] * 100, r["sharpe_full"], r["mdd_full"] * 100, r["oos_cagr"] * 100, r["oos_sharpe"],
                r["oos_mdd"] * 100, r["oos1624_cagr"] * 100, r["oos1624_sharpe"], r["hold_cagr"] * 100, r["hold_sharpe"],
                r["ann_turnover"], r["cost_paid_pct_yr"]), flush=True)
        if do_stress:
            Ws = V6.shift_weights(ctx, W, 1)
            Es = V6.shift_series(E, cal, 1)
            out, m = run_freq(ctx, fr, Ws, Es, V4.SLIP03)
            r = summarize_eval(ctx, nm + "__delay1_slip03", out, m, knav)
            r["freq"] = fr
            pd.DataFrame([r]).to_csv(CACHE / f"part_freq_stress_{fr}.csv", index=False)
            print("stress", nm, "OOS %.2f/%.3f/%.1f" % (r["oos_cagr"] * 100, r["oos_sharpe"], r["oos_mdd"] * 100), flush=True)
        for lab in (cost_labs or []):
            out, m = run_freq(ctx, fr, W, E, COSTS[lab])
            r = summarize_eval(ctx, f"{nm}__{lab}", out, m, knav)
            r["freq"] = fr
            r["cost_mult"] = lab
            pd.DataFrame([r]).to_csv(CACHE / f"part_freq_cost_{fr}_{lab}.csv", index=False)
            print(nm, lab, "full %.2f/%.3f | OOS %.2f/%.3f | turn %.2f | cost %.2f" % (
                r["cagr_full"] * 100, r["sharpe_full"], r["oos_cagr"] * 100, r["oos_sharpe"],
                r["ann_turnover"], r["cost_paid_pct_yr"]), flush=True)


def stage_finalize():
    ctx = V4.make_ctx()
    p = ctx["p"]
    knav = L.idx_nav(p, "idx_k200")
    parts = []
    for fr in FREQS:
        fp = CACHE / f"part_freq_main_{fr}.csv"
        if fp.exists():
            parts.append(pd.read_csv(fp))
    tab = pd.concat(parts, ignore_index=True)
    tab["freq"] = pd.Categorical(tab["freq"], categories=FREQS, ordered=True)
    tab = tab.sort_values("freq").reset_index(drop=True)
    tab.to_csv(RES / "v6_freq_table.csv", index=False)

    sparts = [pd.read_csv(CACHE / f"part_freq_stress_{fr}.csv") for fr in FREQS if (CACHE / f"part_freq_stress_{fr}.csv").exists()]
    stress = pd.concat(sparts, ignore_index=True)
    stress.to_csv(RES / "v6_freq_stress.csv", index=False)

    cparts = []
    for fr in FREQS:
        for lab in COSTS:
            fp = CACHE / f"part_freq_cost_{fr}_{lab}.csv"
            if fp.exists():
                cparts.append(pd.read_csv(fp))
    # net_1x 행은 본실행(part_freq_main)에서 재사용
    for fr in FREQS:
        if (CACHE / f"part_freq_main_{fr}.csv").exists():
            r = pd.read_csv(CACHE / f"part_freq_main_{fr}.csv").iloc[0].to_dict()
            r["cost_mult"] = "net_1x"
            cparts.append(pd.DataFrame([r]))
    if cparts:
        ctab = pd.concat(cparts, ignore_index=True)
        ctab["freq"] = pd.Categorical(ctab["freq"], categories=FREQS, ordered=True)
        ctab["cost_mult"] = pd.Categorical(ctab["cost_mult"], categories=list(COSTS.keys()), ordered=True)
        ctab = ctab.sort_values(["freq", "cost_mult"]).reset_index(drop=True)
        ctab.to_csv(RES / "v6_freq_cost_sensitivity.csv", index=False)
        print("\n=== cost sensitivity table ===")
        print(ctab[["freq", "cost_mult", "cagr_full", "sharpe_full", "oos_cagr", "oos_sharpe", "oos_mdd",
                    "ann_turnover", "cost_paid_pct_yr"]].round(3).to_string(index=False))

    navs = {}
    for fr in FREQS:
        nm = NAMES[fr]
        navs[nm] = pd.read_csv(RES / f"v6_nav_{nm}.csv", index_col=0, parse_dates=True).iloc[:, 0]

    base = tab[tab["strategy"] == "FINAL_cap30_fix"].iloc[0]

    # 부트스트랩 (KOSPI200 대비)
    bt = []
    for nm, nav in navs.items():
        bt.append({"strategy": nm, "scope": "oos", **V6.boot_pair(nav, knav, start=V4.OOS_START)})
        bt.append({"strategy": nm, "scope": "hold2020", **V6.boot_pair(nav, knav, start=V6.HOLDOUT_START)})
    btd = pd.DataFrame(bt)
    btd.to_csv(RES / "v6_freq_bootstrap.csv", index=False)

    # 짝지은 부트스트랩 (기준선 대비)
    rbase = V4.V3.monthly_ret(navs["FINAL_cap30_fix"])
    pbt = []
    for nm, nav in navs.items():
        if nm == "FINAL_cap30_fix":
            continue
        ra = V4.V3.monthly_ret(nav)
        for scope, start in [("oos", V4.OOS_START), ("hold2020", V6.HOLDOUT_START), ("full", None)]:
            pbt.append({"strategy": nm, "scope": scope, **V6.paired_boot(ra, rbase, start=start)})
    pbtd = pd.DataFrame(pbt)
    pbtd.to_csv(RES / "v6_freq_paired_bootstrap.csv", index=False)

    yr = pd.DataFrame({nm: yearly_returns(nav) for nm, nav in navs.items()})
    yr.index.name = "year"
    yr.to_csv(RES / "v6_freq_yearly.csv")

    st_base = stress[stress["strategy"] == "FINAL_cap30_fix__delay1_slip03"].iloc[0]
    bt_oos = btd[btd["scope"] == "oos"].set_index("strategy")
    pb_oos = pbtd[pbtd["scope"] == "oos"].set_index("strategy")
    verdict = []
    for _, r in tab.iterrows():
        nm = r["strategy"]
        if nm == "FINAL_cap30_fix":
            continue
        st = stress[stress["strategy"] == nm + "__delay1_slip03"].iloc[0]
        v = {"strategy": nm, "freq": r["freq"],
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
    vd.to_csv(RES / "v6_freq_verdict.csv", index=False)

    pd.set_option("display.width", 460)
    print("\n=== freq table ===")
    print(tab[["strategy", "cagr_full", "sharpe_full", "mdd_full", "oos_cagr", "oos_sharpe", "oos_mdd",
               "oos1624_cagr", "oos1624_sharpe", "hold_cagr", "hold_sharpe", "hold_mdd",
               "oos_sortino", "ann_turnover", "cost_paid_pct_yr", "n_rebal", "n_trades"]].round(3).to_string(index=False))
    print("\n=== stress ===")
    print(stress[["strategy", "cagr_full", "sharpe_full", "oos_cagr", "oos_sharpe", "oos_mdd"]].round(3).to_string(index=False))
    print("\n=== verdict ===")
    print(vd.to_string(index=False))
    print("\n=== paired bootstrap vs FINAL_cap30_fix ===")
    print(pbtd.round(3).to_string(index=False))
    print("\n=== bootstrap (KOSPI200, oos) ===")
    print(btd[btd["scope"] == "oos"].round(3).to_string(index=False))
    print("\n=== yearly returns ===")
    print((yr * 100).round(2).to_string())
    print("\nDONE finalize", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "weights", "sim", "finalize"])
    ap.add_argument("--freqs", default=",".join(FREQS))
    ap.add_argument("--no-main", action="store_true")
    ap.add_argument("--stress", action="store_true")
    ap.add_argument("--cost", action="store_true")
    ap.add_argument("--cost-mult", default="")
    args = ap.parse_args()
    freqs = [x.strip() for x in args.freqs.split(",") if x.strip()]
    if args.stage in ("all", "weights"):
        stage_weights()
    if args.stage in ("all", "sim"):
        labs = None
        if args.cost:
            labs = [x.strip() for x in args.cost_mult.split(",") if x.strip()] or ["gross_0x", "half_0.5x", "double_2x"]
        stage_sim(freqs, do_main=not args.no_main, do_stress=args.stress, cost_labs=labs)
    if args.stage in ("all", "finalize"):
        stage_finalize()


if __name__ == "__main__":
    main()
