"""v4 R10: 정적 팩터 가중(MOM/LV/TR), 변동성 스케일 가중, REG_G 게이트 조건 분해(SMA/MOM 단독). strict cap30."""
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
    cal = ctx["cal"]
    knav = L.idx_nav(p, "idx_k200")
    rk = metrics_v1(knav); ro = V4.V3.oos_monthly(knav)
    ko = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS25_END], "K"); k24 = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS16_24_END], "K")
    k26 = V4.V3.monthly_metrics(ro.loc["2025-01-31":V4.OOS25_END], "K")
    krow = {"cagr_full": rk["cagr"], "sharpe_full": rk["sharpe"], "mdd_full": rk["mdd"], "oos_cagr": ko["cagr"],
            "oos_sharpe": ko["sharpe"], "oos_mdd": ko["mdd"], "oos1624_cagr": k24["cagr"], "oos1624_sharpe": k24["sharpe"],
            "oos2526_cagr": k26["cagr"], "oos2526_sharpe": k26["sharpe"]}

    def base_sel(a):
        sel = V4.clean_mcap(ctx, a)
        if sel is None:
            return None
        v = f["vol60"].loc[a, sel.index].astype(float).dropna()
        if len(v) >= 50:
            sel = sel.drop(v.nlargest(20).index)
        if a.year >= 2016 and a in ctx["pred_by_sd"]:
            pm = ctx["pred_by_sd"][a].reindex(sel.index).dropna()
            if len(pm) >= 60:
                sel = sel.drop(pm.nsmallest(30).index)
        if len(sel) < 25:
            return None
        return sel

    def make_w(mode):
        rows = {}
        for a, b in ctx["q_pairs"]:
            sel = base_sel(a)
            if sel is None:
                continue
            zm = L.rank_z(f["r252_21"].loc[a, sel.index]); zl = L.rank_z(-f["vol60"].loc[a, sel.index]); zt = L.rank_z(f["ma_gap"].loc[a, sel.index])
            parts = pd.concat([zm.rename("m"), zl.rename("l"), zt.rename("t")], axis=1)
            n_ok = parts.notna().sum(axis=1)
            if mode == "BASE":
                z = parts.mean(axis=1); z[n_ok < 2] = np.nan
            elif mode == "FW_MOM":
                z = 0.5 * parts["m"] + 0.25 * parts["l"] + 0.25 * parts["t"]; z[n_ok < 2] = np.nan
            elif mode == "FW_LV":
                z = 0.25 * parts["m"] + 0.5 * parts["l"] + 0.25 * parts["t"]; z[n_ok < 2] = np.nan
            elif mode == "FW_TR":
                z = 0.25 * parts["m"] + 0.25 * parts["l"] + 0.5 * parts["t"]; z[n_ok < 2] = np.nan
            elif mode == "VolScaledW":
                z = parts.mean(axis=1); z[n_ok < 2] = np.nan
            if z.notna().sum() < 20:
                continue
            zz = z.reindex(sel.index).fillna(0.0)
            if mode == "VolScaledW":
                v = f["vol60"].loc[a, sel.index].astype(float)
                med = float(v.median())
                fac = (med / v).clip(lower=0.3, upper=3.0) ** 0.5
                fac = fac.where(np.isfinite(fac), 1.0)
                w = sel * np.exp(0.5 * zz) * fac
            else:
                w = sel * np.exp(0.5 * zz)
            rows[b] = w / w.sum()
        return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)

    e_sma = L.regime_exposure(f, ctx["sd"], ctx["ed"], light=0.5, gate_mode="sma")["e"]
    e_mom = L.regime_exposure(f, ctx["sd"], ctx["ed"], light=0.5, gate_mode="mom")["e"]

    W_base = make_w("BASE")

    def run_eval(nm, W, exposure, cost=V4.NET):
        out, m = L.run_bt(W, p, cost=cost, exposure=exposure, **BASE_CFG)
        r = V4.summarize(out["nav"], nm, m)
        for kk, v in V4.extended_metrics(out["nav"], knav).items():
            r["full_" + kk] = v
        for kk, v in V4.extended_metrics(out["nav"], knav, start=V4.OOS_START).items():
            r["oos_" + kk] = v
        return out, r

    specs = [("FINAL_cap30_fix", W_base, ctx["light_e"])]
    for nm in ["FW_MOM", "FW_LV", "FW_TR", "VolScaledW"]:
        specs.append((nm, make_w(nm), ctx["light_e"]))
    specs.append(("GateSMA", W_base, e_sma))
    specs.append(("GateMOM", W_base, e_mom))

    rows, navs = [], {}
    for nm, W, ex in specs:
        out, r = run_eval(nm, W, ex)
        rows.append(r); navs[nm] = out["nav"]
        print(nm, "full %.2f/%.3f/%.1f oos %.2f/%.3f/%.1f SortinoO %.2f CalmarO %.2f up %.2f dn %.2f effN %.1f" % (
            r["cagr_full"] * 100, r["sharpe_full"], r["mdd_full"] * 100, r["oos_cagr"] * 100, r["oos_sharpe"], r["oos_mdd"] * 100,
            r["oos_sortino"], r["oos_calmar"], r["oos_up_capture"], r["oos_down_capture"], r["avg_eff_n"]), flush=True)
    rows.append(krow)
    tab = pd.DataFrame(rows); tab.to_csv(RES / "v4_r10_table.csv", index=False)

    # 통과 변형 스트레스
    def shift_series(s, n=1):
        o = []
        for d in s.index:
            pos = cal.get_loc(d)
            o.append(cal[pos + n] if pos + n < len(cal) else pd.NaT)
        return pd.Series(s.values, index=pd.DatetimeIndex(o)).dropna()

    def shift_w(W, n=1):
        W2 = W.copy(); W2.index = V4.shift_exec(ctx, W.index, n); return W2[~W2.index.isna()]

    srows = []
    for _, r in tab[tab["strategy"] != "KOSPI200"].iterrows():
        if r["strategy"] != "FINAL_cap30_fix" and r["oos_sharpe"] >= 0.662:
            nm = r["strategy"]; W = dict((s[0], s[1]) for s in specs)[nm]; ex = dict((s[0], s[2]) for s in specs)[nm]
            exd = shift_series(ex, 1); exd = exd[~exd.index.duplicated()]
            for tag, Wx, exx, cost in [("delay1_slip03", shift_w(W, 1), exd, V4.SLIP03), ("slip2x", W, ex, V4.SLIP2)]:
                out, rr = run_eval(f"{nm}__{tag}", Wx, exx, cost=cost)
                srows.append(rr)
                print("stress", nm, tag, "full %.2f/%.3f/%.1f OOS %.2f/%.3f/%.1f" % (
                    rr["cagr_full"] * 100, rr["sharpe_full"], rr["mdd_full"] * 100, rr["oos_cagr"] * 100, rr["oos_sharpe"], rr["oos_mdd"] * 100), flush=True)
    if srows:
        pd.DataFrame(srows).to_csv(RES / "v4_r10_stress.csv", index=False)

    gateinfo = pd.DataFrame({"light_e": ctx["light_e"], "e_sma": e_sma, "e_mom": e_mom})
    gateinfo.to_csv(RES / "v4_r10_gate_exposure.csv")
    print("\n발동 월수: REG_G(both) %d, SMA 단독 %d, MOM 단독 %d" % ((ctx["light_e"] < 1).sum(), (e_sma < 1).sum(), (e_mom < 1).sum()))
    print("DONE R10", flush=True)


if __name__ == "__main__":
    main()
