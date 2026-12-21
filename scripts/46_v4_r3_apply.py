"""v4 R3 적용: 통과 피처 ON_126(야간수익률 126일 반전)으로 T_ON(틸트 z4) · S_ON(스크린) 변형 실행.

- 사전등록: v4_r3_preregistration.md. R3 IC에서 ON_126만 기준 통과(2010~2015 IC -0.0895, t -2.95, 잔차 IC -0.0658 t -2.99, 2016~26 IC -0.0458 동일 부호).
- T_ON: z4 = mean(z_mom, z_lv, z_tr, −z_ON126), w ∝ mcap×exp(0.5·z4). 나머지 FINAL_cap30 동일.
- S_ON: FINAL_cap30 선정 종목 중 ON_126 z 상위 20종목(반전 관점 최악) 제외 → 남은 종목으로 exp(0.5·z3) 틸트. 나머지 동일.
- 확장 지표: Sortino / Calmar / 상승·하락장 포착률 (사용자 지시 반영).
"""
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


def main():
    ctx = V4.make_ctx()
    p, f, close = ctx["p"], ctx["f"], ctx["close"]
    log_open = np.log(p["open_ff"].where(p["open_ff"] > 0))
    log_close = np.log(close.where(close > 0))
    on_ret = (log_open - log_close.shift(1)).astype(np.float32)
    on126 = on_ret.rolling(126, min_periods=100).sum().astype(np.float32)

    def z_on(a, names):
        return L.rank_z(on126.loc[a, names].astype(float))

    def weights_variant(kind):
        rows = {}
        for a, b in ctx["q_pairs"]:
            sel = V4.select_final(ctx, a, screen="ridge")
            if sel is None or len(sel) < 25:
                continue
            if kind == "T_ON":
                z3 = L.factor_z(f, a, sel.index.tolist())
                zs = -z_on(a, sel.index.tolist())
                parts = pd.concat([z3.rename("a"), zs.rename("b")], axis=1)
                z4 = parts.mean(axis=1)
                z4[parts.notna().sum(axis=1) < 2] = np.nan
                z = z4
            elif kind == "S_ON":
                zs = z_on(a, sel.index.tolist())
                if zs.notna().sum() >= 50:
                    drop = zs.nlargest(20).index
                    sel = sel.drop(drop)
                if len(sel) < 25:
                    continue
                z = L.factor_z(f, a, sel.index.tolist())
                if z.notna().sum() < 20:
                    continue
            else:
                z = L.factor_z(f, a, sel.index.tolist())
                if z.notna().sum() < 20:
                    continue
            w = sel * np.exp(0.5 * z.reindex(sel.index).fillna(0.0))
            rows[b] = w / w.sum()
        return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)

    W_base = V4.build_weights(ctx, screen="ridge")
    W_T = weights_variant("T_ON")
    W_S = weights_variant("S_ON")
    print("rows base/T/S:", len(W_base), len(W_T), len(W_S), flush=True)

    cands = {
        "BASE_FINAL_cap30": (W_base, ctx["light_e"]),
        "T_ON": (W_T, ctx["light_e"]),
        "S_ON": (W_S, ctx["light_e"]),
    }
    knav = L.idx_nav(p, "idx_k200")

    def full_row(nm, nav, m):
        r = V4.summarize(nav, nm, m)
        ex_f = V4.extended_metrics(nav, knav)
        ex_o = V4.extended_metrics(nav, knav, start=V4.OOS_START)
        for k, v in ex_f.items():
            r["full_" + k] = v
        for k, v in ex_o.items():
            r["oos_" + k] = v
        return r

    rows, navs = [], {}
    for nm, (W, ex) in cands.items():
        out, m = L.run_bt(W, p, cost=V4.NET, partial=1.0, band_rel=0.2, band_abs=0.0005, min_trade=0.05,
                          max_weight=0.30, exposure=ex)
        navs[nm] = out["nav"]
        out["nav"].to_csv(RES / f"v4_r3_nav_{nm}.csv", header=["nav"])
        rows.append(full_row(nm, out["nav"], m))
        print(nm, "full %.2f/%.3f/%.1f" % (rows[-1]["cagr_full"] * 100, rows[-1]["sharpe_full"], rows[-1]["mdd_full"] * 100),
              "oos %.2f/%.3f/%.1f" % (rows[-1]["oos_cagr"] * 100, rows[-1]["oos_sharpe"], rows[-1]["oos_mdd"] * 100),
              "Sortino %.2f Calmar %.2f up %.2f dn %.2f" % (rows[-1]["oos_sortino"], rows[-1]["oos_calmar"],
                                                              rows[-1]["oos_up_capture"], rows[-1]["oos_down_capture"]), flush=True)
    # 벤치 행
    rk = metrics_v1(knav)
    ro = V4.V3.oos_monthly(knav)
    ko = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS25_END], "KOSPI200")
    k24 = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS16_24_END], "KOSPI200")
    k26 = V4.V3.monthly_metrics(ro.loc["2025-01-31":V4.OOS25_END], "KOSPI200")
    ex_f = V4.extended_metrics(knav, knav)
    ex_o = V4.extended_metrics(knav, knav, start=V4.OOS_START)
    bench_row = {"strategy": "KOSPI200", "cagr_full": rk["cagr"], "sharpe_full": rk["sharpe"], "mdd_full": rk["mdd"],
                 "oos_cagr": ko["cagr"], "oos_sharpe": ko["sharpe"], "oos_mdd": ko["mdd"],
                 "oos1624_cagr": k24["cagr"], "oos1624_sharpe": k24["sharpe"],
                 "oos2526_cagr": k26["cagr"], "oos2526_sharpe": k26["sharpe"]}
    for k, v in ex_f.items():
        bench_row["full_" + k] = v
    for k, v in ex_o.items():
        bench_row["oos_" + k] = v
    rows.append(bench_row)
    tab = pd.DataFrame(rows)
    k = bench_row
    ver = [V4.verdict_row(r, k) for _, r in tab[tab["strategy"] != "KOSPI200"].iterrows()]
    tab.to_csv(RES / "v4_r3_apply_table.csv", index=False)
    pd.DataFrame(ver).to_csv(RES / "v4_r3_apply_verdict.csv", index=False)
    pd.set_option("display.width", 400)
    print("\n=== R3 apply table ===")
    print(tab.round(3).to_string(index=False))
    print(pd.DataFrame(ver).to_string(index=False), flush=True)

    # 스트레스: 지연1거래일+슬립0.3%, 슬립2배
    def shift_series(s, n=1):
        out = []
        for d in s.index:
            pos = ctx["cal"].get_loc(d)
            out.append(ctx["cal"][pos + n] if pos + n < len(ctx["cal"]) else pd.NaT)
        return pd.Series(s.values, index=pd.DatetimeIndex(out)).dropna()

    def shift_w(W, n=1):
        W2 = W.copy()
        W2.index = V4.shift_exec(ctx, W.index, n)
        return W2[~W2.index.isna()]

    srows = []
    for nm, (W, ex) in cands.items():
        Wd = shift_w(W, 1)
        ed = shift_series(ex, 1); ed = ed[~ed.index.duplicated()]
        for tag, Wx, exx, cost in [("delay1_slip03", Wd, ed, V4.SLIP03), ("slip2x", W, ex, V4.SLIP2)]:
            out, m = L.run_bt(Wx, p, cost=cost, partial=1.0, band_rel=0.2, band_abs=0.0005, min_trade=0.05,
                              max_weight=0.30, exposure=exx)
            r = full_row(f"{nm}__{tag}", out["nav"], m)
            srows.append(r)
            print("stress", nm, tag, "full %.2f/%.3f/%.1f" % (r["cagr_full"] * 100, r["sharpe_full"], r["mdd_full"] * 100),
                  "oos %.2f/%.3f/%.1f" % (r["oos_cagr"] * 100, r["oos_sharpe"], r["oos_mdd"] * 100), flush=True)
    pd.DataFrame(srows).to_csv(RES / "v4_r3_apply_stress.csv", index=False)
    print("DONE R3 apply", flush=True)


if __name__ == "__main__":
    main()
