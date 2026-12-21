"""Step 7: 워크포워드(학습 5년 → 검증 1년 롤링) 메타 조합 평가.

- 대상 신호(비용 후 월간 수익률): mom_12_1, trend_200, low_vol, st_rev, lt_rev (2011-02~2026-12, 191개월)
- 검증 연도 Y = 2016..2026. 학습 구간 = 직전 5개 역년(Y-5 ~ Y-1) 월수익률.
- 규칙(각 규칙은 학습 구간만 보고 검증 연도 신호 가중을 고정):
    1) wf_top2_ew   : 학습 Sharpe 상위 2개 신호 동일가중
    2) wf_best1     : 학습 Sharpe 1위 신호
    3) wf_invvol    : 5개 신호 학습 변동성 역수 가중
    4) wf_pos_excess: 학습 구간에서 동일가중 유니버스 대비 초과수익>0인 신호 동일가중 (없으면 현금)
- 주의: 신호 포트폴리오 간 월간 리밸런싱 추가 거래비용은 반영하지 않음(신호별 순수익률을 가중합).
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

mrd = pd.read_csv(RES / "monthly_returns.csv", index_col=0)
mrd.index = pd.PeriodIndex(mrd.index, freq="M")
SIG = ["mom_12_1", "trend_200", "low_vol", "st_rev", "lt_rev"]
sig = pd.DataFrame({s: mrd[f"{s}|net"] for s in SIG})
ew = mrd["ew_universe|net"]
bench = pd.DataFrame({
    "KOSPI": mrd["KOSPI|index"], "KOSPI200": mrd["KOSPI200|index"], "ew_universe_net": ew,
    "combo_ew5_net": mrd["combo_ew5|net"], "combo_rp_net": mrd["combo_rp|net"],
})

VAL_YEARS = list(range(2016, 2027))
wf_monthly = {k: {} for k in ["wf_top2_ew", "wf_best1", "wf_invvol", "wf_pos_excess"]}
sel_rows = []
for Y in VAL_YEARS:
    tr = sig.loc[(pd.Period(f"{Y-5}-01", "M")):(pd.Period(f"{Y-1}-12", "M"))]
    val_idx = sig.loc[pd.Period(f"{Y}-01", "M"):pd.Period(f"{Y}-12", "M")].index
    sh = tr.mean() / tr.std() * np.sqrt(12)
    vol = tr.std() * np.sqrt(12)
    ex = tr.mean() - ew.reindex(tr.index).mean()

    top2 = sh.sort_values(ascending=False).index[:2].tolist()
    best1 = sh.sort_values(ascending=False).index[0]
    inv = (1 / vol) / (1 / vol).sum()
    pos = [s for s in SIG if ex[s] > 0]
    rules = {
        "wf_top2_ew": {s: (1 / 2 if s in top2 else 0.0) for s in SIG},
        "wf_best1": {s: (1.0 if s == best1 else 0.0) for s in SIG},
        "wf_invvol": inv.to_dict(),
        "wf_pos_excess": {s: (1 / len(pos) if s in pos else 0.0) for s in SIG} if pos else {s: 0.0 for s in SIG},
    }
    for r, wts in rules.items():
        wv = pd.Series(wts)
        ret = sig.loc[val_idx].mul(wv, axis=1).sum(axis=1)
        for d, v in ret.items():
            wf_monthly[r][d] = v
    sel_rows.append({"year": Y, **{f"train_sharpe_{s}": sh[s] for s in SIG},
                     **{f"w_{r}_{s}": rules[r][s] for r in rules for s in SIG}})

wf = pd.DataFrame({r: pd.Series(v) for r, v in wf_monthly.items()}).sort_index()
wf.to_csv(RES / "walkforward_monthly_returns.csv")
pd.DataFrame(sel_rows).to_csv(RES / "walkforward_selection.csv", index=False)


def perf_from_monthly(r: pd.Series, rf=0.0):
    r = r.dropna()
    nav = (1 + r).cumprod()
    years = len(r) / 12
    cagr = nav.iloc[-1] ** (1 / years) - 1
    vol = r.std() * np.sqrt(12)
    sharpe = (r.mean() - rf / 12) / r.std() * np.sqrt(12) if r.std() > 0 else np.nan
    dd = nav / nav.cummax() - 1
    mdd = dd.min()
    return {"cagr": cagr, "vol": vol, "sharpe": sharpe, "mdd": mdd, "calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
            "total_return": nav.iloc[-1] - 1, "win_rate_month": (r > 0).mean(), "n_months": len(r)}


# 워크포워드 OOS (2016-2026) 표
oos_idx = wf.index
rows = {}
for c in wf.columns:
    rows[c] = perf_from_monthly(wf[c])
for c in bench.columns:
    rows[c] = perf_from_monthly(bench[c].reindex(oos_idx))
for s in SIG:
    rows[f"{s}_net"] = perf_from_monthly(sig[s].reindex(oos_idx))
oos_m = pd.DataFrame(rows).T
# 벤치 대비 월간 승률 / 초과 CAGR
for r in oos_m.index:
    rr = wf[r] if r in wf.columns else (bench[r].reindex(oos_idx) if r in bench.columns else (sig[r.replace("_net", "")].reindex(oos_idx) if r.endswith("_net") and r.replace("_net", "") in SIG else None))
    if rr is not None:
        oos_m.loc[r, "win_rate_vs_KOSPI200"] = (rr.values > bench["KOSPI200"].reindex(oos_idx).values).mean()
        oos_m.loc[r, "excess_cagr_vs_KOSPI200"] = oos_m.loc[r, "cagr"] - oos_m.loc["KOSPI200", "cagr"]
oos_m.to_csv(RES / "walkforward_oos_metrics.csv")

# 워크포워드 OOS 에쿼티
eq = pd.DataFrame({"wf_" + c: (1 + wf[c]).cumprod() for c in wf.columns})
for c in bench.columns:
    eq[c] = (1 + bench[c].reindex(oos_idx)).cumprod()
for s in SIG:
    eq[f"{s}_net"] = (1 + sig[s].reindex(oos_idx)).cumprod()
eq.to_csv(RES / "walkforward_oos_equity.csv")

# 기간별 비교(전체 2011-02~2026-12 vs OOS 2016~2026)
per_rows = {}
for name, ser in {**{f"{s}_net": sig[s] for s in SIG}, **dict(bench.items())}.items():
    per_rows[name + "|full"] = perf_from_monthly(ser)
    per_rows[name + "|oos2016"] = perf_from_monthly(ser.reindex(oos_idx))
pd.DataFrame(per_rows).T.to_csv(RES / "metrics_by_period.csv")

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print("=== Walk-forward selection (연도별 선택) ===")
sel = pd.DataFrame(sel_rows)
print(sel[["year"] + [f"w_wf_top2_ew_{s}" for s in SIG] + [f"w_wf_pos_excess_{s}" for s in SIG]].round(2).to_string(index=False))
print("\n=== OOS 2016-01~2026-12 ===")
print(oos_m[["cagr", "vol", "sharpe", "mdd", "calmar", "win_rate_month", "win_rate_vs_KOSPI200", "excess_cagr_vs_KOSPI200"]].round(3).to_string())
print("\n=== Full vs OOS ===")
print(pd.DataFrame(per_rows).T[["cagr", "sharpe", "mdd", "calmar"]].round(3).to_string())
