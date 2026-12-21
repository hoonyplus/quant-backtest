"""v4 공통 라이브러리 — FINAL_cap30(기준선) 재현과 v4 변형 평가 도구.

- 기준선: 분기 말 CAPclean_top100 → vol60 상위 20 제외 → (2016~) Ridge 하위 30 제외
  → w ∝ mcap×exp(0.5·z3) → max_weight 0.30 → 분기 리밸런스·밴드0.2/0.05%p·partial 1.0·min_trade 0.05
  → REG_G 노출 게이트(월간, e=0.5 when KOSPI200<200일선 & 12m<0 else 1.0).
- A1: 연속 변동성 타겟팅 (REG_G 대체): e=clip(0.15/RV60포트폴리오, 0.4, 1.0), 월 변화 ±0.20 평활.
- B1: 앙상블 스크린 — Ridge·HGB 단면 백분위 평균 하위 30 제외.
- 비용: 수수료 0.015% + 슬리피지 0.1% + 연도별 매도 거래세. 누수 금지 원칙은 v2/v3와 동일.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
import v3_lib as V3  # noqa: E402
from engine import CostModel, kospi_tax_rate, metrics as metrics_v1  # noqa: E402

NET = CostModel(tax_fn=kospi_tax_rate, label="net")
SLIP2 = CostModel(0.00015, 0.002, kospi_tax_rate, "net_slip2x")
SLIP03 = CostModel(0.00015, 0.003, kospi_tax_rate, "net_slip03")
CFG_BASE = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, min_trade=0.05, max_weight=0.30)
BT_START = L.BT_START
BT_END = L.BT_END
OOS_START = "2016-01-31"
OOS16_24_END = "2024-12-31"
OOS25_END = "2026-12-31"


def make_ctx():
    p = V3.load_panels_f32()
    f = V3.build_features_f32(p)
    L.attach_mcap(f, p["mcap"])
    close = p["close"]
    cal = close.index
    sd, ed = L.calendar(close)
    pairs = [(a, b) for a, b in zip(sd, ed) if b >= pd.Timestamp(BT_START)]
    q_pairs = [(a, b) for a, b in pairs if a.month in (3, 6, 9, 12)]
    to_daily = (p["close"] * V3.split_factor_daily(p) * p["volume"]).astype(np.float32)
    p.pop("volume", None)
    to20 = to_daily.rolling(20, min_periods=10).mean()
    light_e = L.regime_exposure(f, sd, ed, light=0.5)["e"]
    pred = pd.read_csv(RES / "v3_ml_predictions.csv", parse_dates=["sd"], dtype={"code": str})
    pred_by_sd = {}
    ens_by_sd = {}
    for a, g in pred.groupby("sd"):
        g = g.set_index("code")
        pred_by_sd[a] = g["pred_ridge"].astype(float)
        ens_by_sd[a] = 0.5 * g["pred_ridge"].rank(pct=True) + 0.5 * g["pred_hgb"].rank(pct=True)
    ctx = dict(p=p, f=f, close=close, cal=cal, sd=sd, ed=ed, pairs=pairs, q_pairs=q_pairs,
               to20=to20, light_e=light_e, pred_by_sd=pred_by_sd, ens_by_sd=ens_by_sd)
    return ctx


def clean_mcap(ctx, sdate, topn=100, K=5.0):
    f, p, to20 = ctx["f"], ctx["p"], ctx["to20"]
    uni = L.universe_at(f, sdate)
    if len(uni) < 50:
        return None
    mc = p["mcap"].loc[sdate, uni].astype(float)
    ann = to20.loc[sdate, uni].astype(float) * 252.0
    ratio = (mc / ann).replace([np.inf, -np.inf], np.nan)
    ok = ratio.notna() & (ratio > 0) & (ratio <= K) & (mc > 0)
    sel = mc[ok].sort_values(ascending=False).head(topn)
    return sel if len(sel) >= 30 else None


def select_final(ctx, a, screen="ridge", vol_drop=20, ml_drop=30, topn=100):
    """FINAL_cap30 종목 선정. screen='ridge'|'ens'|'none'."""
    f = ctx["f"]
    sel = clean_mcap(ctx, a, topn=topn)
    if sel is None:
        return None
    v = f["vol60"].loc[a, sel.index].astype(float).dropna()
    if len(v) >= vol_drop + 30:
        sel = sel.drop(v.nlargest(vol_drop).index)
    if screen != "none" and ml_drop > 0 and a.year >= 2016:
        pm = (ctx["pred_by_sd"] if screen == "ridge" else ctx["ens_by_sd"]).get(a)
        if pm is not None:
            pm = pm.reindex(sel.index).dropna()
            if len(pm) >= ml_drop + 30:
                sel = sel.drop(pm.nsmallest(ml_drop).index)
    return sel


def build_weights(ctx, screen="ridge", lam=0.5, vol_drop=20, ml_drop=30, topn=100):
    """분기 리밸런스 목표비중(상한 전, 합계 1) DataFrame: index=실행일."""
    f = ctx["f"]
    rows = {}
    for a, b in ctx["q_pairs"]:
        sel = select_final(ctx, a, screen=screen, vol_drop=vol_drop, ml_drop=ml_drop, topn=topn)
        if sel is None or len(sel) < 25:
            continue
        z = L.factor_z(f, a, sel.index.tolist())
        if z.notna().sum() < 20:
            continue
        w = sel * np.exp(lam * z.reindex(sel.index).fillna(0.0))
        rows[b] = w / w.sum()
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def vol_target_exposure(ctx, W, target=0.15, floor=0.4, cap=1.0, max_step=0.20, min_change=0.05, win=60):
    """A1: 연속 변동성 타겟팅 노출 e (월간). 신호일 종가까지의 과거 60거래일 수익률만 사용.
    - 각 월말 신호일 a에 대해, 현재 보유 중인 목표비중(직전 분기 리밸런스 W 행, 실행일 ≤ 다음 실행일)을 고정으로 두고
      그 비중으로 과거 60거래일 일별 포트폴리오 수익률을 계산 → RV60 = std(ddof=1)·√252.
    - e_raw = clip(target / RV60, floor, cap), 월 변화 ±max_step 평활, |변화|<min_change 무시.
    """
    ret = ctx["p"]["ret"]
    cal = ctx["cal"]
    w_dates = list(W.index)
    rows = []
    prev = None
    for a, b in ctx["pairs"]:
        if b < pd.Timestamp(BT_START):
            continue
        mi = np.searchsorted(pd.DatetimeIndex(w_dates).values, np.datetime64(a), side="right") - 1
        if mi < 0:
            rows.append({"signal_date": a, "exec_date": b, "rv60": np.nan, "e_raw": 1.0, "e": 1.0})
            prev = 1.0 if prev is None else prev
            continue
        wrow = W.iloc[mi]
        cols = [c for c in wrow.index if wrow[c] > 0]
        w = wrow[cols].astype(float)
        w = w / w.sum()
        pos = cal.get_loc(a)
        lo = max(0, pos - win + 1)
        rw = ret.loc[cal[lo:pos + 1], cols].astype(float).fillna(0.0)
        rp = rw.mul(w.reindex(cols).values, axis=1).sum(axis=1)
        rv = float(rp.std(ddof=1) * np.sqrt(252.0)) if len(rp) >= 30 else np.nan
        if not np.isfinite(rv) or rv <= 0:
            e_raw = 1.0
            e = 1.0 if prev is None else prev
        else:
            e_raw = float(np.clip(target / rv, floor, cap))
            if prev is None:
                e = e_raw
            else:
                delta = float(np.clip(e_raw - prev, -max_step, max_step))
                e = float(np.clip(prev + delta, floor, cap))
                if abs(e - prev) < min_change:
                    e = prev
        rows.append({"signal_date": a, "exec_date": b, "rv60": rv, "e_raw": e_raw, "e": e})
        prev = e
    df = pd.DataFrame(rows).set_index("exec_date")
    return df["e"]


def shift_exec(ctx, idx, n=1):
    cal = ctx["cal"]
    out = []
    for d in idx:
        pos = cal.get_loc(d)
        out.append(cal[pos + n] if pos + n < len(cal) else pd.NaT)
    return pd.DatetimeIndex(out)


def summarize(nav, name="", m=None):
    rf = metrics_v1(nav)
    ro = V3.oos_monthly(nav)
    oa = V3.monthly_metrics(ro.loc[OOS_START:OOS25_END], name)
    o24 = V3.monthly_metrics(ro.loc[OOS_START:OOS16_24_END], name)
    o26 = V3.monthly_metrics(ro.loc["2025-01-31":OOS25_END], name)
    out = {"strategy": name, "cagr_full": rf["cagr"], "sharpe_full": rf["sharpe"], "mdd_full": rf["mdd"],
           "oos_cagr": oa.get("cagr"), "oos_sharpe": oa.get("sharpe"), "oos_mdd": oa.get("mdd"),
           "oos1624_cagr": o24.get("cagr"), "oos1624_sharpe": o24.get("sharpe"), "oos1624_mdd": o24.get("mdd"),
           "oos2526_cagr": o26.get("cagr"), "oos2526_sharpe": o26.get("sharpe"), "oos2526_mdd": o26.get("mdd")}
    if m is not None:
        out["ann_turnover"] = m.get("ann_turnover", np.nan)
        out["avg_holdings"] = m.get("avg_holdings", np.nan)
        out["avg_eff_n"] = m.get("avg_eff_n", np.nan)
        out["avg_cash"] = m.get("avg_cash", np.nan)
        cost = (m.get("commission_krw", 0.0) + m.get("tax_krw", 0.0) + m.get("slippage_krw", 0.0))
        yrs = (nav.index[-1] - nav.index[0]).days / 365.25
        out["cost_paid_pct_yr"] = cost / float(nav.mean()) / yrs * 100.0
    return out


BENCH = dict(full=(0.0812, 0.451, -0.5100), oos=(0.1174, 0.532, -0.4091))  # KOSPI200 참고(스크립트에서 실측으로 대체)


def verdict_row(r, k):
    ok_oos = (r["oos_cagr"] >= k["oos_cagr"] - 0.01) and (r["oos_sharpe"] >= k["oos_sharpe"]) and (r["oos_mdd"] > k["oos_mdd"])
    ok_full = (r["cagr_full"] >= k["cagr_full"] - 0.01) and (r["sharpe_full"] >= k["sharpe_full"]) and (r["mdd_full"] > k["mdd_full"])
    ok_1624 = (r["oos1624_cagr"] >= k["oos1624_cagr"]) and (r["oos1624_sharpe"] >= k["oos1624_sharpe"])
    return {"strategy": r["strategy"], "pass_OOS": bool(ok_oos), "pass_full": bool(ok_full), "pass_2016_2024_vs_bench": bool(ok_1624)}


def extended_metrics(nav, bench_nav, start=None):
    """Sortino, Calmar, 상승/하락장 포착률 (월간 수익률 기준). start가 있으면 그 이후만."""
    ra = V3.monthly_ret(nav).dropna()
    rb = V3.monthly_ret(bench_nav).dropna()
    idx = ra.index.intersection(rb.index)
    if start is not None:
        idx = idx[idx >= pd.Timestamp(start)]
    a, b = ra.loc[idx], rb.loc[idx]
    if len(a) < 12:
        return {}
    navc = (1 + a).cumprod()
    years = len(a) / 12.0
    cagr = navc.iloc[-1] ** (1 / years) - 1
    dd = navc / navc.cummax() - 1
    mdd = float(dd.min())
    down_dev = np.sqrt((np.minimum(a.values, 0.0) ** 2).mean()) * np.sqrt(12.0)
    sortino = float(a.mean() * 12.0 / down_dev) if down_dev > 0 else np.nan
    calmar = float(cagr / abs(mdd)) if mdd < 0 else np.nan
    up = b > 0
    dn = b < 0
    up_cap = float(a[up].mean() / b[up].mean()) if up.any() and b[up].mean() != 0 else np.nan
    dn_cap = float(a[dn].mean() / b[dn].mean()) if dn.any() and b[dn].mean() != 0 else np.nan
    return {"sortino": sortino, "calmar": calmar, "up_capture": up_cap, "down_capture": dn_cap,
            "skew_monthly": float(a.skew()), "worst_month": float(a.min()), "best_month": float(a.max())}


def block_bootstrap_alpha(nav, bench_nav, n_boot=2000, block=12, seed=12345):
    """월간 초과수익 블록 부트스트랩(12개월 블록): 연환산 알파 CI·P(alpha>0) (v3 R3/R8과 동일 방식)."""
    ra = V3.monthly_ret(nav)
    rb = V3.monthly_ret(bench_nav)
    idx = ra.index.intersection(rb.index)
    ex = (ra.loc[idx] - rb.loc[idx]).dropna()
    x = ex.to_numpy()
    n = len(x)
    if n < block * 2:
        return {}
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    means = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=nb)
        samp = np.concatenate([x[s:s + block] for s in starts])[:n]
        means[i] = samp.mean() * 12.0
    return {"alpha_ann": float(x.mean() * 12.0), "ci_lo": float(np.percentile(means, 2.5)),
            "ci_hi": float(np.percentile(means, 97.5)), "p_alpha_gt0": float((means > 0).mean()), "n_months": n}
