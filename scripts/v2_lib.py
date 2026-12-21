"""공통 라이브러리 v2 — 피처·유니버스·비중 생성·백테스트 실행.

원칙(look-ahead 금지):
- 모든 피처는 신호일(sd = 월말 거래일) 종가까지의 데이터만 사용.
- 실행은 다음 거래일(ed) 시가.
- 유니버스는 sd 시점의 시세 250일 이상·20일 평균 거래대금 30억 이상·거래정지 아님·추정 시총 상위 200.
- 지수(레짐) 피처도 sd 종가까지의 KOSPI200 지수만 사용.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))

from engine import CostModel, NO_COST, kospi_tax_rate, metrics as metrics_v1  # noqa: E402
import engine_v2  # noqa: E402

BT_START = "2010-01-04"
BT_END = "2026-12-21"


def load_panels():
    d = {
        "close": pd.read_parquet(DATA / "close.parquet"),
        "open_ff": pd.read_parquet(DATA / "open.parquet"),
        "open_raw": pd.read_parquet(DATA / "open_raw.parquet"),
        "volume": pd.read_parquet(DATA / "volume.parquet"),
        "tradable": pd.read_parquet(DATA / "tradable.parquet"),
        "mcap": pd.read_parquet(DATA / "mcap.parquet"),
        "ret": pd.read_parquet(DATA / "ret.parquet"),
        "idx_kospi": pd.read_parquet(DATA / "index_KOSPI.parquet"),
        "idx_k200": pd.read_parquet(DATA / "index_KOSPI200.parquet"),
    }
    return d


def calendar(close):
    cal = close.index
    ym = cal.to_period("M")
    month_ends = pd.Series(cal, index=ym).groupby(level=0).max()
    signal_dates = pd.DatetimeIndex(month_ends.values)
    pos = pd.Series(np.arange(len(cal)), index=cal)
    exec_dates = pd.DatetimeIndex([cal[pos[d] + 1] for d in signal_dates if pos[d] + 1 < len(cal)])
    signal_dates = signal_dates[: len(exec_dates)]
    return signal_dates, exec_dates


def build_features(p, rank_limit=200):
    close, vol, ret, trad, mcap = p["close"], p["volume"], p["ret"], p["tradable"], p["mcap"]
    f = {}
    f["sma200"] = close.rolling(200, min_periods=200).mean()
    f["r21"] = close / close.shift(21) - 1
    f["r252_21"] = close.shift(21) / close.shift(252) - 1
    f["r126_21"] = close.shift(21) / close.shift(126) - 1
    f["r756_21"] = close.shift(21) / close.shift(756) - 1
    f["vol40"] = ret.rolling(40, min_periods=30).std()
    f["vol60"] = ret.rolling(60, min_periods=40).std()
    f["vol90"] = ret.rolling(90, min_periods=60).std()
    f["vol252"] = ret.rolling(252, min_periods=120).std()
    f["turnover20"] = (close * vol).rolling(20, min_periods=10).mean()
    f["nobs"] = close.notna().cumsum()
    f["ma_gap"] = close / f["sma200"] - 1.0  # 200일선 이격도
    universe_mask = (f["nobs"] >= 250) & (f["turnover20"] >= 3e9) & trad
    rank_mcap = mcap.where(universe_mask).rank(axis=1, ascending=False)
    f["universe_mask"] = universe_mask
    f["rank_mcap"] = rank_mcap
    f["rank_limit"] = rank_limit
    f["in_universe"] = (rank_mcap <= rank_limit) & universe_mask

    # 지수(레짐) 피처: KOSPI200
    k2 = p["idx_k200"]["close"]
    f["idx_close"] = k2
    f["idx_sma200"] = k2.rolling(200, min_periods=200).mean()
    f["idx_rv60"] = k2.pct_change().rolling(60, min_periods=40).std() * np.sqrt(252.0)
    f["idx_r252"] = k2 / k2.shift(252) - 1.0
    return f


def universe_at(f, sd):
    u = f["in_universe"].loc[sd]
    return u[u].index.tolist()


def rank_z(score: pd.Series, clip=2.5) -> pd.Series:
    """단면 순위 z-score (높은 값 → 높은 z), |z|<=clip 윈저라이즈."""
    s = score.dropna()
    if len(s) < 3:
        return pd.Series(dtype=float)
    r = s.rank(ascending=True)
    z = (r - r.mean()) / r.std(ddof=0)
    return z.clip(-clip, clip)


def factor_z(f, sd, uni):
    """3팩터(모멘텀 12-1, 저변동성, 200일선 이격) 순위 z-score 평균."""
    z_mom = rank_z(f["r252_21"].loc[sd, uni])
    z_lv = rank_z(-f["vol60"].loc[sd, uni])
    z_tr = rank_z(f["ma_gap"].loc[sd, uni])
    parts = pd.concat([z_mom.rename("m"), z_lv.rename("l"), z_tr.rename("t")], axis=1)
    n_ok = parts.notna().sum(axis=1)
    z = parts.mean(axis=1)
    z[n_ok < 2] = np.nan
    return z


def cap_weights(f, sd, uni, z=None, lam=0.0, max_weight=None):
    mc = f_mcap(f).loc[sd, uni].astype(float)
    mc = mc[mc > 0]
    if len(mc) == 0:
        return pd.Series(dtype=float)
    w = mc / mc.sum()
    if z is not None and lam > 0:
        zz = z.reindex(w.index).fillna(0.0)
        w = w * np.exp(lam * zz)
        w = w / w.sum()
    if max_weight is not None:
        w = engine_v2._cap_weights(w, max_weight)
    return w


def f_mcap(f):
    return f["_mcap"]


def attach_mcap(f, mcap):
    f["_mcap"] = mcap


def regime_exposure(f, signal_dates, exec_dates, target_vol=0.15, floor=0.30,
                    gate_cap=0.50, max_step=0.20, min_change=0.05, r252_thr=0.0,
                    gate_mode="both", light=None):
    """레짐/변동성 타겟팅 노출 e (월간). sd 종가까지 지수 데이터만 사용.
    gate_mode: 'both' = (지수<200일선) and (12m<r252_thr); 'sma' = 지수<200일선만; 'mom' = 12m<r252_thr만.
    light: None이면 C형(vol target), 값(예 0.5)을 주면 추세게이트형(e=light when gate else 1.0).
    """
    k2 = f["idx_close"]
    sma = f["idx_sma200"]
    rv = f["idx_rv60"]
    r252 = f["idx_r252"]
    rows = []
    prev_e = None
    for sd, ed in zip(signal_dates, exec_dates):
        if ed < pd.Timestamp(BT_START):
            continue
        c = k2.get(sd, np.nan)
        s = sma.get(sd, np.nan)
        r12 = r252.get(sd, np.nan)
        below = bool(np.isfinite(c) and np.isfinite(s) and (c < s))
        neg = bool(np.isfinite(r12) and (r12 < r252_thr))
        if gate_mode == "sma":
            gate = below
        elif gate_mode == "mom":
            gate = neg
        else:
            gate = below and neg
        vol = rv.get(sd, np.nan)
        if light is not None:
            e = float(light) if gate else 1.0
            e_raw = e
        else:
            if not np.isfinite(vol) or vol <= 0:
                e_raw = 1.0
            else:
                e_raw = float(np.clip(target_vol / vol, floor, 1.0))
            if gate:
                e_raw = min(e_raw, gate_cap)
            if prev_e is None:
                e = e_raw
            else:
                delta = float(np.clip(e_raw - prev_e, -max_step, max_step))
                e = float(np.clip(prev_e + delta, floor, 1.0))
                if abs(e - prev_e) < min_change:
                    e = prev_e
        rows.append({"signal_date": sd, "exec_date": ed, "vol60_idx": vol, "gate": gate, "e": e})
        prev_e = e
    df = pd.DataFrame(rows).set_index("exec_date")
    return df


def run_bt(weights, p, exposure=None, cost=None, band_rel=0.0, band_abs=0.0, partial=1.0,
           min_trade=0.0, max_weight=None, max_holdings=None, start=BT_START, end=BT_END, label="net", cost_model=None):
    if cost is None:
        cost = CostModel(tax_fn=kospi_tax_rate, label=label) if cost_model is None else cost_model
    out = engine_v2.simulate(weights, p["open_raw"], p["open_ff"], p["close"], p["tradable"], cost,
                             start=start, end=end, exposure=exposure, band_rel=band_rel,
                             band_abs=band_abs, partial=partial, min_trade=min_trade,
                             max_weight=max_weight, max_holdings=max_holdings)
    nav = out["nav"]
    m = metrics_v1(nav)
    rb = out["rebal"]
    tr = out["trades"]
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25 if len(nav) > 1 else np.nan
    m["ann_turnover"] = float(rb["turnover"].sum() / yrs) if len(rb) and yrs and yrs > 0 else np.nan
    m["avg_holdings"] = float(rb["n_hold"].mean()) if len(rb) else np.nan
    m["avg_target_names"] = float(rb["n_target"].mean()) if len(rb) else np.nan
    m["avg_eff_n"] = float(rb["pre_eff_n"].iloc[1:].mean()) if len(rb) > 1 else np.nan
    m["avg_cash"] = float(rb["cash_after"].mean()) if len(rb) else np.nan
    m["n_rebal"] = int(rb["is_rebal"].sum()) if "is_rebal" in rb.columns else len(rb)
    m["commission_krw"] = float(tr["commission"].sum()) if len(tr) else 0.0
    m["tax_krw"] = float(tr["tax"].sum()) if len(tr) else 0.0
    m["slippage_krw"] = float(tr["slippage_cost"].sum()) if len(tr) else 0.0
    return out, m


def subperiod_metrics(nav):
    out = {}
    for name, (a, b) in {"2010_2019": ("2010-01-04", "2019-12-31"), "2020_2026": ("2020-01-01", BT_END)}.items():
        n = nav.loc[a:b].dropna()
        if len(n) < 30:
            out[name] = {"cagr": np.nan, "sharpe": np.nan, "mdd": np.nan}
            continue
        mm = metrics_v1(n)
        out[name] = {"cagr": mm["cagr"], "sharpe": mm["sharpe"], "mdd": mm["mdd"]}
    return out


def idx_nav(p, key="idx_k200", start=BT_START, end=BT_END):
    s = p[key]["close"].loc[start:end]
    return s / s.iloc[0] * 1e8
