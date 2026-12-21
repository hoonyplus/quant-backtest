"""v3 공통 라이브러리 — 매크로/글로벌 피처(누수 금지 래그), 확장 피처, ML 데이터셋.

원칙:
- 모든 종목 피처는 신호일(sd) 종가까지의 데이터만 사용.
- 모든 해외/매크로 시리즈(Yahoo)는 한국 거래일 캘린더에 ffill 후 1거래일 shift(누수 금지).
- 실행은 다음 거래일(ed) 시가, 비용·세금은 engine/v2와 동일.
- 메모리 절약을 위해 일별 확장 피처는 하나씩 계산해 신호일(월말)만 슬라이스해 보관한다.
"""
from pathlib import Path
import sys
import gc

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MACRO = DATA / "macro"
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))

import v2_lib as L  # noqa: E402


def load_panels_f32():
    """메모리 절약(RLIMIT_DATA 2GB)을 위해 큰 행렬은 float32로 적재. 엔진 체결용 3개(close/open_raw/open_ff)는 float64 유지."""
    specs = {
        "close": ("close.parquet", False), "open_ff": ("open.parquet", False), "open_raw": ("open_raw.parquet", False),
        "volume": ("volume.parquet", True), "tradable": ("tradable.parquet", None), "mcap": ("mcap.parquet", True),
        "ret": ("ret.parquet", True), "idx_kospi": ("index_KOSPI.parquet", True), "idx_k200": ("index_KOSPI200.parquet", True),
    }
    d = {}
    for k, (fn, cast32) in specs.items():
        df = pd.read_parquet(DATA / fn)
        if cast32 is True:
            df = df.astype(np.float32)
        elif cast32 is None:
            df = df.astype(bool)
        d[k] = df
    return d


def build_features_f32(p, rank_limit=200):
    """v2_lib.build_features와 동일 정의, float32로 저장."""
    close, vol, ret, trad, mcap = p["close"], p["volume"], p["ret"], p["tradable"], p["mcap"]
    f = {}
    f["sma200"] = close.rolling(200, min_periods=200).mean().astype(np.float32)
    f["r21"] = (close / close.shift(21) - 1).astype(np.float32)
    f["r252_21"] = (close.shift(21) / close.shift(252) - 1).astype(np.float32)
    f["r126_21"] = (close.shift(21) / close.shift(126) - 1).astype(np.float32)
    f["r756_21"] = (close.shift(21) / close.shift(756) - 1).astype(np.float32)
    f["vol40"] = ret.rolling(40, min_periods=30).std().astype(np.float32)
    f["vol60"] = ret.rolling(60, min_periods=40).std().astype(np.float32)
    f["vol90"] = ret.rolling(90, min_periods=60).std().astype(np.float32)
    f["vol252"] = ret.rolling(252, min_periods=120).std().astype(np.float32)
    f["turnover20"] = (close * vol).rolling(20, min_periods=10).mean().astype(np.float32)
    del_r = None
    f["nobs"] = close.notna().cumsum().astype(np.int32)
    f["ma_gap"] = (close / f["sma200"] - 1.0).astype(np.float32)
    universe_mask = (f["nobs"] >= 250) & (f["turnover20"] >= 3e9) & trad
    rank_mcap = mcap.where(universe_mask).rank(axis=1, ascending=False).astype(np.float32)
    f["universe_mask"] = universe_mask
    f["rank_mcap"] = rank_mcap
    f["in_universe"] = ((rank_mcap <= rank_limit) & universe_mask).astype(bool)
    k2 = p["idx_k200"]["close"]
    f["idx_close"] = k2
    f["idx_sma200"] = k2.rolling(200, min_periods=200).mean().astype(np.float32)
    f["idx_rv60"] = (k2.pct_change().rolling(60, min_periods=40).std() * np.sqrt(252.0)).astype(np.float32)
    f["idx_r252"] = (k2 / k2.shift(252) - 1.0).astype(np.float32)
    return f


def split_factor_daily(p):
    """Yahoo split 이벤트로 누적 분할배수 F_t를 만든다. raw_close_t = adj_close_t × F_t.
    (F_t = t 이후 분할 ratio의 곱; 순분할 50:1 → F=50, 역분할 1:7 → F=1/7)"""
    import json
    sp = json.loads((DATA / "splits_yahoo.json").read_text())
    cal = p["close"].index
    cols = p["close"].columns
    F = pd.DataFrame(1.0, index=cal, columns=cols, dtype=np.float32)
    for code, evs in sp.items():
        if code not in cols or not evs:
            continue
        for e in evs:
            dt = pd.Timestamp(e["date"])
            F.loc[F.index < dt, code] *= float(e["ratio"])
    return F


def turnover_fixed(p, window=20):
    """분할 보정 거래대금(원)의 rolling mean. = adj_close × volume_raw × F_t"""
    F = split_factor_daily(p)
    raw_close = (p["close"] * F).astype(np.float32)
    to = (raw_close * p["volume"]).rolling(window, min_periods=10).mean()
    return to.astype(np.float32)


def monthly_ret(nav):
    m = nav.resample("ME").last()
    r = m.pct_change()
    r.iloc[0] = m.iloc[0] / nav.iloc[0] - 1
    return r.dropna()


def monthly_metrics(r, name=""):
    r = r.dropna()
    if len(r) < 6:
        return {"strategy": name, "n_months": len(r)}
    nav = (1 + r).cumprod()
    years = len(r) / 12.0
    cagr = nav.iloc[-1] ** (1 / years) - 1
    vol = r.std(ddof=1) * np.sqrt(12)
    sharpe = r.mean() / r.std(ddof=1) * np.sqrt(12)
    dd = nav / nav.cummax() - 1
    mdd = float(dd.min())
    return {"strategy": name, "start": r.index[0].date(), "end": r.index[-1].date(), "n_months": len(r),
            "cagr": cagr, "vol": vol, "sharpe": sharpe, "mdd": mdd, "calmar": cagr / abs(mdd) if mdd < 0 else np.nan}


def oos_monthly(nav, start="2016-01-31"):
    """v2 WF OOS와 동일한 정의: 전체 NAV의 월간수익률 중 2016-01(2016-01-31 인덱스)부터."""
    r = monthly_ret(nav)
    return r.loc[start:]


def blend_nav(nav_a, nav_b, wa, wb, rebal="monthly"):
    """두 서브포트폴리오 NAV를 wa/wb 비중으로 합성(비용은 각 NAV에 이미 반영).
    monthly: 월말에 비중을 wa/wb로 재조정, 월중 드리프트 허용."""
    common = nav_a.index.union(nav_b.index)
    a = nav_a.reindex(common).ffill()
    b = nav_b.reindex(common).ffill()
    ra = a / a.iloc[0]
    rb = b / b.iloc[0]
    if rebal != "monthly":
        return (wa * ra + wb * rb) * 1e8
    ym = common.to_period("M")
    out = pd.Series(index=common, dtype=float)
    cur = 1e8
    for p, idx in pd.Series(common, index=common).groupby(ym):
        i0 = idx.index[0]
        ra_seg = ra.loc[idx.index] / ra.loc[i0]
        rb_seg = rb.loc[idx.index] / rb.loc[i0]
        seg = cur * (wa * ra_seg + wb * rb_seg)
        out.loc[idx.index] = seg.values
        cur = float(seg.iloc[-1])
    return out


def _read_macro(name):
    fp = MACRO / f"{name}.csv"
    s = pd.read_csv(fp, index_col=0, parse_dates=True)["close"].astype(float)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def load_macro_daily(cal, lag=1):
    """한국 거래일 캘린더(cal)에 정렬하고 lag 거래일만큼 지연한 매크로 시리즈 딕셔너리."""
    names = ["SPX", "NASDAQ", "SOX", "VIX", "US10Y", "USDKRW", "DXY", "NIKKEI", "WTI", "GOLD", "COPPER", "KOSPI", "KOSDAQ"]
    out = {}
    for nm in names:
        s = _read_macro(nm).reindex(cal).ffill()
        if lag > 0:
            s = s.shift(lag)
        out[nm] = s.astype(float)
    return out


def macro_features(p, signal_dates, lag=1):
    """월말 신호일별 시장/매크로 피처 (모두 lag 거래일 지연)."""
    cal = p["close"].index
    m = load_macro_daily(cal, lag=lag)

    def ret(s, n):
        return s / s.shift(n) - 1.0

    def sma_gap(s, n):
        return s / s.rolling(n, min_periods=n // 2).mean() - 1.0

    d = {}
    for nm in ["SPX", "NASDAQ", "SOX", "NIKKEI", "WTI", "GOLD", "COPPER"]:
        d[f"{nm}_r21"] = ret(m[nm], 21)
        d[f"{nm}_r63"] = ret(m[nm], 63)
        d[f"{nm}_r252"] = ret(m[nm], 252)
        d[f"{nm}_gap200"] = sma_gap(m[nm], 200)
    d["VIX_lvl"] = m["VIX"]
    d["VIX_chg21"] = m["VIX"] / m["VIX"].shift(21) - 1.0
    d["VIX_chg63"] = m["VIX"] / m["VIX"].shift(63) - 1.0
    d["US10Y_lvl"] = m["US10Y"]
    d["US10Y_chg63"] = m["US10Y"] - m["US10Y"].shift(63)
    d["USDKRW_chg21"] = ret(m["USDKRW"], 21)
    d["USDKRW_chg63"] = ret(m["USDKRW"], 63)
    d["USDKRW_gap200"] = sma_gap(m["USDKRW"], 200)
    d["DXY_chg63"] = ret(m["DXY"], 63)
    d["DXY_gap200"] = sma_gap(m["DXY"], 200)
    rel = m["KOSPI"] / m["KOSDAQ"]
    d["KOSPI_KQ_rel63"] = rel / rel.shift(63) - 1.0
    d["KOSDAQ_r63"] = ret(m["KOSDAQ"], 63)
    df = pd.DataFrame(d)
    return df.loc[signal_dates]


def extra_at_signals(p, f, signal_dates, to_daily=None):
    """종목 확장 피처(월말 신호일만 보관). 각 피처를 daily로 계산해 sd만 슬라이스 후 버림.
    to_daily: 분할 보정 일별 거래대금(원). 주어지면 거래대금 피처에 이 값을 쓴다."""
    close, ret, vol = p["close"], p["ret"], p.get("volume")
    k2 = p["idx_k200"]["close"].pct_change()
    out = {}

    def keep(name, ser):
        out[name] = ser.loc[signal_dates].astype(np.float32)

    keep("r21", close / close.shift(21) - 1.0)
    keep("r63_21", close.shift(21) / close.shift(63) - 1.0)
    keep("mom_6_1", close.shift(21) / close.shift(126) - 1.0)

    v20 = ret.rolling(20, min_periods=15).std()
    keep("vol20", v20)
    keep("vol_ratio", v20 / f["vol252"])
    keep("vol63", ret.rolling(63, min_periods=40).std())
    keep("skew63", ret.rolling(63, min_periods=40).skew())
    keep("max21", ret.rolling(21, min_periods=15).max())

    keep("dd252", close / close.rolling(252, min_periods=120).max() - 1.0)
    keep("ma_gap50", close / close.rolling(50, min_periods=25).mean() - 1.0)
    keep("ma_gap20", close / close.rolling(20, min_periods=10).mean() - 1.0)

    if to_daily is not None:
        to20 = to_daily.rolling(20, min_periods=10).mean()
        to252 = to_daily.rolling(252, min_periods=120).mean()
    else:
        to = close * vol
        to20 = to.rolling(20, min_periods=10).mean()
        to252 = to.rolling(252, min_periods=120).mean()
        del to
    l20 = np.log(to20.where(to20 > 0))
    keep("log_to20", l20)
    keep("to_ratio", l20 - np.log(to252.where(to252 > 0)))
    del to20, l20, to252

    k2var252 = k2.rolling(252, min_periods=120).var()
    keep("beta252", ret.rolling(252, min_periods=120).cov(k2).div(k2var252, axis=0))
    k2var63 = k2.rolling(63, min_periods=40).var()
    keep("beta63", ret.rolling(63, min_periods=40).cov(k2).div(k2var63, axis=0))
    gc.collect()
    return out


def extra2_at_signals(p, f, signal_dates, to_daily=None):
    """R3 피처 확장분(Muse 제안): 고유변동성, Amihud, 하방변동성비중, vol20/60, 원달러 베타, SOX 베타(250일, 랙 적용)."""
    close, ret = p["close"], p["ret"]
    out = {}

    def keep(name, ser):
        out[name] = ser.loc[signal_dates].astype(np.float32)

    k2_ret = p["idx_k200"]["close"].pct_change()
    beta252 = ret.rolling(252, min_periods=120).cov(k2_ret).div(k2_ret.rolling(252, min_periods=120).var(), axis=0)
    resid = ret - beta252.mul(k2_ret, axis=0)
    keep("idio_vol60", resid.rolling(60, min_periods=40).std())
    del resid, beta252
    gc.collect()
    neg = ret.where(ret < 0)
    down = neg.rolling(60, min_periods=40).std()
    tot = ret.rolling(60, min_periods=40).std()
    keep("down_share60", down / tot)
    del neg, down, tot
    v20 = ret.rolling(20, min_periods=15).std()
    v63 = ret.rolling(63, min_periods=40).std()
    keep("vol20_63", v20 / v63)
    del v20, v63
    if to_daily is not None:
        am = (ret.abs() / to_daily.where(to_daily > 0)).rolling(20, min_periods=10).mean() * 1e12
        keep("amihud20", np.log1p(am.clip(lower=0)))
        del am
    cal = close.index
    m = load_macro_daily(cal, lag=1)
    for nm, col in [("USDKRW", "beta_fx252"), ("SOX", "beta_sox252")]:
        mr = m[nm].pct_change()
        cov = ret.rolling(250, min_periods=150).cov(mr)
        var = mr.rolling(250, min_periods=150).var()
        keep(col, cov.div(var, axis=0))
        del cov, var, mr
        gc.collect()
    return out


STOCK_FEATS = ["mom_12_1", "mom_6_1", "r21", "r63_21", "vol20", "vol60", "vol90", "vol_ratio", "skew63", "max21",
               "dd252", "ma_gap20", "ma_gap50", "ma_gap200", "log_to20", "to_ratio", "beta252", "beta63"]
MACRO_FEATS = ["SPX_r21", "SPX_r63", "SPX_r252", "NASDAQ_r21", "NASDAQ_r63", "SOX_r21", "SOX_r63", "SOX_r252", "SOX_gap200",
               "VIX_lvl", "VIX_chg21", "VIX_chg63", "US10Y_lvl", "US10Y_chg63", "USDKRW_chg21", "USDKRW_chg63",
               "USDKRW_gap200", "DXY_chg63", "NIKKEI_r63", "WTI_r63", "GOLD_r63", "COPPER_r63",
               "KOSPI_KQ_rel63", "KOSDAQ_r63"]


def cross_section_panel(p, f, signal_dates, macro_df, extra=None, rank_limit=200):
    """ML 학습/예측용 월간 패널: 각 신호일 유니버스 종목 × 종목피처(단면 z) + 시장피처 + 다음 달 수익률·순위."""
    if extra is None:
        extra = extra_at_signals(p, f, signal_dates)
    close = p["close"]
    sd_list = list(signal_dates)
    next_sd = {sd_list[i]: sd_list[i + 1] for i in range(len(sd_list) - 1)}
    frames = []
    extra_keys = list(extra.keys())
    for sd in sd_list:
        if sd not in next_sd:
            continue
        uni = L.universe_at(f, sd)
        if len(uni) < 50:
            continue
        raw = pd.DataFrame(index=uni)
        raw["mom_12_1"] = f["r252_21"].loc[sd, uni]
        raw["mom_6_1"] = extra["mom_6_1"].loc[sd, uni]
        raw["r21"] = extra["r21"].loc[sd, uni]
        raw["r63_21"] = extra["r63_21"].loc[sd, uni]
        raw["vol20"] = extra["vol20"].loc[sd, uni]
        raw["vol60"] = f["vol60"].loc[sd, uni]
        raw["vol90"] = f["vol90"].loc[sd, uni]
        raw["vol_ratio"] = extra["vol_ratio"].loc[sd, uni]
        raw["skew63"] = extra["skew63"].loc[sd, uni]
        raw["max21"] = extra["max21"].loc[sd, uni]
        raw["dd252"] = extra["dd252"].loc[sd, uni]
        raw["ma_gap20"] = extra["ma_gap20"].loc[sd, uni]
        raw["ma_gap50"] = extra["ma_gap50"].loc[sd, uni]
        raw["ma_gap200"] = f["ma_gap"].loc[sd, uni]
        raw["log_to20"] = extra["log_to20"].loc[sd, uni]
        raw["to_ratio"] = extra["to_ratio"].loc[sd, uni]
        raw["beta252"] = extra["beta252"].loc[sd, uni]
        raw["beta63"] = extra["beta63"].loc[sd, uni]
        for c in STOCK_FEATS:
            v = raw[c].astype(float)
            r = v.rank(ascending=True, pct=True)
            z = ((r - 0.5) * np.sqrt(12.0)).where(v.notna())
            if c in ("vol20", "vol60", "vol90", "skew63", "max21", "beta252", "beta63"):
                pass  # 원 방향 유지: 모델이 학습. (저변동 선호는 z가 낮은 쪽이 유리)
            raw[c] = z.clip(-2.5, 2.5)
        raw["sd"] = sd
        raw["code"] = uni
        raw["fwd_ret"] = (close.loc[next_sd[sd], uni].values / close.loc[sd, uni].values) - 1.0
        raw["fwd_ex"] = raw["fwd_ret"] - raw["fwd_ret"].mean()
        raw["fwd_rank"] = raw["fwd_ret"].rank(pct=True)
        for c in MACRO_FEATS:
            raw[c] = float(macro_df.loc[sd, c]) if sd in macro_df.index and pd.notna(macro_df.loc[sd, c]) else np.nan
        frames.append(raw.reset_index(drop=True))
    panel = pd.concat(frames, ignore_index=True)
    panel["year"] = panel["sd"].dt.year
    return panel
