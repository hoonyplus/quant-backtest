"""Step 4: 종목별 일봉 CSV → 정렬된 가격/거래량/시총 패널(parquet) 생성.

- 캘린더: KOSPI 지수 거래일(2008-01-02~2026-12-21; 워밍업 2008~2009 + 본 구간 2010~2026).
- 종가: 거래정지/결측일은 직전 종가로 forward-fill (수익률 0 처리).
- 시가: 결측(거래정지)일은 NaN 유지 → 실행 불가일로 취급.
- 시가총액 추정: 수정종가 × 현재(2026-12-21) 상장주식수. 액면분할은 수정주가에 반영되어 있으나,
  증자·자사주 소각 등 주식수 변동은 반영되지 않는 근사치(README에 한계 명시).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "prices"
DATA = ROOT / "data"

CACHE_PRE = ROOT / "cache" / "prices_pre"

def load_prices(sym):
    parts = []
    for d in (CACHE_PRE, CACHE):
        p = d / f"{sym}.csv"
        if p.exists():
            parts.append(pd.read_csv(p, parse_dates=["date"]))
    return pd.concat(parts, ignore_index=True).sort_values("date").drop_duplicates("date", keep="last").set_index("date")

kospi = load_prices("KOSPI")
cal = kospi.index
uni = pd.read_csv(DATA / "universe_kospi_common.csv", dtype={"code": str}).set_index("code")
codes = uni.index.tolist()

close, open_, high, low, vol = {}, {}, {}, {}, {}
first_date, last_date, nobs = {}, {}, {}
for c in codes:
    p = CACHE / f"{c}.csv"
    if not p.exists():
        continue
    df = load_prices(c)
    close[c] = df["close"].reindex(cal)
    open_[c] = df["open"].reindex(cal)
    high[c] = df["high"].reindex(cal)
    low[c] = df["low"].reindex(cal)
    vol[c] = df["volume"].reindex(cal)
    first_date[c] = df.index.min()
    last_date[c] = df.index.max()
    nobs[c] = len(df)

close = pd.DataFrame(close, index=cal)
open_ = pd.DataFrame(open_, index=cal)
vol = pd.DataFrame(vol, index=cal).fillna(0.0)
# 거래정지일(open=0 또는 close=0): 종가 ffill 전에 0을 NaN 처리
for m in (close, open_):
    m.replace(0, np.nan, inplace=True)
close_ff = close.ffill()
open_ff = open_.ffill()
# 거래 가능 여부: 해당일 거래량 > 0 이고 시가 존재
tradable = (vol > 0) & open_.notna()
# 시가총액
shares = uni["shares_est"].reindex(close_ff.columns)
mcap = close_ff.mul(shares, axis=1)
ret = close_ff.pct_change(fill_method=None)
# 첫 상장일 이전 NaN 유지
ret = ret.where(close_ff.notna().cummax(), np.nan)

meta = pd.DataFrame({
    "name": uni["name"],
    "shares_est": shares,
    "first_date": pd.Series(first_date),
    "last_date": pd.Series(last_date),
    "nobs": pd.Series(nobs),
    "current_mcap_100m_krw": uni["marketValue_100m_krw"],
})
meta.to_csv(DATA / "panel_meta.csv", encoding="utf-8-sig")

close_ff.to_parquet(DATA / "close.parquet")
open_ff.to_parquet(DATA / "open.parquet")
open_.to_parquet(DATA / "open_raw.parquet")
vol.to_parquet(DATA / "volume.parquet")
tradable.to_parquet(DATA / "tradable.parquet")
mcap.to_parquet(DATA / "mcap.parquet")
ret.to_parquet(DATA / "ret.parquet")
kospi[["open", "high", "low", "close", "volume"]].to_parquet(DATA / "index_KOSPI.parquet")
load_prices("KPI200")[["open", "high", "low", "close", "volume"]].to_parquet(DATA / "index_KOSPI200.parquet")
load_prices("KOSDAQ")[["open", "high", "low", "close", "volume"]].to_parquet(DATA / "index_KOSDAQ.parquet")

print("panel shape", close_ff.shape, "dates", cal.min().date(), cal.max().date())
print("stocks with data ending before 2026:", (meta["last_date"] < cal.max()).sum())
print(meta[meta["last_date"] < cal.max()][["name", "first_date", "last_date", "nobs"]].head(20).to_string())
print("NaN close counts (top 5):")
print(close_ff.isna().mean().sort_values(ascending=False).head(5))
