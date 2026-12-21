"""Step 5: 월말 리밸런싱 신호 계산.

리밸런스 일정:
- 신호일 t = 매월 마지막 거래일 종가. 실행 = 다음 거래일 시가.
- 성과 기간: 2010-01-04 ~ 2026-12-21 (워밍업 2008~2009 사용).

유니버스 (시점별, look-ahead 없음):
- KOSPI 보통주(현재 상장 824종목) 중 t 시점까지 250거래일 이상 시세 존재,
  t 시점 추정 시가총액(수정종가×현재 상장주식수) 상위 200종목,
  최근 20거래일 평균 거래대금 30억원 이상 & t 시점 거래정지 아님.

신호 (모두 유니버스 내 상대 순위/조건):
1) mom_12_1   : 12-1개월 모멘텀 (t-252 → t-21 수익률) 상위 40 (20%)
2) trend_200  : 200일 이동평균 상회 종목 전부 동일가중 (없으면 현금)
3) low_vol    : 최근 60일 일간수익률 변동성 하위 40
4) st_rev     : 최근 21거래일 수익률 하위 40 (단기 반전)
5) lt_rev     : 최근 36개월(756거래일, 최근 21일 제외) 수익률 하위 40 (가치 대용 장기반전)
6) value_pbr  : PBR(=종가/최근 공시 BPS) 하위 40 — Naver 연간재무가 FY2023~2025만 제공되어
                2024-04 이후만 유효.
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--topn", type=int, default=40)
ap.add_argument("--mom-lookback", type=int, default=252, help="모멘텀 룩백 거래일(12-1: 252, 6-1: 126)")
ap.add_argument("--suffix", type=str, default="", help="출력 파일 접미사(민감도 분석용)")
args = ap.parse_args()

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

close = pd.read_parquet(DATA / "close.parquet")
open_ = pd.read_parquet(DATA / "open.parquet")
raw_open = pd.read_parquet(DATA / "open_raw.parquet")
vol = pd.read_parquet(DATA / "volume.parquet")
tradable = pd.read_parquet(DATA / "tradable.parquet")
mcap = pd.read_parquet(DATA / "mcap.parquet")
ret = pd.read_parquet(DATA / "ret.parquet")

cal = close.index
ym = cal.to_period("M")
# 매월 마지막 거래일 = 신호일
month_ends = pd.Series(cal, index=ym).groupby(level=0).max()
signal_dates = pd.DatetimeIndex(month_ends.values)
# 실행일 = 다음 거래일
pos = pd.Series(np.arange(len(cal)), index=cal)
exec_dates = pd.DatetimeIndex([cal[pos[d] + 1] for d in signal_dates if pos[d] + 1 < len(cal)])
signal_dates = signal_dates[: len(exec_dates)]

# 미리 계산할 지표
sma200 = close.rolling(200, min_periods=200).mean()
r21 = close / close.shift(21) - 1
r252_21 = close.shift(21) / close.shift(args.mom_lookback) - 1
r756_21 = close.shift(21) / close.shift(756) - 1
vol60 = ret.rolling(60, min_periods=40).std()
turnover20 = (close * vol).rolling(20, min_periods=10).mean()
nobs = close.notna().cumsum()

# PBR (연간 BPS, 공시 지연 가정: 회계연도 Y 사업보고서는 Y+1년 4월 1일부터 이용 가능)
fund = pd.read_csv(DATA / "fundamentals_annual.csv", dtype={"code": str})
fund = fund[fund["fy"].astype(str).str.endswith("12") & (fund["is_consensus"] == "N")].copy()
fund["year"] = fund["fy"].astype(str).str[:4].astype(int)
bps_by_year = fund.pivot_table(index="code", columns="year", values="BPS", aggfunc="last")


def bps_panel_for_date(d):
    """d 시점에 공시되어 있다고 가정하는 최신 회계연도의 BPS 벡터.
    회계연도 Y 사업보고서는 Y+1년 4월 1일부터 이용 가능(3월 말 공시 마감)으로 보수적으로 가정.
    """
    y = d.year - 1 if d.month >= 4 else d.year - 2
    col = bps_by_year.get(y)
    if col is None:
        return pd.Series(np.nan, index=close.columns)
    return col.reindex(close.columns)


# 유니버스 구성
universe_mask = (nobs >= 250) & (turnover20 >= 3e9) & tradable
rank_mcap = mcap.where(universe_mask).rank(axis=1, ascending=False)
in_universe = (rank_mcap <= 200) & universe_mask

TOPN = args.topn


def pick_top(score: pd.Series, n=TOPN, largest=True):
    s = score.dropna()
    if len(s) == 0:
        return []
    s = s.sort_values(ascending=not largest)
    return s.index[:n].tolist()


meta_rows = []
weight_frames = {k: {} for k in ["mom_12_1", "trend_200", "low_vol", "st_rev", "lt_rev", "value_pbr", "ew_universe"]}

for k, (sd, ed) in enumerate(zip(signal_dates, exec_dates)):
    if ed < pd.Timestamp("2010-01-04"):
        continue
    u = in_universe.loc[sd]
    uni = u[u].index.tolist()
    if len(uni) < 50:
        continue
    meta_rows.append({"signal_date": sd, "exec_date": ed, "n_universe": len(uni)})
    ew = pd.Series(1.0 / len(uni), index=uni)
    weight_frames["ew_universe"][ed] = ew

    # 1) 12-1 모멘텀
    sel = pick_top(r252_21.loc[sd, uni], TOPN, largest=True)
    if sel:
        weight_frames["mom_12_1"][ed] = pd.Series(1.0 / len(sel), index=sel)
    # 2) 200일 MA 추세
    above = [c for c in uni if pd.notna(sma200.at[sd, c]) and close.at[sd, c] > sma200.at[sd, c]]
    if above:
        weight_frames["trend_200"][ed] = pd.Series(1.0 / len(above), index=above)
    # 3) 저변동성
    sel = pick_top(vol60.loc[sd, uni], TOPN, largest=False)
    if sel:
        weight_frames["low_vol"][ed] = pd.Series(1.0 / len(sel), index=sel)
    # 4) 단기 반전
    sel = pick_top(r21.loc[sd, uni], TOPN, largest=False)
    if sel:
        weight_frames["st_rev"][ed] = pd.Series(1.0 / len(sel), index=sel)
    # 5) 장기 반전 (가치 대용)
    sel = pick_top(r756_21.loc[sd, uni], TOPN, largest=False)
    if sel:
        weight_frames["lt_rev"][ed] = pd.Series(1.0 / len(sel), index=sel)
    # 6) PBR 가치
    bps = bps_panel_for_date(sd)
    pbr = close.loc[sd, uni] / bps.reindex(uni)
    pbr = pbr.replace([np.inf, -np.inf], np.nan)
    pbr = pbr[pbr > 0]
    sel = pick_top(pbr, TOPN, largest=False)
    if sel and len(sel) >= 10:
        weight_frames["value_pbr"][ed] = pd.Series(1.0 / len(sel), index=sel)

meta = pd.DataFrame(meta_rows)
for name, d in weight_frames.items():
    w = pd.DataFrame.from_dict(d, orient="index").reindex(columns=close.columns)
    w = w.fillna(0.0)
    w.index.name = "exec_date"
    w.to_parquet(DATA / f"sig_{name}{args.suffix}.parquet")
    n_sel = (w > 0).sum(axis=1)
    meta[f"n_{name}"] = n_sel.reindex(meta["exec_date"]).values
    print(f"{name}: dates={len(w)}, avg names={n_sel.mean():.1f}, first={w.index.min().date()}, last={w.index.max().date()}")

meta.to_csv(DATA / f"signal_meta{args.suffix}.csv", index=False)
print(meta.head(3).to_string())
print(meta.tail(3).to_string())
