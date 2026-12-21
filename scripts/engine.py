"""백테스트 엔진 (pandas/numpy 루프) — 월간 리밸런스 롱온리 포트폴리오.

가정:
- 신호는 신호일 종가까지의 데이터로 산출, 실행은 다음 거래일 '시가'.
- 매수: 체결가 = 시가×(1+슬리피지), 수수료 0.015%.
- 매도: 체결가 = 시가×(1-슬리피지), 수수료 0.015%, 증권거래세(매도 시, 날짜별 세율).
- 거래정지(시가 NaN 또는 거래량 0) 종목은 그날 매매 불가(목표에서 제외된 기존 보유는 다음 리밸런스까지 유지,
  신규 매수는 건너뜀).
- 현금 이자 0%. 배당 미반영(가격수익률만). 공매도·레버리지 없음.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class CostModel:
    commission: float = 0.00015      # 편도 0.015%
    slippage: float = 0.001          # 편도 0.1%
    tax_fn: object = None            # callable(date) -> 매도 세율
    label: str = "net"

    def tax(self, d):
        return float(self.tax_fn(d)) if self.tax_fn is not None else 0.0


def kospi_tax_rate(d):
    """코스피 매도 증권거래세(농어촌특별세 포함) 연도별 세율.
    출처: 기재부 세법 시행령 개정(2019-06-03 0.30→0.25%), 2021 0.23%, 2023 0.20%,
          2024 0.18%, 2025 0.15%, 2025-12-29 매도분부터 0.20%(거래세 0.05+농특세 0.15).
    """
    d = pd.Timestamp(d)
    if d < pd.Timestamp("2019-06-03"):
        return 0.0030
    if d < pd.Timestamp("2021-01-01"):
        return 0.0025
    if d < pd.Timestamp("2023-01-01"):
        return 0.0023
    if d < pd.Timestamp("2024-01-01"):
        return 0.0020
    if d < pd.Timestamp("2025-01-01"):
        return 0.0018
    if d < pd.Timestamp("2025-12-29"):
        return 0.0015
    return 0.0020


NO_COST = CostModel(0.0, 0.0, None, "gross")


def simulate(weights: pd.DataFrame, open_raw: pd.DataFrame, open_ff: pd.DataFrame,
             close: pd.DataFrame, tradable: pd.DataFrame, cost: CostModel,
             start=None, end=None, init_cash=100_000_000.0):
    """weights: index=실행일(exec date), columns=종목, 값=목표 비중(합계<=1)."""
    weights = weights.copy()
    weights.index = pd.to_datetime(weights.index)
    cal = close.index
    first_exec = weights.index.min() if start is None else max(pd.Timestamp(start), weights.index.min())
    last = cal.max() if end is None else pd.Timestamp(end)
    exec_dates = [d for d in weights.index if d >= first_exec and d <= last]
    # 각 실행일의 다음 실행일(구간 종료, exclusive)
    seg_end = {exec_dates[i]: (exec_dates[i + 1] if i + 1 < len(exec_dates) else last + pd.Timedelta(days=1))
               for i in range(len(exec_dates))}

    cash = init_cash
    shares = pd.Series(dtype=float)  # code -> shares
    nav_parts = []
    trades = []
    rebal_rows = []

    for ed in exec_dates:
        seg_dates = cal[(cal >= ed) & (cal < seg_end[ed])]
        if len(seg_dates) == 0:
            continue
        # 실행일 시가 기준 평가
        px_open = open_ff.loc[ed]
        px_open_raw = open_raw.loc[ed]
        tr_mask = tradable.loc[ed]
        cur_val = shares * px_open.reindex(shares.index) if len(shares) else pd.Series(dtype=float)
        total_open = cash + cur_val.sum()
        w = weights.loc[ed]
        w = w[w > 0].astype(float)
        if w.sum() > 1:
            w = w / w.sum()
        target_codes = w.index.tolist()

        # 1) 매도: 목표 비중 축소/제외 종목 (거래 가능한 경우만)
        sells = []
        for code in shares.index:
            tgt_val = w.get(code, 0.0) * total_open
            cur_v = shares[code] * px_open.get(code, np.nan)
            if not np.isfinite(cur_v):
                continue
            if cur_v > tgt_val + 1e-6 and bool(tr_mask.get(code, False)) and np.isfinite(px_open_raw.get(code, np.nan)) and px_open_raw.get(code, 0) > 0:
                sell_val_target = cur_v - tgt_val
                sell_shares = min(shares[code], sell_val_target / px_open[code])
                fill = px_open[code] * (1 - cost.slippage)
                gross = sell_shares * fill
                comm = gross * cost.commission
                tax = gross * cost.tax(ed)
                cash += gross - comm - tax
                shares[code] -= sell_shares
                sells.append(code)
                trades.append({"date": ed, "code": code, "side": "SELL", "shares": sell_shares, "gross": gross,
                               "commission": comm, "tax": tax, "slippage_cost": sell_shares * px_open[code] * cost.slippage})
                if shares[code] <= 1e-9:
                    shares = shares.drop(code)
            elif tgt_val == 0 and code not in w.index and bool(tr_mask.get(code, False)) is False:
                pass  # 거래정지로 매도 불가 → 유지

        # 2) 매수: 목표 비중 확대 종목 (거래 가능한 경우만; 현금 한도)
        buys = []
        buy_need = {}
        for code in target_codes:
            tgt_val = w[code] * total_open
            cur_v = (shares[code] if code in shares.index else 0.0) * px_open.get(code, np.nan)
            if not np.isfinite(cur_v):
                cur_v = 0.0
            need = tgt_val - cur_v
            if need > 1e-6 and bool(tr_mask.get(code, False)) and np.isfinite(px_open_raw.get(code, np.nan)) and px_open_raw.get(code, 0) > 0:
                buy_need[code] = need
        total_need = sum(buy_need.values())
        if total_need > 0:
            scale = min(1.0, cash / total_need) if total_need > cash else 1.0
            for code, need in buy_need.items():
                budget = need * scale
                fill = px_open[code] * (1 + cost.slippage)
                gross_shares = budget / (fill * (1 + cost.commission))
                gross = gross_shares * fill
                comm = gross * cost.commission
                if gross + comm > cash:
                    gross = cash / (1 + cost.commission)
                    gross_shares = gross / fill
                    comm = gross * cost.commission
                cash -= gross + comm
                shares[code] = shares.get(code, 0.0) + gross_shares
                buys.append(code)
                trades.append({"date": ed, "code": code, "side": "BUY", "shares": gross_shares, "gross": gross,
                               "commission": comm, "tax": 0.0, "slippage_cost": gross_shares * px_open[code] * cost.slippage})

        # 회전율: (매수+매도)/2 / 직전 NAV(전일 종가 기준) 또는 total_open
        traded = sum(t["gross"] for t in trades if t["date"] == ed)
        rebal_rows.append({"date": ed, "turnover": traded / (2 * total_open) if total_open > 0 else 0.0,
                           "n_hold": len([c for c in shares.index if shares[c] > 0]), "n_target": len(target_codes),
                           "total_open": total_open, "n_buy": len(buys), "n_sell": len(sells)})

        # 구간 NAV
        seg_close = close.loc[seg_dates]
        if len(shares):
            held = shares.reindex(seg_close.columns).fillna(0.0)
            seg_val = seg_close.mul(held, axis=1).sum(axis=1) + cash
        else:
            seg_val = pd.Series(cash, index=seg_dates)
        nav_parts.append(seg_val)

    nav = pd.concat(nav_parts)
    nav = nav[~nav.index.duplicated(keep="first")].sort_index()
    trades_df = pd.DataFrame(trades)
    rebal_df = pd.DataFrame(rebal_rows).set_index("date")
    return {"nav": nav, "trades": trades_df, "rebal": rebal_df}


def metrics(nav: pd.Series):
    nav = nav.dropna()
    r = nav.pct_change().dropna()
    n = len(r)
    if n < 2:
        return {}
    years = n / 252.0
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1
    vol = r.std() * np.sqrt(252)
    sharpe = (r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan
    cummax = nav.cummax()
    dd = nav / cummax - 1
    mdd = dd.min()
    calmar = cagr / abs(mdd) if mdd < 0 else np.nan
    return {
        "total_return": nav.iloc[-1] / nav.iloc[0] - 1,
        "cagr": cagr,
        "vol": vol,
        "sharpe": sharpe,
        "mdd": mdd,
        "calmar": calmar,
        "n_days": n,
        "start": nav.index[0],
        "end": nav.index[-1],
        "terminal_nav": nav.iloc[-1] / nav.iloc[0],
    }


def yearly_returns(nav: pd.Series):
    nav = nav.dropna()
    ye = nav.resample("YE").last()
    ys = nav.resample("YE").first()
    # 전년도 말 대비
    prev = ye.shift(1)
    prev.iloc[0] = nav.iloc[0]
    # 첫 해는 시작값: 첫 거래일 전날 없음 → 첫날 NAV 기준
    out = ye / prev - 1
    out.index = out.index.year
    return out


def monthly_returns(nav: pd.Series):
    nav = nav.dropna()
    m = nav.resample("ME").last()
    first = pd.Series([nav.iloc[0]], index=[nav.index[0]])
    s = pd.concat([first, m])
    r = s.pct_change().dropna()
    r.index = r.index.to_period("M")
    return r[~r.index.duplicated(keep="last")]
