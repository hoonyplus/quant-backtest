"""백테스트 엔진 v2 (pandas/numpy 루프) — engine.py 확장판.

engine.py와 동일한 비용·세금·체결 가정을 유지하면서 아래 옵션을 추가한다:
- 노트레이드 밴드(band_rel, band_abs): |목표비중 - 현재비중| <= max(band_abs, band_rel*max(목표,현재))면 거래하지 않음.
- 부분 조정(partial): 거래할 종목은 현재비중 + partial*(목표비중 - 현재비중)까지만 이동.
- 익스포저 오버레이(exposure): 실행일별 총 주식 노출 e_i (0~1). e<1이면 나머지는 현금(이자 0%).
  * 리밸런스일(weights.index에 있는 실행일): 목표비중 = base_w * e.
  * 비리밸런스일(exposure.index에만 있는 실행일): 종목 간 상대비중은 그대로 두고(드리프트 허용)
    총 주식 노출만 e로 맞춘다. |e - 현재노출| < min_trade면 거래 생략.

가정(engine.py와 동일):
- 신호는 신호일 종가까지의 데이터로 산출, 실행은 다음 거래일 '시가'.
- 매수: 체결가 = 시가×(1+슬리피지), 수수료 0.015%.
- 매도: 체결가 = 시가×(1-슬리피지), 수수료 0.015%, 증권거래세(매도 시, 날짜별 세율).
- 거래정지(시가 NaN 또는 거래량 0) 종목은 그날 매매 불가(목표에서 제외된 기존 보유는 다음 리밸런스까지 유지,
  신규 매수는 건너뜀).
- 현금 이자 0%. 배당 미반영(가격수익률만). 공매도·레버리지 없음.
"""
from dataclasses import dataclass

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
    """코스피 매도 증권거래세(농어촌특별세 포함) 연도별 세율 (engine.py와 동일)."""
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


def simulate(weights, open_raw, open_ff, close, tradable, cost,
             start=None, end=None, init_cash=100_000_000.0,
             exposure=None, band_rel=0.0, band_abs=0.0, partial=1.0,
             min_trade=0.0, max_weight=None, max_holdings=None):
    """weights: index=리밸런스 실행일, columns=종목, 값=목표 비중(합계 1로 정규화됨).
    exposure: index=실행일(월간 등), 값=총 주식 노출 e (기본 1.0).
    band_rel/band_abs/partial: 리밸런스일 거래 규칙.
    """
    weights = weights.copy()
    weights.index = pd.to_datetime(weights.index)
    if exposure is not None:
        exposure = exposure.copy()
        exposure.index = pd.to_datetime(exposure.index)
        exec_index = weights.index.union(exposure.index).sort_values()
    else:
        exec_index = weights.index

    cal = close.index
    if start is None:
        first_exec = exec_index.min()
    else:
        first_exec = max(pd.Timestamp(start), exec_index.min())
    last = cal.max() if end is None else pd.Timestamp(end)
    exec_dates = [d for d in exec_index if d >= first_exec and d <= last]
    seg_end = {exec_dates[i]: (exec_dates[i + 1] if i + 1 < len(exec_dates) else last + pd.Timedelta(days=1))
               for i in range(len(exec_dates))}

    col_all = close.columns
    cash = init_cash
    shares = pd.Series(dtype=float)
    nav_parts = []
    trades = []
    rebal_rows = []

    base_w = pd.Series(dtype=float)     # 정규화된(합계 1) 목표 구성
    cur_e = 1.0                         # 직전 목표 노출
    w_keys = set(weights.index)

    for ed in exec_dates:
        seg_dates = cal[(cal >= ed) & (cal < seg_end[ed])]
        if len(seg_dates) == 0:
            continue
        px_open = open_ff.loc[ed]
        px_open_raw = open_raw.loc[ed]
        tr_mask = tradable.loc[ed]

        cur_val = shares * px_open.reindex(shares.index) if len(shares) else pd.Series(dtype=float)
        equity_val = float(cur_val.sum())
        total_open = cash + equity_val
        if total_open <= 0:
            continue
        cur_w = (cur_val / total_open) if equity_val > 0 else pd.Series(dtype=float)

        is_rebal = ed in w_keys
        if is_rebal:
            row = weights.loc[ed]
            row = row[row > 0].astype(float)
            if row.sum() <= 0:
                base_w = pd.Series(dtype=float)
            else:
                base_w = row / row.sum()
                if max_weight is not None and max_weight < 1.0:
                    base_w = _cap_weights(base_w, max_weight)
        e_target = 1.0
        if exposure is not None and ed in exposure.index:
            e_target = float(exposure.loc[ed])

        if is_rebal or (len(base_w) == 0):
            # 리밸런스일(또는 구성이 아직 없는 첫 실행일): 목표비중 = base_w * e
            tgt_w = base_w * e_target if len(base_w) else pd.Series(dtype=float)
            # 부분조정/밴드가 없는 경우: 그대로 tgt_w
            if band_rel <= 0 and band_abs <= 0 and partial >= 1.0:
                w_exec = tgt_w
            else:
                codes = set(tgt_w.index) | set(shares.index)
                vals = {}
                for code in codes:
                    cw = float(cur_w.get(code, 0.0)) if code in cur_w.index else 0.0
                    tw = float(tgt_w.get(code, 0.0))
                    diff = abs(tw - cw)
                    thresh = max(band_abs, band_rel * max(tw, cw))
                    if diff <= thresh + 1e-12:
                        vals[code] = cw
                    else:
                        vals[code] = cw + partial * (tw - cw)
                w_exec = pd.Series(vals)
            cur_e = e_target
        else:
            # 익스포저만 조정하는 날: 상대비중 유지, 총 노출만 e로
            if abs(e_target - cur_e) < min_trade or equity_val <= 0:
                w_exec = cur_w.copy()
            else:
                cur_exposure = equity_val / total_open
                if cur_exposure <= 0:
                    w_exec = base_w * e_target
                else:
                    w_exec = cur_w * (e_target / cur_exposure)
                cur_e = e_target

        w_exec = w_exec[w_exec > 1e-12]
        if max_holdings is not None and len(w_exec) > max_holdings:
            keep = w_exec.sort_values(ascending=False).index[:max_holdings]
            w_exec = w_exec.reindex(keep).fillna(0.0)
        if w_exec.sum() > 1.0:
            w_exec = w_exec / w_exec.sum()

        target_codes = w_exec.index.tolist()

        # 1) 매도
        sells = []
        for code in shares.index:
            tgt_val = float(w_exec.get(code, 0.0)) * total_open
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

        # 2) 매수
        buys = []
        buy_need = {}
        for code in target_codes:
            tgt_val = float(w_exec[code]) * total_open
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

        traded = sum(t["gross"] for t in trades if t["date"] == ed)
        pre_eff = (float(cur_w.sum()) ** 2 / float((cur_w ** 2).sum())) if len(cur_w) and float((cur_w ** 2).sum()) > 0 else 0.0
        rebal_rows.append({"date": ed, "turnover": traded / (2 * total_open) if total_open > 0 else 0.0,
                           "n_hold": len([c for c in shares.index if shares[c] > 0]), "n_target": len(target_codes),
                           "total_open": total_open, "n_buy": len(buys), "n_sell": len(sells),
                           "exposure": e_target if (is_rebal or exposure is not None) else np.nan,
                           "is_rebal": bool(is_rebal),
                           "pre_eff_n": pre_eff, "cash_after": (cash / total_open) if total_open > 0 else 0.0})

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


def _cap_weights(w: pd.Series, cap: float) -> pd.Series:
    """단일 종목 상한: 초과분을 비상한 종목에 비례 재분배(반복).

    v4 R5 버그 수정: 이전 구현은 `capped`가 전부 False에서 시작해 첫 반복의
    `w[capped]`가 빈 Series → excess=0 → 즉시 break(루프 무력화)하고,
    clip 후 재정규화만 해 실효 상한이 cap보다 커졌다(예: cap 0.30 → 최대 0.399).
    이제는 상한 초과 종목을 찾아 cap으로 고정하고 초과분을 나머지에 비례 재분배하는
    반복을 수렴할 때까지 수행, 최종 비중 합=1, 모든 비중 ≤ cap을 보장한다.
    """
    w = w[w > 0].astype(float)
    if len(w) == 0:
        return w
    w = w / w.sum()
    if len(w) * cap < 1.0:  # 이론적으로 불가한 cap이면 균등배분
        return pd.Series(1.0 / len(w), index=w.index)
    for _ in range(100):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        free = ~over
        if not free.any():
            break
        free_sum = float(w[free].sum())
        if free_sum <= 0:
            break
        w[free] = w[free] + excess * w[free] / free_sum
    return w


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
