"""교차검증: 자체 pandas 엔진(engine.py) vs vectorbt 1.2.2.

전체 패널(824종목×4,678일)에서는 이 환경 메모리 제약으로 vectorbt 내부 배열 할당이 실패하여,
2019~2021년·44종목 부분 패널에서 동일한 목표비중(5회 동일가중 리밸런스)을 두 엔진에 넣고
총수익률·MDD·일간수익률 상관을 비교한다. (수수료 0.015%, 슬리피지 0.1%, 세금 제외, 시가 실행)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import vectorbt as vbt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from engine import simulate, CostModel

close_all = pd.read_parquet(ROOT / "data" / "close.parquet")
open_raw_all = pd.read_parquet(ROOT / "data" / "open_raw.parquet")
open_ff_all = pd.read_parquet(ROOT / "data" / "open.parquet")
trad_all = pd.read_parquet(ROOT / "data" / "tradable.parquet")

close = close_all.loc["2019-01-01":"2021-12-31"].iloc[:, :50].ffill().dropna(axis=1, how="any")
cols = close.columns
open_raw = open_raw_all.loc[close.index, cols]
open_ff = open_ff_all.loc[close.index, cols].ffill()
trad = trad_all.loc[close.index, cols]

idx = [20, 150, 300, 450, 600]
w = pd.DataFrame(np.full((len(idx), len(cols)), 1 / len(cols)), index=close.index[idx], columns=cols)

S = pd.DataFrame(np.nan, index=close.index, columns=cols)
for d in w.index:
    S.loc[d] = w.loc[d].values
# vectorbt: 시가 실행을 위해 price=open_raw(ffill), close=종가 평가
pf = vbt.Portfolio.from_orders(close=close, size=S, size_type="targetpercent", price=open_raw.ffill(),
                               fees=0.00015, slippage=0.001, init_cash=1e8, cash_sharing=True, group_by=True, freq="1D")
vbt_val = pf.value()
vbt_total = vbt_val.iloc[-1] / vbt_val.iloc[0] - 1
vbt_mdd = (vbt_val / vbt_val.cummax() - 1).min()

cost = CostModel(0.00015, 0.001, None, "test")
out = simulate(w, open_raw, open_ff, close, trad, cost)
nav = out["nav"]
eng_total = nav.iloc[-1] / nav.iloc[0] - 1
eng_mdd = (nav / nav.cummax() - 1).min()

r1 = nav.pct_change().dropna()
r2 = vbt_val.pct_change().dropna()
j = pd.concat([r1, r2], axis=1).dropna()
corr = j.corr().iloc[0, 1]
res = {
    "window": f"{close.index[0].date()}~{close.index[-1].date()}",
    "n_stocks": len(cols),
    "engine_total_return": float(eng_total),
    "vbt_total_return": float(vbt_total),
    "engine_mdd": float(eng_mdd),
    "vbt_mdd": float(vbt_mdd),
    "daily_return_corr": float(corr),
    "mean_abs_daily_diff": float((j.iloc[:, 0] - j.iloc[:, 1]).abs().mean()),
    "engine_nav_start": float(nav.iloc[0]),
    "vbt_nav_start": float(vbt_val.iloc[0]),
}
pd.Series(res).to_csv(ROOT / "results" / "engine_vs_vectorbt.csv")
print(res)
