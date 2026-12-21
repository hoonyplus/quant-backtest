"""Step 6: 신호별·조합별 백테스트 실행 (비용 전/후), 벤치마크, 결과 저장."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from engine import CostModel, NO_COST, kospi_tax_rate, simulate, metrics, yearly_returns, monthly_returns

DATA = ROOT / "data"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

close = pd.read_parquet(DATA / "close.parquet")
open_ff = pd.read_parquet(DATA / "open.parquet")
open_raw = pd.read_parquet(DATA / "open_raw.parquet")
tradable = pd.read_parquet(DATA / "tradable.parquet")
idx_kospi = pd.read_parquet(DATA / "index_KOSPI.parquet")
idx_k200 = pd.read_parquet(DATA / "index_KOSPI200.parquet")

BT_START = "2010-01-04"
BT_END = "2026-12-21"
NET = CostModel(tax_fn=kospi_tax_rate)
GROSS = NO_COST

SIGNALS = ["mom_12_1", "trend_200", "low_vol", "st_rev", "lt_rev", "value_pbr"]
W = {s: pd.read_parquet(DATA / f"sig_{s}.parquet") for s in SIGNALS}
W["ew_universe"] = pd.read_parquet(DATA / "sig_ew_universe.parquet")

combo_ew = None
for s in ["mom_12_1", "trend_200", "low_vol", "st_rev", "lt_rev"]:
    ws = W[s]
    combo_ew = ws if combo_ew is None else combo_ew.add(ws, fill_value=0.0)
# 모든 5개 신호가 존재하는 날짜만 사용(2011-02~)
valid_dates = None
for s in ["mom_12_1", "trend_200", "low_vol", "st_rev", "lt_rev"]:
    d = set(W[s].index[(W[s] > 0).sum(axis=1) > 0])
    valid_dates = d if valid_dates is None else valid_dates & d
combo_ew = combo_ew.loc[sorted(valid_dates)]
combo_ew = combo_ew.div(combo_ew.sum(axis=1), axis=0)
W["combo_ew5"] = combo_ew

results = {}
curves = {}
tables = []


def run(name, weights, cost, start=BT_START):
    out = simulate(weights, open_raw, open_ff, close, tradable, cost, start=start, end=BT_END)
    nav = out["nav"]
    m = metrics(nav)
    tr = out["trades"]
    rb = out["rebal"]
    m["avg_turnover_m"] = rb["turnover"].mean() if len(rb) else np.nan
    m["ann_turnover"] = m["avg_turnover_m"] * 12
    m["commission_total_pct"] = tr["commission"].sum() / 1e8 * 100 if len(tr) else 0.0
    m["tax_total_pct"] = tr["tax"].sum() / 1e8 * 100 if len(tr) else 0.0
    m["slippage_total_pct"] = tr["slippage_cost"].sum() / 1e8 * 100 if len(tr) else 0.0
    m["strategy"] = name
    m["cost_model"] = cost.label
    m["avg_holdings"] = rb["n_hold"].mean() if len(rb) else np.nan
    results[(name, cost.label)] = m
    curves[(name, cost.label)] = nav / nav.iloc[0]
    return out


# 1) 신호별·벤치마크
outs = {}
for name in ["mom_12_1", "trend_200", "low_vol", "st_rev", "lt_rev", "value_pbr", "combo_ew5", "ew_universe"]:
    outs[(name, "net")] = run(name, W[name], NET)
    outs[(name, "gross")] = run(name, W[name], GROSS)

# 2) 벤치마크 지수 (비용 없음; 지수는 수정주가 지수)
for nm, idx in [("KOSPI", idx_kospi), ("KOSPI200", idx_k200)]:
    nav = idx["close"].loc[BT_START:BT_END]
    nav = nav / nav.iloc[0] * 1e8
    m = metrics(nav)
    m.update({"strategy": nm, "cost_model": "index", "avg_turnover_m": 0.0, "ann_turnover": 0.0,
              "commission_total_pct": 0.0, "tax_total_pct": 0.0, "slippage_total_pct": 0.0, "avg_holdings": np.nan})
    results[(nm, "index")] = m
    curves[(nm, "index")] = nav / nav.iloc[0]

# 3) 리스크패리티 조합 (신호별 최근 252일 변동성 역수 가중; 워크포워드)
vol_signals = ["mom_12_1", "trend_200", "low_vol", "st_rev", "lt_rev"]
signal_daily = {s: curves[(s, "net")].pct_change() for s in vol_signals}
rp_rows = []
rp_weights = {}
all_dates = sorted(set.intersection(*[set(W[s].index) for s in vol_signals]))
for ed in all_dates:
    pos = close.index.get_indexer([ed])[0]
    if pos < 252:
        continue
    hist = close.index[pos - 252:pos]  # 실행일 전날까지 252거래일
    vols = {}
    for s in vol_signals:
        r = signal_daily[s].reindex(hist).dropna()
        if len(r) >= 60 and r.std() > 0:
            vols[s] = r.std() * np.sqrt(252)
    if len(vols) < 3:
        continue
    inv = {s: 1 / v for s, v in vols.items()}
    tot = sum(inv.values())
    wts = {s: inv[s] / tot for s in inv}
    w = None
    for s, wt in wts.items():
        part = W[s].loc[ed] * wt
        w = part if w is None else w.add(part, fill_value=0.0)
    w = w[w > 0]
    rp_weights[ed] = w
    rp_rows.append({"date": ed, **{f"w_{s}": wts.get(s, 0.0) for s in vol_signals}})
W["combo_rp"] = pd.DataFrame.from_dict(rp_weights, orient="index").fillna(0.0)
pd.DataFrame(rp_rows).to_csv(RES / "combo_rp_signal_weights.csv", index=False)
outs[("combo_rp", "net")] = run("combo_rp", W["combo_rp"], NET)
outs[("combo_rp", "gross")] = run("combo_rp", W["combo_rp"], GROSS)

# 저장
mdf = pd.DataFrame(results.values())
mdf = mdf[["strategy", "cost_model", "start", "end", "total_return", "cagr", "vol", "sharpe", "mdd", "calmar",
           "avg_turnover_m", "ann_turnover", "commission_total_pct", "tax_total_pct", "slippage_total_pct",
           "avg_holdings", "terminal_nav", "n_days"]]
mdf.to_csv(RES / "metrics_full.csv", index=False)

# 연도별 수익률
yr = {}
for k, nav in curves.items():
    yr[f"{k[0]}|{k[1]}"] = yearly_returns(nav)
yrd = pd.DataFrame(yr)
yrd.to_csv(RES / "yearly_returns.csv")

# 월간 수익률(워크포워드용)
mr = {}
for k, nav in curves.items():
    mr[f"{k[0]}|{k[1]}"] = monthly_returns(nav)
mrd = pd.DataFrame(mr)
mrd.to_csv(RES / "monthly_returns.csv")

# 에쿼티 커브
eq = pd.DataFrame(curves)
eq.to_csv(RES / "equity_curves.csv")

# 회전율/체결 요약
turn = mdf[["strategy", "cost_model", "avg_turnover_m", "ann_turnover", "avg_holdings"]]
turn.to_csv(RES / "turnover_summary.csv", index=False)

with pd.option_context("display.width", 250, "display.max_columns", 50):
    print(mdf.sort_values(["cost_model", "cagr"], ascending=[True, False]).to_string(index=False))
print("\n=== Yearly (net) ===")
cols = [c for c in yrd.columns if c.endswith("|net") or c in ("KOSPI|index", "KOSPI200|index")]
print((yrd[cols] * 100).round(1).to_string())
