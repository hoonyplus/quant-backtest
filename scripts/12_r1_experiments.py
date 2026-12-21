"""Round 1 개선 실험 — 사전 등록 행렬 (Muse 합의안).

사전 등록(실행 전 고정):
- A1: 시총가중 코어, 월간 리밸런스 (무상한, 밴드 없음) — sanity check
- A2: 시총가중 코어, 분기 리밸런스 (3·6·9·12월 말 신호, 무상한, 밴드 없음) — 판정 기준: KOSPI200 대비 CAGR -1.5%p 이내
- B1: A2 + 3팩터 z 틸트 λ=0.3, 분기 + 노트레이드 밴드(band_rel=0.2, band_abs=0.0005)
- B2: A2 + 3팩터 z 틸트 λ=0.5, 분기 + 같은 밴드
- C1: B1 + 레짐/변동성 타겟팅 오버레이(월간 노출 e; vol target 15%, floor 0.3, 추세게이트 상한 0.5, 월 변화 ±0.2, 0.05 미만 생략)
- C2: B2 + 같은 오버레이
- D : 동일가중 멀티팩터(3팩터 z 평균, 진입 Top30/이탈 Top60 버퍼), 분기, 부분조정 0.5 (대조군)

민감도(별도 표기):
- B1_band20bp: 밴드 band_abs=0.002 (Muse 원안 0.2%p)
- B1_cap20: 단일종목 상한 20%, B1_cap30: 상한 30%
- 슬리피지 2배(0.2%) 스트레스: A2, B1, B2, C1, C2, D

출력: results/r1_metrics.csv, results/r1_subperiod.csv, results/r1_stress.csv, results/r1_equity.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
from engine import CostModel, NO_COST, kospi_tax_rate, metrics as metrics_v1  # noqa: E402

RES = ROOT / "results"
p = L.load_panels()
f = L.build_features(p)
L.attach_mcap(f, p["mcap"])
close = p["close"]

signal_dates, exec_dates = L.calendar(close)
# 본 구간만
pairs = [(sd, ed) for sd, ed in zip(signal_dates, exec_dates) if ed >= pd.Timestamp(L.BT_START)]
q_pairs = [(sd, ed) for sd, ed in pairs if sd.month in (3, 6, 9, 12)]

# ---------- 레짐 노출 (월간) ----------
reg = L.regime_exposure(f, signal_dates, exec_dates)
exposure = reg["e"]
print("regime exposure stats:", exposure.describe().round(3).to_dict())

# ---------- 비중 생성 ----------
def cap_rows(pairs_):
    rows = {}
    for sd, ed in pairs_:
        uni = L.universe_at(f, sd)
        if len(uni) < 50:
            continue
        rows[ed] = L.cap_weights(f, sd, uni)
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def tilt_rows(pairs_, lam, max_weight=None):
    rows = {}
    for sd, ed in pairs_:
        uni = L.universe_at(f, sd)
        if len(uni) < 50:
            continue
        z = L.factor_z(f, sd, uni)
        if z.notna().sum() < 30:
            continue
        rows[ed] = L.cap_weights(f, sd, uni, z=z, lam=lam, max_weight=max_weight)
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def ew_multifactor_rows(pairs_, entry=30, exit_=60):
    rows = {}
    prev = []
    for sd, ed in pairs_:
        uni = L.universe_at(f, sd)
        if len(uni) < 50:
            continue
        z = L.factor_z(f, sd, uni).dropna()
        if len(z) < 30:
            continue
        rank = z.rank(ascending=False, method="first")
        keep = [c for c in prev if c in uni and rank.get(c, 9999) <= exit_]
        add_pool = rank[(rank <= entry)].index.tolist()
        sel = keep + [c for c in add_pool if c not in keep]
        if len(sel) < entry:
            for c in rank.index.tolist():
                if c not in sel:
                    sel.append(c)
                if len(sel) >= entry:
                    break
        if len(sel) > exit_:
            sel = sorted(sel, key=lambda c: rank.get(c, 9999))[:exit_]
        rows[ed] = pd.Series(1.0 / len(sel), index=sel)
        prev = sel
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


W = {
    "A1_capw_M": cap_rows(pairs),
    "A2_capw_Q": cap_rows(q_pairs),
    "B1_tilt03_Q_band": tilt_rows(q_pairs, 0.3),
    "B2_tilt05_Q_band": tilt_rows(q_pairs, 0.5),
    "C1_tilt03_regime": tilt_rows(q_pairs, 0.3),
    "C2_tilt05_regime": tilt_rows(q_pairs, 0.5),
    "D_ewmf_30_60_partial": ew_multifactor_rows(q_pairs),
    "S_B1_band20bp": tilt_rows(q_pairs, 0.3),
    "S_B1_cap20": tilt_rows(q_pairs, 0.3, max_weight=0.20),
    "S_B1_cap30": tilt_rows(q_pairs, 0.3, max_weight=0.30),
}
for k, w in W.items():
    print(k, w.shape, "avg names", round((w > 0).sum(axis=1).mean(), 1))

NET = CostModel(tax_fn=kospi_tax_rate, label="net")
STRESS = CostModel(0.00015, 0.002, kospi_tax_rate, "net_slip2x")

BASE_CFG = {
    "A1_capw_M": dict(exposure=None, band_rel=0.0, band_abs=0.0, partial=1.0),
    "A2_capw_Q": dict(exposure=None, band_rel=0.0, band_abs=0.0, partial=1.0),
    "B1_tilt03_Q_band": dict(exposure=None, band_rel=0.2, band_abs=0.0005, partial=1.0),
    "B2_tilt05_Q_band": dict(exposure=None, band_rel=0.2, band_abs=0.0005, partial=1.0),
    "C1_tilt03_regime": dict(exposure=exposure, band_rel=0.2, band_abs=0.0005, partial=1.0, min_trade=0.05),
    "C2_tilt05_regime": dict(exposure=exposure, band_rel=0.2, band_abs=0.0005, partial=1.0, min_trade=0.05),
    "D_ewmf_30_60_partial": dict(exposure=None, band_rel=0.0, band_abs=0.0, partial=0.5),
    "S_B1_band20bp": dict(exposure=None, band_rel=0.2, band_abs=0.002, partial=1.0),
    "S_B1_cap20": dict(exposure=None, band_rel=0.2, band_abs=0.0005, partial=1.0, max_weight=0.20),
    "S_B1_cap30": dict(exposure=None, band_rel=0.2, band_abs=0.0005, partial=1.0, max_weight=0.30),
}

metrics_rows = []
sub_rows = []
equity = {}

for name, w in W.items():
    cfg = BASE_CFG[name]
    out_n, m = L.run_bt(w, p, cost=NET, **cfg)
    out_g, mg = L.run_bt(w, p, cost=NO_COST, **cfg)
    m["strategy"] = name
    m["cagr_gross"] = mg["cagr"]
    m["cost_drag"] = mg["cagr"] - m["cagr"]
    m["cost_krw_pct_init"] = (m["commission_krw"] + m["tax_krw"] + m["slippage_krw"]) / 1e8 * 100
    metrics_rows.append(m)
    equity[name] = out_n["nav"] / out_n["nav"].iloc[0]
    sp = L.subperiod_metrics(out_n["nav"])
    for k, v in sp.items():
        sub_rows.append({"strategy": name, "period": k, **v})

# 벤치마크
for nm, key in [("KOSPI200", "idx_k200"), ("KOSPI", "idx_kospi")]:
    nav = L.idx_nav(p, key)
    m = metrics_v1(nav)
    m.update({"strategy": nm, "cagr_gross": m["cagr"], "cost_drag": 0.0, "ann_turnover": 0.0,
              "avg_holdings": np.nan, "n_rebal": 0, "cost_krw_pct_init": 0.0})
    metrics_rows.append(m)
    equity[nm] = nav / nav.iloc[0]
    for k, v in L.subperiod_metrics(nav).items():
        sub_rows.append({"strategy": nm, "period": k, **v})

# 동일가중 유니버스(기존 1차 결과, 비용 후) 재실행 대조
W_ew = pd.read_parquet(ROOT / "data" / "sig_ew_universe.parquet")
out_ew, m = L.run_bt(W_ew, p, cost=NET, band_rel=0.0, band_abs=0.0, partial=1.0)
out_ewg, meg = L.run_bt(W_ew, p, cost=NO_COST, band_rel=0.0, band_abs=0.0, partial=1.0)
m["strategy"] = "EW_universe(1차)"
m["cagr_gross"] = meg["cagr"]
m["cost_drag"] = meg["cagr"] - m["cagr"]
m["cost_krw_pct_init"] = (m["commission_krw"] + m["tax_krw"] + m["slippage_krw"]) / 1e8 * 100
metrics_rows.append(m)
for k, v in L.subperiod_metrics(out_ew["nav"]).items():
    sub_rows.append({"strategy": "EW_universe(1차)", "period": k, **v})

mdf = pd.DataFrame(metrics_rows)
cols = ["strategy", "cagr_gross", "cagr", "cost_drag", "vol", "sharpe", "mdd", "calmar",
        "ann_turnover", "avg_holdings", "n_rebal", "cost_krw_pct_init", "commission_krw", "tax_krw", "slippage_krw"]
mdf = mdf[cols].copy()
mdf.to_csv(RES / "r1_metrics.csv", index=False)
subdf = pd.DataFrame(sub_rows)
subdf.to_csv(RES / "r1_subperiod.csv", index=False)
pd.DataFrame(equity).to_csv(RES / "r1_equity.csv")

# ---------- 슬리피지 2배 스트레스 ----------
stress_rows = []
for name in ["A2_capw_Q", "B1_tilt03_Q_band", "B2_tilt05_Q_band", "C1_tilt03_regime", "C2_tilt05_regime", "D_ewmf_30_60_partial"]:
    cfg = BASE_CFG[name]
    out_s, ms = L.run_bt(W[name], p, cost=STRESS, **cfg)
    stress_rows.append({"strategy": name, "cagr_slip2x": ms["cagr"], "sharpe_slip2x": ms["sharpe"],
                        "mdd_slip2x": ms["mdd"], "ann_turnover": ms["ann_turnover"]})
sdf = pd.DataFrame(stress_rows)
sdf.to_csv(RES / "r1_stress.csv", index=False)

with pd.option_context("display.width", 260, "display.max_columns", 40):
    print("\n=== R1 METRICS ===")
    show = mdf.copy()
    for c in ["cagr_gross", "cagr", "cost_drag", "vol", "sharpe", "mdd", "calmar", "ann_turnover", "avg_holdings"]:
        show[c] = (show[c] * 100).round(2) if c in ["cagr_gross", "cagr", "cost_drag", "vol", "mdd"] else show[c].round(3)
    print(show.to_string(index=False))
    print("\n=== SUBPERIOD ===")
    print(subdf.round(3).to_string(index=False))
    print("\n=== STRESS ===")
    print(sdf.round(3).to_string(index=False))
