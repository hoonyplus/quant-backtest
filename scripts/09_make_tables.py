"""Step 9: 결과 표(마크다운) 생성 — results/table_*.md, results/summary.md."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def pct(x, d=1):
    if pd.isna(x):
        return "-"
    return f"{x*100:.{d}f}%"


def num(x, d=2):
    if pd.isna(x):
        return "-"
    return f"{x:.{d}f}"


m = pd.read_csv(RES / "metrics_full.csv")
mrd = pd.read_csv(RES / "monthly_returns.csv", index_col=0)
mrd.index = pd.PeriodIndex(mrd.index, freq="M")
yrd = pd.read_csv(RES / "yearly_returns.csv", index_col=0)

SIG_ORDER = ["mom_12_1", "trend_200", "low_vol", "st_rev", "lt_rev", "value_pbr", "combo_ew5", "combo_rp", "ew_universe"]
KO = {"mom_12_1": "12-1 모멘텀", "trend_200": "200일MA 추세", "low_vol": "저변동성", "st_rev": "단기반전(1M)",
      "lt_rev": "장기반전(3Y)", "value_pbr": "가치(PBR)", "combo_ew5": "조합-동일가중(5신호)",
      "combo_rp": "조합-리스크패리티", "ew_universe": "벤치:동일가중 유니버스", "KOSPI": "벤치:KOSPI",
      "KOSPI200": "벤치:KOSPI200"}

# --- Table 1: 신호별 비용 전/후 ---
rows = []
for s in SIG_ORDER:
    g = m[(m.strategy == s) & (m.cost_model == "gross")]
    n = m[(m.strategy == s) & (m.cost_model == "net")]
    if len(g) == 0 or len(n) == 0:
        continue
    g, n = g.iloc[0], n.iloc[0]
    rows.append({
        "전략": KO.get(s, s), "기간": f"{n['start'][:10]}~{n['end'][:10]}",
        "CAGR(비용전)": g["cagr"], "CAGR(비용후)": n["cagr"], "비용드래그(%p)": (g["cagr"] - n["cagr"]) * 100,
        "변동성": n["vol"], "Sharpe(후)": n["sharpe"], "MDD": n["mdd"], "Calmar": n["calmar"],
        "월평균회전율": n["avg_turnover_m"], "연회전율": n["ann_turnover"], "평균보유종목": n["avg_holdings"],
    })
t1 = pd.DataFrame(rows)
out = ["# 표 1. 신호별 백테스트 성과 (2010-01-04~2026-12-21, 월간 리밸런스, 시가 실행)\n",
       "- 비용: 위탁수수료 편도 0.015%, 슬리피지 편도 0.1%, 증권거래세(코스피, 매도시) 연도별 0.30%→0.15%→0.20%.",
       "- Sharpe는 일간수익률 기준(무위험수익률 0%), MDD는 일간 NAV 기준. 회전율=(매수+매도)/2/NAV.",
       "- value_pbr(가치)는 Naver 연간재무가 FY2023~2025만 제공되어 2024-05~2026-12만 검증.", ""]
o = ["| 전략 | 기간 | CAGR(전) | CAGR(후) | 비용드래그 | 변동성 | Sharpe | MDD | Calmar | 월회전율 | 연회전율 | 평균종목 |",
     "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for _, r in t1.iterrows():
    o.append(f"| {r['전략']} | {r['기간']} | {pct(r['CAGR(비용전)'])} | {pct(r['CAGR(비용후)'])} | {r['비용드래그(%p)']:.1f}%p | {pct(r['변동성'])} | {num(r['Sharpe(후)'])} | {pct(r['MDD'])} | {num(r['Calmar'])} | {pct(r['월평균회전율'],2)} | {num(r['연회전율'],2)} | {num(r['평균보유종목'],0)} |")
out += o
# 벤치마크
out += ["", "| 벤치마크 | 기간 | CAGR | 변동성 | Sharpe | MDD | Calmar |", "|---|---|---:|---:|---:|---:|---:|"]
for b in ["KOSPI", "KOSPI200"]:
    r = m[(m.strategy == b)].iloc[0]
    out.append(f"| {KO[b]} | {r['start'][:10]}~{r['end'][:10]} | {pct(r['cagr'])} | {pct(r['vol'])} | {num(r['sharpe'])} | {pct(r['mdd'])} | {num(r['calmar'])} |")
# win rate vs KOSPI200
out += ["", "## 벤치마크(KOSPI200) 대비 월간 승률·초과수익 (비용 후)\n",
        "| 전략 | 월간 승률 | 연환산 초과CAGR |", "|---|---:|---:|"]
k200 = mrd["KOSPI200|index"]
k200_cagr = m[(m.strategy == "KOSPI200")].iloc[0]["cagr"]
for s in SIG_ORDER:
    col = f"{s}|net"
    if col not in mrd.columns:
        continue
    r = mrd[col].dropna()
    b = k200.reindex(r.index)
    wr = (r.values > b.values).mean()
    # 같을 기간의 KOSPI200 월수익으로 복리 CAGR 계산
    b_cagr = (1 + b).prod() ** (12 / len(b)) - 1
    cagr = m[(m.strategy == s) & (m.cost_model == "net")].iloc[0]["cagr"]
    extra = cagr - b_cagr
    out.append(f"| {KO.get(s,s)} | {wr*100:.1f}% | {extra*100:+.1f}%p (동일기간 KOSPI200 {b_cagr*100:.1f}%) |")
(RES / "table_metrics.md").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out[:30]))

# --- Table 2: 연도별 수익률 ---
cols = [f"{s}|net" for s in ["mom_12_1", "trend_200", "low_vol", "st_rev", "lt_rev", "value_pbr", "combo_ew5", "combo_rp", "ew_universe"]] + ["KOSPI|index", "KOSPI200|index"]
cols = [c for c in cols if c in yrd.columns]
t2 = yrd[cols].copy()
t2.columns = [KO.get(c.split("|")[0], c.split("|")[0]) + ("(후)" if c.endswith("|net") else "") for c in t2.columns]
o2 = ["# 표 2. 연도별 수익률 (%, 비용 후; 지수는 가격지수)\n"]
o2.append("| 연도 | " + " | ".join(t2.columns) + " |")
o2.append("|---|" + "---:|" * len(t2.columns))
for y, row in t2.iterrows():
    o2.append(f"| {y} | " + " | ".join("-" if pd.isna(v) else f"{v*100:.1f}" for v in row.values) + " |")
(RES / "table_yearly.md").write_text("\n".join(o2), encoding="utf-8")

# --- Table 3: 워크포워드 ---
wf = pd.read_csv(RES / "walkforward_oos_metrics.csv", index_col=0)
wf_cols = ["wf_top2_ew", "wf_best1", "wf_invvol", "wf_pos_excess", "combo_ew5_net", "combo_rp_net", "mom_12_1_net",
           "low_vol_net", "trend_200_net", "st_rev_net", "lt_rev_net", "ew_universe_net", "KOSPI", "KOSPI200"]
NAME3 = {"wf_top2_ew": "WF: 학습Sharpe 상위2 동일가중", "wf_best1": "WF: 학습Sharpe 1위", "wf_invvol": "WF: 신호 역변동성 가중",
         "wf_pos_excess": "WF: 학습 초과수익 양(+) 신호", "combo_ew5_net": "정적 조합-동일가중(5)", "combo_rp_net": "정적 조합-리스크패리티",
         "mom_12_1_net": "12-1 모멘텀", "low_vol_net": "저변동성", "trend_200_net": "200일MA 추세", "st_rev_net": "단기반전",
         "lt_rev_net": "장기반전(3Y)", "ew_universe_net": "동일가중 유니버스", "KOSPI": "KOSPI", "KOSPI200": "KOSPI200"}
o3 = ["# 표 3. 워크포워드 아웃오브샘플 성과 (2016-01 ~ 2026-12, 132개월)\n",
      "학습 5년(Y-5~Y-1) → 검증 1년(Y) 롤링. 규칙·가중은 매년 말 학습 구간만으로 결정.", "",
      "| 전략 | CAGR | 변동성 | Sharpe | MDD | Calmar | 월승률 | KOSPI200대비 월승률 | 초과CAGR |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for k in wf_cols:
    if k not in wf.index:
        continue
    r = wf.loc[k]
    o3.append(f"| {NAME3.get(k,k)} | {pct(r['cagr'])} | {pct(r['vol'])} | {num(r['sharpe'])} | {pct(r['mdd'])} | {num(r['calmar'])} | {pct(r['win_rate_month'])} | {pct(r['win_rate_vs_KOSPI200'])} | {pct(r['excess_cagr_vs_KOSPI200'])} |")
(RES / "table_walkforward.md").write_text("\n".join(o3), encoding="utf-8")

# --- Table 4: 민감도 ---
s = pd.read_csv(RES / "sensitivity.csv")
o4 = ["# 표 4. 파라미터 민감도 (비용 후, 전체 기간 2010-01~2026-12)\n",
      "| 변형 | 신호 | CAGR | Sharpe | MDD | Calmar | 연회전율 |", "|---|---|---:|---:|---:|---:|---:|"]
for _, r in s.iterrows():
    o4.append(f"| {r['variant']} | {r['signal']} | {pct(r['cagr'])} | {num(r['sharpe'])} | {pct(r['mdd'])} | {num(r['calmar'])} | {num(r['ann_turnover'])} |")
(RES / "table_sensitivity.md").write_text("\n".join(o4), encoding="utf-8")

# --- Table 5: 엔진 검증 ---
v = pd.read_csv(RES / "engine_vs_vectorbt.csv", index_col=0).iloc[:, 0]
o5 = ["# 표 5. 자체 엔진 vs vectorbt 교차검증\n",
      f"- 구간: {v['window']}, 종목 {int(float(v['n_stocks']))}개, 5회 동일가중 리밸런스, 수수료 0.015%·슬리피지 0.1%(세금 제외)",
      f"- 총수익률: 자체 엔진 {pct(float(v['engine_total_return']),2)} vs vectorbt {pct(float(v['vbt_total_return']),2)}",
      f"- MDD: {pct(float(v['engine_mdd']),2)} vs {pct(float(v['vbt_mdd']),2)}",
      f"- 일간수익률 상관계수: {float(v['daily_return_corr']):.5f}, 평균 절대차: {float(v['mean_abs_daily_diff'])*100:.3f}%p/일"]
(RES / "table_engine_validation.md").write_text("\n".join(o5), encoding="utf-8")

# --- Summary numbers ---
summ = []
summ.append("## 핵심 수치")
for s in ["mom_12_1", "low_vol", "trend_200", "st_rev", "lt_rev", "value_pbr", "combo_ew5", "combo_rp", "ew_universe"]:
    g = m[(m.strategy == s) & (m.cost_model == "gross")].iloc[0]
    n = m[(m.strategy == s) & (m.cost_model == "net")].iloc[0]
    summ.append(f"- {KO[s]}: CAGR {pct(g['cagr'])} → {pct(n['cagr'])} (비용후), Sharpe {num(n['sharpe'])}, MDD {pct(n['mdd'])}, 연회전율 {num(n['ann_turnover'])}")
for b in ["KOSPI", "KOSPI200"]:
    r = m[m.strategy == b].iloc[0]
    summ.append(f"- {b}: CAGR {pct(r['cagr'])}, Sharpe {num(r['sharpe'])}, MDD {pct(r['mdd'])}")
(RES / "summary_numbers.md").write_text("\n".join(summ), encoding="utf-8")
print("\n".join(summ))
