"""Step 10: 보조 표 — 가치 신호 동일기간 벤치마크 비교, 하위기간(2010~2019 vs 2020~2026) 성과."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from engine import metrics

RES = ROOT / "results"
eq = pd.read_csv(RES / "equity_curves.csv", index_col=0, parse_dates=True, header=[0, 1])


def pct(x, d=1):
    return "-" if pd.isna(x) else f"{x*100:.{d}f}%"


# 1) 가치(PBR) 동일 기간 비교
sub = eq.loc["2024-05-02":"2026-12-21"]
keys = [("value_pbr", "gross"), ("value_pbr", "net"), ("ew_universe", "net"), ("KOSPI", "index"), ("KOSPI200", "index")]
labels = {"value_pbr": "가치(PBR)", "ew_universe": "동일가중 유니버스", "KOSPI": "KOSPI", "KOSPI200": "KOSPI200"}
o = ["# 표 6. 가치(PBR) 신호 — 동일 기간(2024-05-02~2026-12-21) 벤치마크 비교\n",
     "| 전략 | CAGR | 변동성 | Sharpe | MDD | Calmar | 누적수익률 |", "|---|---:|---:|---:|---:|---:|---:|"]
for k in keys:
    m = metrics(sub[k].dropna())
    lab = labels[k[0]] + (" (비용 전)" if k[1] == "gross" else " (비용 후)" if k[0] == "value_pbr" else "")
    o.append(f"| {lab} | {pct(m['cagr'])} | {pct(m['vol'])} | {m['sharpe']:.2f} | {pct(m['mdd'])} | {m['calmar']:.2f} | {pct(m['total_return'])} |")
(RES / "table_value_window.md").write_text("\n".join(o), encoding="utf-8")

# 2) 하위기간 비교
periods = [("2010-01-04", "2019-12-31", "2010~2019 (10년)"), ("2020-01-01", "2026-12-21", "2020~2026 (7년)")]
cols = [("mom_12_1", "net"), ("trend_200", "net"), ("low_vol", "net"), ("st_rev", "net"), ("combo_rp", "net"),
        ("ew_universe", "net"), ("KOSPI", "index"), ("KOSPI200", "index")]
lab2 = {"mom_12_1": "12-1 모멘텀", "trend_200": "200일MA 추세", "low_vol": "저변동성", "st_rev": "단기반전",
        "combo_rp": "조합-리스크패리티", "ew_universe": "동일가중 유니버스", "KOSPI": "KOSPI", "KOSPI200": "KOSPI200"}
o2 = ["# 표 7. 하위기간별 성과 (비용 후, CAGR / Sharpe / MDD)\n",
      "| 전략 | " + " | ".join(f"{p[2]} CAGR | Sharpe | MDD" for p in periods) + " |",
      "|---|" + "---:|---:|---:|" * len(periods)]
rows = {}
for k in cols:
    row = [lab2[k[0]]]
    for lo, hi, _ in periods:
        m = metrics(eq.loc[lo:hi, k].dropna())
        row += [pct(m["cagr"]), f"{m['sharpe']:.2f}", pct(m["mdd"])]
        rows[(lab2[k[0]], lo)] = m
    o2.append("| " + " | ".join(row) + " |")
(RES / "table_subperiod.md").write_text("\n".join(o2), encoding="utf-8")
print("\n".join(o)); print(); print("\n".join(o2))
