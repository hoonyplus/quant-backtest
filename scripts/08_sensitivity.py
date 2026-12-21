"""Step 8: 파라미터 민감도(편입 종목수 20/40/60, 모멘텀 6-1 vs 12-1) — 비용 후 성과."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from engine import CostModel, kospi_tax_rate, simulate, metrics

DATA = ROOT / "data"
RES = ROOT / "results"
close = pd.read_parquet(DATA / "close.parquet")
open_ff = pd.read_parquet(DATA / "open.parquet")
open_raw = pd.read_parquet(DATA / "open_raw.parquet")
tradable = pd.read_parquet(DATA / "tradable.parquet")
NET = CostModel(tax_fn=kospi_tax_rate)

rows = []
for variant, suffix in [("TOP40(기본)", ""), ("TOP20", "_n20"), ("TOP60", "_n60")]:
    for sig in ["mom_12_1", "low_vol", "st_rev", "lt_rev"]:
        w = pd.read_parquet(DATA / f"sig_{sig}{suffix}.parquet")
        out = simulate(w, open_raw, open_ff, close, tradable, NET)
        m = metrics(out["nav"])
        rows.append({"variant": variant, "signal": sig, "cagr": m["cagr"], "sharpe": m["sharpe"], "mdd": m["mdd"],
                     "calmar": m["calmar"], "ann_turnover": out["rebal"]["turnover"].mean() * 12})
# 모멘텀 룩백 6-1
w = pd.read_parquet(DATA / "sig_mom_12_1_mom6.parquet")
out = simulate(w, open_raw, open_ff, close, tradable, NET)
m = metrics(out["nav"])
rows.append({"variant": "momentum 6-1", "signal": "mom_6_1", "cagr": m["cagr"], "sharpe": m["sharpe"], "mdd": m["mdd"],
             "calmar": m["calmar"], "ann_turnover": out["rebal"]["turnover"].mean() * 12})
df = pd.DataFrame(rows)
df.to_csv(RES / "sensitivity.csv", index=False)
print(df.round(3).to_string(index=False))
