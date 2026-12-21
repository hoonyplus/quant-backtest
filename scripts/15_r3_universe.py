"""R3 유니버스 민감도 (상위 150 / 250) — 별도 프로세스(메모리 제약)."""
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
from engine import CostModel, kospi_tax_rate  # noqa: E402

RES = ROOT / "results"
CACHE = RES / "r3_cache"
CACHE.mkdir(exist_ok=True)

p = L.load_panels()
close = p["close"]
signal_dates, exec_dates = L.calendar(close)
pairs = [(sd, ed) for sd, ed in zip(signal_dates, exec_dates) if ed >= pd.Timestamp(L.BT_START)]
NET = CostModel(tax_fn=kospi_tax_rate, label="net")


def hysteresis_rows(f_, pairs_, weight="IV", entry=30, exit_=60, vol_key="vol60"):
    rows = {}
    prev = []
    for sd, ed in pairs_:
        uni = L.universe_at(f_, sd)
        if len(uni) < 50:
            continue
        z = L.factor_z(f_, sd, uni).dropna()
        if len(z) < 30:
            continue
        rank = z.rank(ascending=False, method="first")
        keep = [c for c in prev if c in uni and rank.get(c, 9999) <= exit_]
        add_pool = rank[rank <= entry].index.tolist()
        sel = keep + [c for c in add_pool if c not in keep]
        if len(sel) < entry:
            for c in rank.index.tolist():
                if c not in sel:
                    sel.append(c)
                if len(sel) >= entry:
                    break
        if len(sel) > exit_:
            sel = sorted(sel, key=lambda c: rank.get(c, 9999))[:exit_]
        iv = 1.0 / f_[vol_key].loc[sd, sel].astype(float)
        iv = iv.replace([np.inf, -np.inf], np.nan).fillna(iv.median())
        rows[ed] = iv / iv.sum()
        prev = sel
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def run_cached(name, w, cfg, cost, tag="net"):
    fn = CACHE / f"{name}__{tag}.csv"
    mf = CACHE / f"{name}__{tag}.json"
    if fn.exists() and mf.exists():
        nav = pd.read_csv(fn, index_col=0, parse_dates=True).iloc[:, 0]
        return nav, json.loads(mf.read_text())
    out, m = L.run_bt(w, p, cost=cost, **cfg)
    nav = out["nav"]
    nav.to_csv(fn, header=["nav"])
    m = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else (str(v) if isinstance(v, pd.Timestamp) else v)) for k, v in m.items()}
    mf.write_text(json.dumps(m))
    return nav, m


rows = []
for ul in (150, 250):
    fu = L.build_features(p, rank_limit=ul)
    L.attach_mcap(fu, p["mcap"])
    wu = hysteresis_rows(fu, pairs, weight="IV", entry=30, exit_=60)
    regu = L.regime_exposure(fu, signal_dates, exec_dates, light=0.5)
    eu = regu["e"]
    for cname, partial, cap in [("C1", 1.0, None), ("C2", 0.5, 80)]:
        nm = f"{cname}_univ{ul}"
        cfg = dict(partial=partial, exposure=eu, min_trade=0.05)
        if cap:
            cfg["max_holdings"] = cap
        nav_n, m = run_cached(nm, wu, cfg, NET, "net")
        yrs = (nav_n.index[-1] - nav_n.index[0]).days / 365.25
        m["cost_paid_ann_pct"] = (m["commission_krw"] + m["tax_krw"] + m["slippage_krw"]) / float(nav_n.mean()) / yrs * 100
        m["strategy"] = nm
        m["variant"] = f"univ{ul}"
        rows.append(m)
    del fu, wu, regu, eu
    gc.collect()

cols = ["strategy", "variant", "cagr", "vol", "sharpe", "mdd", "calmar", "ann_turnover", "avg_holdings", "avg_eff_n", "avg_cash", "cost_paid_ann_pct"]
pd.DataFrame(rows).reindex(columns=cols).to_csv(RES / "r3_universe.csv", index=False)
print(pd.DataFrame(rows)[cols].round(3).to_string(index=False))
