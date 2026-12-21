"""R3 WF+REG_G 결합: D 격자 12개 × 레짐 오버레이 유/무 = 24개 후보.

- 학습 5년(60개월) → 검증 1년(12개월) 롤링, 2016~2026 (11개 검증연도).
- 선택: 학습 구간 비용 후 월간 Sharpe 최대. Sharpe 최대와 0.02 이내 동률이면 연회전율 낮은 쪽,
  그래도 동률이면 이름 순.
- OOS 판정: 같은 날짜의 KOSPI200 대비 CAGR ≥ 벤치-1%p, Sharpe ≥ 벤치, MDD > 벤치 MDD.
- 연도별 선택 빈도 보고.
"""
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
CACHE = RES / "r3_wf_cache"
CACHE.mkdir(exist_ok=True)

p = L.load_panels()
f = L.build_features(p, rank_limit=200)
L.attach_mcap(f, p["mcap"])
close = p["close"]
signal_dates, exec_dates = L.calendar(close)
pairs = [(sd, ed) for sd, ed in zip(signal_dates, exec_dates) if ed >= pd.Timestamp(L.BT_START)]
q_pairs = [(sd, ed) for sd, ed in pairs if sd.month in (3, 6, 9, 12)]
NET = CostModel(tax_fn=kospi_tax_rate, label="net")

reg = L.regime_exposure(f, signal_dates, exec_dates, light=0.5)
light_e = reg["e"]


def hysteresis_rows(pairs_, weight="EW", entry=30, exit_=60):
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
        if weight == "IV":
            iv = 1.0 / f["vol60"].loc[sd, sel].astype(float)
            iv = iv.replace([np.inf, -np.inf], np.nan).fillna(iv.median())
            rows[ed] = iv / iv.sum()
        else:
            rows[ed] = pd.Series(1.0 / len(sel), index=sel)
        prev = sel
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def cached_run(name, w, cfg):
    fn = CACHE / f"{name}.csv"
    mf = CACHE / f"{name}.json"
    if fn.exists() and mf.exists():
        nav = pd.read_csv(fn, index_col=0, parse_dates=True).iloc[:, 0]
        return nav, json.loads(mf.read_text())
    out, m = L.run_bt(w, p, cost=NET, **cfg)
    nav = out["nav"]
    nav.to_csv(fn, header=["nav"])
    m = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else (str(v) if isinstance(v, pd.Timestamp) else v)) for k, v in m.items()}
    mf.write_text(json.dumps(m))
    return nav, m


W = {}
for freq in ("M", "Q"):
    pr = pairs if freq == "M" else q_pairs
    for wt in ("EW", "IV"):
        W[(freq, wt)] = hysteresis_rows(pr, weight=wt)

cands = {}
for freq in ("M", "Q"):
    for part in (0.33, 0.5, 1.0):
        for wt in ("EW", "IV"):
            base = f"D_{freq}_p{str(part).replace('.', '')}_{wt}"
            w = W[(freq, wt)]
            cands[base] = (w, dict(partial=part))
            cands[base + "+REG_G"] = (w, dict(partial=part, exposure=light_e, min_trade=0.05))

navs = {}
mets = {}
for nm, (w, cfg) in cands.items():
    nav, m = cached_run(nm.replace("+", "_"), w, cfg)
    navs[nm] = nav
    mets[nm] = m


def monthly_ret(nav):
    m = nav.resample("ME").last()
    r = m.pct_change()
    r.iloc[0] = m.iloc[0] / nav.iloc[0] - 1
    return r.dropna()


mret = pd.DataFrame({nm: monthly_ret(nav) for nm, nav in navs.items()})
k2_m = monthly_ret(L.idx_nav(p, "idx_k200"))
turn = {nm: mets[nm]["ann_turnover"] for nm in cands}

years = list(range(2016, 2027))
sel_rows = []
oos = []
for vy in years:
    train = mret[(mret.index.year >= vy - 5) & (mret.index.year <= vy - 1)]
    val = mret[mret.index.year == vy]
    if len(train) < 36 or len(val) < 6:
        continue
    sh = train.mean() / train.std(ddof=1) * np.sqrt(12)
    sh = sh.replace([np.inf, -np.inf], np.nan).dropna()
    mx = sh.max()
    tied = [c for c in sh.index if sh[c] >= mx - 0.02]
    # 동률: 회전율 낮은 쪽 → 이름 순
    pick = sorted(tied, key=lambda c: (round(turn[c], 6), c))[0]
    sel_rows.append({"val_year": vy, "selected": pick, "train_sharpe": float(sh[pick]),
                     "train_sharpe_max": float(mx), "n_within_002": len(tied),
                     "train_turnover": float(turn[pick]), "is_regime": pick.endswith("+REG_G")})
    r = val[pick].copy(); r.name = vy
    oos.append(r)

wfs = pd.DataFrame(sel_rows)
wfs.to_csv(RES / "r3_wf_selection.csv", index=False)
print(wfs.to_string(index=False))
print("\nSelection frequency:\n", wfs["selected"].value_counts().to_string())
print("\nregime selected:", int(wfs["is_regime"].sum()), "/", len(wfs))

oos_r = pd.concat(oos).sort_index()


def mm(r, name):
    r = r.dropna()
    nav = (1 + r).cumprod()
    years_ = len(r) / 12.0
    cagr = nav.iloc[-1] ** (1 / years_) - 1
    vol = r.std(ddof=1) * np.sqrt(12)
    sharpe = r.mean() / r.std(ddof=1) * np.sqrt(12)
    dd = nav / nav.cummax() - 1
    mdd = float(dd.min())
    return {"strategy": name, "start": r.index[0].date(), "end": r.index[-1].date(), "n_months": len(r),
            "cagr": cagr, "vol": vol, "sharpe": sharpe, "mdd": mdd, "calmar": cagr / abs(mdd)}


rows = [mm(oos_r, "WF24_grid_REG_G")]
# 같은 OOS 기간: 고정 C1 / C2 / 전체기간 최고(D_M_p10_IV: REG_G 유/무)
for nm in ["C1_p10_IV_REG_G", "C2_p05_IV_cap80_REG_G", "D_M_p10_IV", "D_M_p10_IV+REG_G"]:
    if nm in navs:
        rr = monthly_ret(navs[nm])
    else:
        nav = pd.read_csv(RES / "r3_cache" / f"{nm}__net.csv", index_col=0, parse_dates=True).iloc[:, 0] if (RES / "r3_cache" / f"{nm}__net.csv").exists() else None
        if nav is None:
            continue
        rr = monthly_ret(nav)
    rows.append(mm(rr.loc[oos_r.index[0]:oos_r.index[-1]], "Fixed_" + nm))
rows.append(mm(k2_m.loc[oos_r.index[0]:oos_r.index[-1]], "KOSPI200_oos"))

# 1차 WF(오버레이 없음 12개) 결과도 참고로 r2에서 다시 계산하지 않고 파일에서 읽지 않음(보고서에 R2 수치 인용)

wf_metrics = pd.DataFrame(rows)
wf_metrics.to_csv(RES / "r3_wf_metrics.csv", index=False)
oos_r.to_frame("ret").to_csv(RES / "r3_wf_oos_returns.csv")
print("\n", wf_metrics.round(3).to_string(index=False))

# 판정: KOSPI200 OOS 대비
k = wf_metrics[wf_metrics["strategy"] == "KOSPI200_oos"].iloc[0]
for _, r_ in wf_metrics.iterrows():
    if r_["strategy"] == "KOSPI200_oos":
        continue
    ok = (r_["cagr"] >= k["cagr"] - 0.01) and (r_["sharpe"] >= k["sharpe"]) and (r_["mdd"] > k["mdd"])
    print(f"{r_['strategy']:32s} pass_vs_OOS_bench={ok} dCAGR={(r_['cagr']-k['cagr'])*100:+.1f}%p dSharpe={r_['sharpe']-k['sharpe']:+.3f} dMDD={(r_['mdd']-k['mdd'])*100:+.1f}%p")
