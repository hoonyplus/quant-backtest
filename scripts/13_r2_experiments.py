"""Round 2 개선 실험 — Muse 합의(2026-12-21) 반영.

구성:
1) 코어 대안 진단 (분기, 무밴드)
   - K_sqrtcap_Q : √시총 가중 유니버스
   - K_top50ew_Q : 시총 상위 50 동일가중
   - K_EWuniv_Q  : EW 유니버스(분기)
2) D 격자 (3팩터 z 평균, 진입 Top30 / 이탈 Top60 히스테리시스; 버퍼 30/60 고정)
   - (주기 M/Q) × (부분조정 0.33/0.5/1.0) × (비중 EW / 변동성 역가중 1/vol60) = 12개
3) 대조군
   - Ctl_EWuniv_M_p05 : 팩터 없이 EW 유니버스에 월간+부분조정 0.5만
   - Ctl_mom_M_p05    : 모멘텀 단일팩터로 D 구조(월간+부분조정 0.5, EW)
   - D_M_p05_EW_cap80 : D 월간+부분0.5 + 보유 상한 80종목(초과 시 비중 하위부터 전량 매도)
4) 레짐: D 격자 전체기간 Sharpe 1위 후보에만
   - REG_C : 기존 C형(변동성 타겟 15%, floor 0.3, 추세게이트 상한 0.5, 월 ±0.2, 0.05 미만 생략)
   - REG_G : 가벼운 추세게이트형(게이트 발동 시 e=0.5, 아니면 1.0; 변동성 타겟 없음)
   + 게이트 발동 구간의 성과·낙폭 별도 표
5) WF: D 격자 12개 전체를 후보로 5년 학습→1년 검증 롤링(2016~2026), 학습 Sharpe 최대 선택
   - WF 선택 결과 OOS 지표, 고정(전체기간 1위) 설정의 같은 기간 지표 비교
6) 비용 스트레스(슬리피지 2배)는 핵심 후보에 적용

모든 결과는 results/r2_*.csv, 개별 에쿼티는 results/r2_cache/*.csv 에 저장(멱등).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
from engine import CostModel, NO_COST, kospi_tax_rate, metrics as metrics_v1  # noqa: E402

RES = ROOT / "results"
CACHE = RES / "r2_cache"
CACHE.mkdir(exist_ok=True)

p = L.load_panels()
f = L.build_features(p)
L.attach_mcap(f, p["mcap"])
close = p["close"]

signal_dates, exec_dates = L.calendar(close)
pairs = [(sd, ed) for sd, ed in zip(signal_dates, exec_dates) if ed >= pd.Timestamp(L.BT_START)]
q_pairs = [(sd, ed) for sd, ed in pairs if sd.month in (3, 6, 9, 12)]

NET = CostModel(tax_fn=kospi_tax_rate, label="net")
STRESS = CostModel(0.00015, 0.002, kospi_tax_rate, "net_slip2x")

reg = L.regime_exposure(f, signal_dates, exec_dates)
exposure = reg["e"]

# ---------- 비중 생성 함수 ----------
def mt_pairs(freq):
    return pairs if freq == "M" else q_pairs


def sqrtcap_rows(pairs_):
    rows = {}
    for sd, ed in pairs_:
        uni = L.universe_at(f, sd)
        if len(uni) < 50:
            continue
        mc = p["mcap"].loc[sd, uni].astype(float)
        mc = mc[mc > 0]
        w = np.sqrt(mc)
        rows[ed] = w / w.sum()
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def top50ew_rows(pairs_, n=50):
    rows = {}
    for sd, ed in pairs_:
        uni = L.universe_at(f, sd)
        if len(uni) < 50:
            continue
        mc = p["mcap"].loc[sd, uni].astype(float).sort_values(ascending=False)
        sel = mc.index[:n].tolist()
        rows[ed] = pd.Series(1.0 / len(sel), index=sel)
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def ewuniv_rows(pairs_):
    rows = {}
    for sd, ed in pairs_:
        uni = L.universe_at(f, sd)
        if len(uni) < 50:
            continue
        rows[ed] = pd.Series(1.0 / len(uni), index=uni)
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def hysteresis_rows(pairs_, single_factor=None, entry=30, exit_=60, weight="EW"):
    """3팩터 z(또는 단일팩터) 상위 진입/이탈 히스테리시스 선택 + EW 또는 1/vol60 가중."""
    rows = {}
    prev = []
    for sd, ed in pairs_:
        uni = L.universe_at(f, sd)
        if len(uni) < 50:
            continue
        if single_factor == "mom":
            z = L.rank_z(f["r252_21"].loc[sd, uni]).dropna()
        else:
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


# ---------- 설정 사전 등록 ----------
CFG = {}
W = {}

# 1) 코어 진단
W["K_sqrtcap_Q"] = sqrtcap_rows(q_pairs); CFG["K_sqrtcap_Q"] = dict()
W["K_top50ew_Q"] = top50ew_rows(q_pairs); CFG["K_top50ew_Q"] = dict()
W["K_EWuniv_Q"] = ewuniv_rows(q_pairs); CFG["K_EWuniv_Q"] = dict()

# 2) D 격자
for freq in ("M", "Q"):
    for part in (0.33, 0.5, 1.0):
        for wt in ("EW", "IV"):
            key = f"D_{freq}_p{str(part).replace('.', '')}_{wt}"
            W[key] = hysteresis_rows(mt_pairs(freq), weight=wt)
            CFG[key] = dict(partial=part)

# 3) 대조군
W["Ctl_EWuniv_M_p05"] = ewuniv_rows(pairs)
CFG["Ctl_EWuniv_M_p05"] = dict(partial=0.5)
W["Ctl_mom_M_p05"] = hysteresis_rows(pairs, single_factor="mom", weight="EW")
CFG["Ctl_mom_M_p05"] = dict(partial=0.5)
W["D_M_p05_EW_cap80"] = W["D_M_p05_EW"]
CFG["D_M_p05_EW_cap80"] = dict(partial=0.5, max_holdings=80)


def cached_run(name, w, cfg, cost, tag):
    fn = CACHE / f"{name}__{tag}.csv"
    mf = CACHE / f"{name}__{tag}.json"
    if fn.exists() and mf.exists():
        nav = pd.read_csv(fn, index_col=0, parse_dates=True).iloc[:, 0]
        m = json.loads(mf.read_text())
        return nav, m
    out, m = L.run_bt(w, p, cost=cost, **cfg)
    nav = out["nav"]
    nav.to_csv(fn, header=["nav"])
    m = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else (str(v) if isinstance(v, pd.Timestamp) else v)) for k, v in m.items()}
    mf.write_text(json.dumps(m))
    return nav, m


rows = []
navs = {}
for name, w in W.items():
    cfg = CFG[name]
    nav_n, m = cached_run(name, w, cfg, NET, "net")
    nav_g, mg = cached_run(name, w, cfg, NO_COST, "gross")
    m = dict(m)
    m["strategy"] = name
    m["cagr_gross"] = mg["cagr"]
    m["cost_drag"] = mg["cagr"] - m["cagr"]
    m["cost_krw_pct_init"] = (m["commission_krw"] + m["tax_krw"] + m["slippage_krw"]) / 1e8 * 100
    rows.append(m)
    navs[name] = nav_n

# 벤치마크
bench = {}
for nm, key in [("KOSPI200", "idx_k200"), ("KOSPI", "idx_kospi")]:
    nav = L.idx_nav(p, key)
    m = metrics_v1(nav)
    m.update({"strategy": nm, "cagr_gross": m["cagr"], "cost_drag": 0.0, "ann_turnover": 0.0,
              "avg_holdings": np.nan, "avg_eff_n": np.nan, "avg_cash": 0.0, "avg_target_names": np.nan,
              "n_rebal": 0, "cost_krw_pct_init": 0.0})
    rows.append(m)
    bench[nm] = nav

mdf = pd.DataFrame(rows)
cols = ["strategy", "cagr_gross", "cagr", "cost_drag", "vol", "sharpe", "mdd", "calmar",
        "ann_turnover", "avg_holdings", "avg_eff_n", "avg_cash", "avg_target_names", "n_rebal", "cost_krw_pct_init"]
mdf = mdf[cols].copy()
mdf.to_csv(RES / "r2_metrics.csv", index=False)

# 하위기간
sub_rows = []
for name, nav in list(navs.items()) + list(bench.items()):
    for k, v in L.subperiod_metrics(nav).items():
        sub_rows.append({"strategy": name, "period": k, **v})
pd.DataFrame(sub_rows).to_csv(RES / "r2_subperiod.csv", index=False)

# ---------- D 격자만 뽑아 1위(전체기간 Sharpe) ----------
grid_names = [n for n in W if n.startswith("D_") and n.count("_") == 3]
gm = mdf[mdf["strategy"].isin(grid_names)].sort_values("sharpe", ascending=False)
best_name = gm.iloc[0]["strategy"]
print("\nD grid ranking (net Sharpe):\n", gm[["strategy", "cagr", "sharpe", "mdd", "ann_turnover", "avg_holdings", "avg_eff_n", "avg_cash"]].to_string(index=False))
print("BEST D:", best_name)

# ---------- 레짐 오버레이 (최고 D 후보에) ----------
gate_series = reg["gate"].astype(float)
light_e = pd.Series(np.where(reg["gate"].to_numpy(), 0.5, 1.0), index=reg.index, name="e_light")

reg_rows = []
reg_navs = {}
for tag, expo in [("REG_C", exposure), ("REG_G", light_e)]:
    name = f"{best_name}+{tag}"
    cfg = dict(CFG[best_name])
    cfg["exposure"] = expo
    cfg["min_trade"] = 0.05
    cfg.pop("max_holdings", None)
    nav_n, m = cached_run(name, W[best_name], cfg, NET, "net")
    nav_g, mg = cached_run(name, W[best_name], cfg, NO_COST, "gross")
    m = dict(m); m["strategy"] = name; m["cagr_gross"] = mg["cagr"]; m["cost_drag"] = mg["cagr"] - m["cagr"]
    m["cost_krw_pct_init"] = (m["commission_krw"] + m["tax_krw"] + m["slippage_krw"]) / 1e8 * 100
    reg_rows.append(m)
    reg_navs[name] = nav_n
    # 하위기간
for name, nav in reg_navs.items():
    for k, v in L.subperiod_metrics(nav).items():
        sub_rows.append({"strategy": name, "period": k, **v})
pd.DataFrame(sub_rows).to_csv(RES / "r2_subperiod.csv", index=False)
pd.DataFrame(reg_rows)[cols].to_csv(RES / "r2_regime.csv", index=False)

# 게이트 발동 구간 점검
nav_best = navs[best_name]
nav_bestg = pd.concat([bench["KOSPI200"]], axis=1).iloc[:, 0]
win_rows = []
gate_dates = reg[reg["gate"]].index  # exec dates where gate active
gset = set(gate_dates)
for ed in gate_dates:
    # 해당 실행일~다음 실행일 전일까지 구간 수익률
    idx = reg.index.get_loc(ed)
    nxt = reg.index[idx + 1] if idx + 1 < len(reg.index) else nav_best.index[-1]
    seg = nav_best.loc[ed:nxt].iloc[:-1] if nxt < nav_best.index[-1] else nav_best.loc[ed:]
    segb = nav_bestg.loc[ed:nxt].iloc[:-1] if nxt < nav_bestg.index[-1] else nav_bestg.loc[ed:]
    if len(seg) < 2:
        continue
    win_rows.append({"exec_date": ed.date(), "strat_ret": seg.iloc[-1] / seg.iloc[0] - 1,
                     "k200_ret": segb.iloc[-1] / segb.iloc[0] - 1,
                     "strat_min": (seg / seg.iloc[0] - 1).min(), "k200_min": (segb / segb.iloc[0] - 1).min()})
gwin = pd.DataFrame(win_rows)
gwin.to_csv(RES / "r2_gate_windows.csv", index=False)
if len(gwin):
    print("\nGate-active months:", len(gwin), "avg strat", round(gwin["strat_ret"].mean() * 100, 2), "avg k200", round(gwin["k200_ret"].mean() * 100, 2))
else:
    print("\nGate never active")

# ---------- WF: D 격자 12개 전체 대상 ----------
# 월간 수익률 시리즈
mret = pd.DataFrame({n: navs[n] for n in grid_names}).resample("ME").last().pct_change().dropna()
# 첫 달 수익률 포함(2010-01) 위해 시작가 보정: NAV 시작값 기준 첫 달 수익률
first = pd.DataFrame({n: navs[n] for n in grid_names}).resample("ME").last()
mret = first.pct_change()
# 첫 달 수익률 = 첫달말/첫날-1
mret.iloc[0] = first.iloc[0] / pd.Series({n: navs[n].iloc[0] for n in grid_names}) - 1
mret = mret.dropna(how="all")

years = list(range(2016, 2027))
sel_rows = []
oos_returns = []
for vy in years:
    train = mret.loc[str(vy - 5):str(vy - 1)] if False else mret[(mret.index.year >= vy - 5) & (mret.index.year <= vy - 1)]
    val = mret[mret.index.year == vy]
    if len(train) < 36 or len(val) < 6:
        continue
    sh = train.mean() / train.std(ddof=1) * np.sqrt(12)
    sh = sh.replace([np.inf, -np.inf], np.nan).dropna()
    best = sh.sort_values(ascending=False).index[0]
    # 동률(1e-12)이면 사전 순서(작은 partial → EW → Q)
    tied = sh[sh >= sh.max() - 1e-12].index.tolist()
    sel_rows.append({"val_year": vy, "selected": best, "train_sharpe": float(sh.max()),
                     "n_tied": len(tied), "train_winner_sharpe": float(sh.max()),
                     "fixed_full_best_equals": best == best_name})
    r = val[best].copy()
    r.name = vy
    oos_returns.append(r)

wf_sel = pd.DataFrame(sel_rows)
wf_sel.to_csv(RES / "r2_wf_selection.csv", index=False)
print("\nWF selection:\n", wf_sel.to_string(index=False))


def monthly_metrics(r, name):
    r = r.dropna()
    nav = (1 + r).cumprod()
    years = len(r) / 12.0
    cagr = nav.iloc[-1] ** (1 / years) - 1
    vol = r.std(ddof=1) * np.sqrt(12)
    sharpe = r.mean() / r.std(ddof=1) * np.sqrt(12)
    dd = nav / nav.cummax() - 1
    mdd = float(dd.min())
    return {"strategy": name, "start": r.index[0], "end": r.index[-1], "n_months": len(r),
            "cagr": cagr, "vol": vol, "sharpe": sharpe, "mdd": mdd, "calmar": cagr / abs(mdd)}

oos_r = pd.concat(oos_returns).sort_index()
oos_nav = (1 + oos_r).cumprod() * 1e8
wf_m = monthly_metrics(oos_r, "WF_D_grid")
# 같은 OOS 기간 고정 설정(전체기간 1위)
fixed_r = mret[best_name].loc[oos_r.index[0]:oos_r.index[-1]]
fx_m = monthly_metrics(fixed_r, f"Fixed_{best_name}")
# 같은 기간 KOSPI200
k2_ret = bench["KOSPI200"].resample("ME").last().pct_change()
k2_first = bench["KOSPI200"].resample("ME").last()
k2_ret.iloc[0] = k2_first.iloc[0] / bench["KOSPI200"].iloc[0] - 1
k2_r = k2_ret.loc[oos_r.index[0]:oos_r.index[-1]]
k2_m = monthly_metrics(k2_r, "KOSPI200_oos")

wf_metrics = pd.DataFrame([wf_m, fx_m, k2_m])
wf_metrics.to_csv(RES / "r2_wf_metrics.csv", index=False)
oos_nav.to_csv(RES / "r2_wf_oos_nav.csv", header=["nav"])
# WF 선택 연도별 구성
print(wf_metrics.round(3).to_string(index=False))
# 하위기간 OOS(전반 2016~2020 / 후반 2021~2026)
for nm, rr in [("WF_D_grid", oos_r), (f"Fixed_{best_name}", fixed_r), ("KOSPI200_oos", k2_r)]:
    for lab, (a, b) in {"2016_2020": (2016, 2020), "2021_2026": (2021, 2026)}.items():
        s = rr[(rr.index.year >= a) & (rr.index.year <= b)]
        if len(s) > 12:
            mm = monthly_metrics(s, nm)
            print(nm, lab, round(mm["cagr"], 4), round(mm["sharpe"], 3), round(mm["mdd"], 3))

# ---------- 비용 스트레스(슬리피지 2배) ----------
stress_rows = []
for name in [best_name, f"{best_name}+REG_C", f"{best_name}+REG_G", "K_top50ew_Q"]:
    if name.endswith("+REG_C"):
        cfg = dict(CFG[best_name]); cfg["exposure"] = exposure; cfg["min_trade"] = 0.05; cfg.pop("max_holdings", None)
        w = W[best_name]
    elif name.endswith("+REG_G"):
        cfg = dict(CFG[best_name]); cfg["exposure"] = light_e; cfg["min_trade"] = 0.05; cfg.pop("max_holdings", None)
        w = W[best_name]
    else:
        cfg = dict(CFG[name]); w = W[name]
    out_s, ms = L.run_bt(w, p, cost=STRESS, **cfg)
    base_cagr = mdf.loc[mdf["strategy"] == name, "cagr"]
    if name.endswith("REG_C"):
        base_cagr = pd.Series([r["cagr"] for r in reg_rows if r["strategy"] == name])
    elif name.endswith("REG_G"):
        base_cagr = pd.Series([r["cagr"] for r in reg_rows if r["strategy"] == name])
    base_cagr = float(base_cagr.iloc[0]) if len(base_cagr) else np.nan
    stress_rows.append({"strategy": name, "cagr_net": base_cagr, "cagr_slip2x": ms["cagr"],
                        "drag_delta": base_cagr - ms["cagr"], "sharpe_slip2x": ms["sharpe"], "mdd_slip2x": ms["mdd"]})
pd.DataFrame(stress_rows).to_csv(RES / "r2_stress.csv", index=False)

pd.DataFrame({k: v for k, v in list(navs.items()) + list(reg_navs.items()) + [(k, v) for k, v in bench.items()]}).to_csv(RES / "r2_equity.csv")

with pd.option_context("display.width", 280, "display.max_columns", 50):
    show = mdf.copy()
    for c in ["cagr_gross", "cagr", "cost_drag", "vol", "mdd"]:
        show[c] = (show[c].astype(float) * 100).round(2)
    show["sharpe"] = show["sharpe"].round(3); show["avg_eff_n"] = show["avg_eff_n"].round(1)
    show["avg_cash"] = (show["avg_cash"].astype(float) * 100).round(1); show["ann_turnover"] = show["ann_turnover"].round(2)
    print("\n=== R2 METRICS ===")
    print(show[["strategy", "cagr_gross", "cagr", "cost_drag", "vol", "sharpe", "mdd", "ann_turnover", "avg_holdings", "avg_eff_n", "avg_cash"]].to_string(index=False))
    print("\n=== R2 REGIME ===")
    print(pd.DataFrame(reg_rows)[["strategy", "cagr_gross", "cagr", "cost_drag", "vol", "sharpe", "mdd", "ann_turnover", "avg_holdings", "avg_eff_n", "avg_cash"]].round(3).to_string(index=False))
    print("\n=== WF METRICS ===")
    print(wf_metrics[["strategy", "cagr", "vol", "sharpe", "mdd", "calmar"]].round(3).to_string(index=False))
    print("\n=== STRESS ===")
    print(pd.DataFrame(stress_rows).round(4).to_string(index=False))
