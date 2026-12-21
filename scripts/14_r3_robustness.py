"""Round 3 — 후보 2개의 강건성 검증 (Muse 합의 사전등록).

후보 고정:
- C1 = D_M_p10_IV + REG_G : 3팩터 z, 버퍼 30/60, 월간, 부분조정 1.0, 1/vol60 가중, 추세게이트 오버레이
- C2 = D_M_p05_IV_cap80 + REG_G : 같은 구조, 부분조정 0.5, 보유 상한 80, 추세게이트 (IV+cap80은 신규 변형)

검증(사전 등록):
1) 파라미터 이웃: 버퍼 20/40·40/80, 변동성 창 40/90일, 게이트 12개월 수익률 경계 +5%p/-5%p
2) 실행 스트레스: 신호 후 2거래일째 시가 실행(1거래일 지연), 슬리피지 0.3% (그리고 슬리피지 0.3%만도)
3) 유니버스 민감도: 시총 상위 150/250
4) 블록 부트스트랩(12개월 블록, 2,000회): 벤치 대비 월초과수익 알파 CI + P(alpha>0)
5) 연도별 수익률 및 2016~2020 구간 분해
6) 비용: cagr_drag vs cost_paid(연환산 지불액/평균 NAV) 분리 보고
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
CACHE = RES / "r3_cache"
CACHE.mkdir(exist_ok=True)

p = L.load_panels()
f = L.build_features(p, rank_limit=200)
L.attach_mcap(f, p["mcap"])
close = p["close"]
cal = close.index

signal_dates, exec_dates = L.calendar(close)
pairs = [(sd, ed) for sd, ed in zip(signal_dates, exec_dates) if ed >= pd.Timestamp(L.BT_START)]
q_pairs = [(sd, ed) for sd, ed in pairs if sd.month in (3, 6, 9, 12)]

NET = CostModel(tax_fn=kospi_tax_rate, label="net")
SLIP03 = CostModel(0.00015, 0.003, kospi_tax_rate, "net_slip03")

reg_base = L.regime_exposure(f, signal_dates, exec_dates, light=0.5)
light_e = reg_base["e"]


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
        if weight == "IV":
            iv = 1.0 / f_[vol_key].loc[sd, sel].astype(float)
            iv = iv.replace([np.inf, -np.inf], np.nan).fillna(iv.median())
            rows[ed] = iv / iv.sum()
        else:
            rows[ed] = pd.Series(1.0 / len(sel), index=sel)
        prev = sel
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def shift_exec(idx, n=1):
    """실행일을 n거래일 뒤로 미룬 인덱스(캘린더 범위 밖은 제외)."""
    out = []
    for d in idx:
        pos = cal.get_loc(d)
        if pos + n < len(cal):
            out.append(cal[pos + n])
        else:
            out.append(pd.NaT)
    return pd.DatetimeIndex(out)


def run_cached(name, w, cfg, cost, tag):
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


def enrich(m, nav, m_gross=None):
    m = dict(m)
    m["cost_krw_pct_init"] = (m["commission_krw"] + m["tax_krw"] + m["slippage_krw"]) / 1e8 * 100
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    m["cost_paid_ann_pct"] = (m["commission_krw"] + m["tax_krw"] + m["slippage_krw"]) / float(nav.mean()) / yrs * 100
    m["commission_ann_pct"] = m["commission_krw"] / float(nav.mean()) / yrs * 100
    m["tax_ann_pct"] = m["tax_krw"] / float(nav.mean()) / yrs * 100
    m["slippage_ann_pct"] = m["slippage_krw"] / float(nav.mean()) / yrs * 100
    if m_gross is not None:
        m["cagr_gross"] = m_gross["cagr"]
        m["cagr_drag"] = m_gross["cagr"] - m["cagr"]
    return m


# ---------- 기준 후보 ----------
W_C1 = hysteresis_rows(f, pairs, weight="IV", entry=30, exit_=60, vol_key="vol60")
W_C2 = W_C1
CFG_C1 = dict(partial=1.0, exposure=light_e, min_trade=0.05)
CFG_C2 = dict(partial=0.5, max_holdings=80, exposure=light_e, min_trade=0.05)

rows = []
navs = {}
for name, w, cfg in [("C1_p10_IV_REG_G", W_C1, CFG_C1), ("C2_p05_IV_cap80_REG_G", W_C2, CFG_C2)]:
    nav_n, m = run_cached(name, w, cfg, NET, "net")
    nav_g, mg = run_cached(name, w, cfg, NO_COST, "gross")
    m = enrich(m, nav_n, mg); m["strategy"] = name
    rows.append(m); navs[name] = nav_n

# 참고: cap80 없이 REG_G, cap80 없이 REG_G 없는 D_M_p05_IV (R2는 r2_cache에 있음)
nav_ref, m = run_cached("Ref_p05_IV_noREG", W_C1, dict(partial=0.5), NET, "net")
nav_ref_g, mg = run_cached("Ref_p05_IV_noREG", W_C1, dict(partial=0.5), NO_COST, "gross")
m = enrich(m, nav_ref, mg); m["strategy"] = "Ref_D_M_p05_IV"; rows.append(m); navs["Ref_D_M_p05_IV"] = nav_ref

nav_ref2, m = run_cached("Ref_p05_IV_cap80_noREG", W_C1, dict(partial=0.5, max_holdings=80), NET, "net")
nav_ref2_g, mg = run_cached("Ref_p05_IV_cap80_noREG", W_C1, dict(partial=0.5, max_holdings=80), NO_COST, "gross")
m = enrich(m, nav_ref2, mg); m["strategy"] = "Ref_D_M_p05_IV_cap80"; rows.append(m); navs["Ref_D_M_p05_IV_cap80"] = nav_ref2

# ---------- 이웃 민감도 ----------
neigh_rows = []
neigh_navs = {}
# 버퍼
for bf_name, entry, exit_ in [("buf20_40", 20, 40), ("buf40_80", 40, 80)]:
    w = hysteresis_rows(f, pairs, weight="IV", entry=entry, exit_=exit_)
    for cname, base_cfg in [("C1", CFG_C1), ("C2", CFG_C2)]:
        nm = f"{cname}_{bf_name}"
        cfg = dict(base_cfg)
        nav_n, m = run_cached(nm, w, cfg, NET, "net")
        m = enrich(m, nav_n); m["strategy"] = nm; m["variant"] = bf_name
        neigh_rows.append(m); neigh_navs[nm] = nav_n
# 변동성 창
for vk in ["vol40", "vol90"]:
    w = hysteresis_rows(f, pairs, weight="IV", entry=30, exit_=60, vol_key=vk)
    for cname, base_cfg in [("C1", CFG_C1), ("C2", CFG_C2)]:
        nm = f"{cname}_{vk}"
        nav_n, m = run_cached(nm, w, dict(base_cfg), NET, "net")
        m = enrich(m, nav_n); m["strategy"] = nm; m["variant"] = vk
        neigh_rows.append(m); neigh_navs[nm] = nav_n
# 게이트 12m 경계 ±5%p
for thr, tn in [(0.05, "thr_plus5"), (-0.05, "thr_minus5")]:
    rg = L.regime_exposure(f, signal_dates, exec_dates, light=0.5, r252_thr=thr)
    e_thr = rg["e"]
    for cname, base_cfg in [("C1", CFG_C1), ("C2", CFG_C2)]:
        nm = f"{cname}_{tn}"
        cfg = dict(base_cfg); cfg["exposure"] = e_thr
        nav_n, m = run_cached(nm, W_C1, cfg, NET, "net")
        m = enrich(m, nav_n); m["strategy"] = nm; m["variant"] = tn
        neigh_rows.append(m); neigh_navs[nm] = nav_n

# ---------- 실행 스트레스 ----------
stress_rows = []
sh_idx = shift_exec([ed for _, ed in pairs], 1)  # exec date -> next trading day
sd_list = [sd for sd, _ in pairs]
delayed_pairs = [(sd, ed) for sd, ed in zip(sd_list, sh_idx) if pd.notna(ed)]
W_delay = hysteresis_rows(f, delayed_pairs, weight="IV", entry=30, exit_=60)
# exposure도 같은 실행일 기준으로 옮김
light_delayed = pd.Series(light_e.to_numpy(), index=shift_exec(light_e.index, 1)).dropna()
light_delayed = light_delayed[~light_delayed.index.duplicated()]
for cname, base_cfg in [("C1", CFG_C1), ("C2", CFG_C2)]:
    cfg = dict(base_cfg); cfg["exposure"] = light_delayed
    nm = f"{cname}_delay1_slip03"
    nav_n, m = run_cached(nm, W_delay, cfg, SLIP03, "net")
    m = enrich(m, nav_n); m["strategy"] = nm; m["variant"] = "delay1_slip0.3"
    stress_rows.append(m); neigh_navs[nm] = nav_n
    nm2 = f"{cname}_slip03"
    nav_n2, m2 = run_cached(nm2, W_C1, dict(base_cfg), SLIP03, "net")
    m2 = enrich(m2, nav_n2); m2["strategy"] = nm2; m2["variant"] = "slip0.3_only"
    stress_rows.append(m2); neigh_navs[nm2] = nav_n2

# ---------- 유니버스 150 / 250 (메모리 제약으로 별도 스크립트 15_r3_universe.py에서 실행) ----------
uni_rows = []

# ---------- 벤치마크 ----------
bench = {}
brows = []
for nm, key in [("KOSPI200", "idx_k200"), ("KOSPI", "idx_kospi")]:
    nav = L.idx_nav(p, key)
    m = metrics_v1(nav)
    m.update({"strategy": nm, "ann_turnover": 0.0, "avg_holdings": np.nan, "avg_eff_n": np.nan, "avg_cash": 0.0,
              "avg_target_names": np.nan, "n_rebal": 0, "cost_krw_pct_init": 0.0, "cost_paid_ann_pct": 0.0,
              "commission_ann_pct": 0.0, "tax_ann_pct": 0.0, "slippage_ann_pct": 0.0})
    brows.append(m); bench[nm] = nav

cols = ["strategy", "variant", "cagr_gross", "cagr", "cagr_drag", "vol", "sharpe", "mdd", "calmar",
        "ann_turnover", "avg_holdings", "avg_eff_n", "avg_cash",
        "cost_paid_ann_pct", "commission_ann_pct", "tax_ann_pct", "slippage_ann_pct"]
for df_, file_ in [(rows, "r3_candidates.csv"), (neigh_rows, "r3_neighbors.csv"),
                   (stress_rows, "r3_stress.csv"), (uni_rows, "r3_universe.csv")]:
    d = pd.DataFrame(df_)
    if "variant" not in d.columns:
        d["variant"] = ""
    d = d.reindex(columns=cols)
    d.to_csv(RES / file_, index=False)

# ---------- 하위기간 + 연도별 ----------
sub_rows = []
for nm, nav in list(navs.items()) + list(neigh_navs.items()) + list(bench.items()):
    for k, v in L.subperiod_metrics(nav).items():
        sub_rows.append({"strategy": nm, "period": k, **v})
pd.DataFrame(sub_rows).to_csv(RES / "r3_subperiod.csv", index=False)


def yearly(nav):
    ye = nav.resample("YE").last(); prev = ye.shift(1); prev.iloc[0] = nav.iloc[0]
    o = ye / prev - 1; o.index = o.index.year; return o


yrs = ["C1_p10_IV_REG_G", "C2_p05_IV_cap80_REG_G", "Ref_D_M_p05_IV", "KOSPI200"]
yd = pd.DataFrame({k: yearly(navs[k] if k in navs else bench[k]) for k in yrs})
yd.to_csv(RES / "r3_yearly.csv")
print("\nYearly returns (%):\n", (yd * 100).round(1).to_string())
sub16 = yd.loc[2016:2020]
print("\n2016-2020 compounded:", ((1 + sub16).prod() - 1).round(3).to_dict())

# ---------- 블록 부트스트랩 ----------
def monthly_ret(nav):
    m = nav.resample("ME").last()
    r = m.pct_change()
    r.iloc[0] = m.iloc[0] / nav.iloc[0] - 1
    return r.dropna()


k2_m = monthly_ret(bench["KOSPI200"])
rng = np.random.default_rng(20261221)
boot_rows = []
for nm in ["C1_p10_IV_REG_G", "C2_p05_IV_cap80_REG_G", "Ref_D_M_p05_IV"]:
    rr = monthly_ret(navs[nm])
    ex = (rr - k2_m.reindex(rr.index)).dropna()
    # 2016~2026 OOS 구간도
    for label, series in [("full_2010_2026", ex), ("oos_2016_2026", ex[ex.index.year >= 2016])]:
        arr = series.to_numpy()
        n = len(arr)
        blk = 12
        nblk = int(np.ceil(n / blk))
        boots = []
        for _ in range(2000):
            starts = rng.integers(0, n - blk + 1, size=nblk)
            samp = np.concatenate([arr[s:s + blk] for s in starts])[:n]
            boots.append(samp.mean() * 12)
        boots = np.array(boots)
        boot_rows.append({"strategy": nm, "period": label, "n_months": n,
                          "alpha_ann": arr.mean() * 12, "ci_lo": np.percentile(boots, 2.5),
                          "ci_hi": np.percentile(boots, 97.5), "p_alpha_pos": float((boots > 0).mean()),
                          "sharpe_diff_ann": (rr.mean() / rr.std() * np.sqrt(12)) - (k2_m.reindex(rr.index).mean() / k2_m.reindex(rr.index).std() * np.sqrt(12))})
bdf = pd.DataFrame(boot_rows)
bdf.to_csv(RES / "r3_bootstrap.csv", index=False)

pd.DataFrame({**{k: v for k, v in navs.items()}, **{k: v for k, v in bench.items()}}).to_csv(RES / "r3_equity_main.csv")

with pd.option_context("display.width", 300, "display.max_columns", 60):
    print("\n=== CANDIDATES ===")
    print(pd.read_csv(RES / "r3_candidates.csv").round(3).to_string(index=False))
    print("\n=== NEIGHBORS ===")
    print(pd.read_csv(RES / "r3_neighbors.csv")[["strategy", "variant", "cagr", "sharpe", "mdd", "ann_turnover", "avg_holdings", "cost_paid_ann_pct"]].round(3).to_string(index=False))
    print("\n=== STRESS ===")
    print(pd.read_csv(RES / "r3_stress.csv")[["strategy", "variant", "cagr", "sharpe", "mdd", "ann_turnover"]].round(3).to_string(index=False))
    print("\n=== UNIVERSE ===")
    print(pd.read_csv(RES / "r3_universe.csv")[["strategy", "variant", "cagr", "sharpe", "mdd", "ann_turnover"]].round(3).to_string(index=False))
    print("\n=== BOOTSTRAP ===")
    print(bdf.round(2).to_string(index=False))
