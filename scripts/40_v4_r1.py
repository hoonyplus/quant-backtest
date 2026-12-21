"""v4 R1 사전등록 실행: BASE(FINAL_cap30 재현), A1_VT(연속 변동성 타겟팅), B1_Ens(앙상블 스크린).

- 사전등록: results/v4_r1_preregistration.md
- 조합 금지. 교체 규칙은 사전 고정.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
import v4_lib as V4  # noqa: E402
from engine import metrics as metrics_v1  # noqa: E402

RES = ROOT / "results"
ctx = V4.make_ctx()
p = ctx["p"]

W_base = V4.build_weights(ctx, screen="ridge")
W_ens = V4.build_weights(ctx, screen="ens")
print("weights rows base/ens:", len(W_base), len(W_ens), flush=True)
diff = (W_base.fillna(0).index.equals(W_ens.fillna(0).index))
print("same rebalance dates:", diff, flush=True)

exp_vt = V4.vol_target_exposure(ctx, W_base)
exp_g = ctx["light_e"]
# 노출 진단
for nm, s in [("REG_G", exp_g), ("A1_VT", exp_vt)]:
    s2 = s.loc["2010-01-01":]
    print(nm, "mean_e=%.3f" % s2.mean(), "share_e<1=%.3f" % (s2 < 1).mean(), "share_e<=0.5=%.3f" % (s2 <= 0.5).mean(),
          "min=%.2f" % s2.min(), "max=%.2f" % s2.max(), flush=True)

cands = {
    "BASE_FINAL_cap30": (W_base, dict(V4.CFG_BASE, exposure=exp_g)),
    "A1_VT": (W_base, dict(V4.CFG_BASE, exposure=exp_vt)),
    "B1_Ens": (W_ens, dict(V4.CFG_BASE, exposure=exp_g)),
}

rows, navs, mets = [], {}, {}
for nm, (W, cfg) in cands.items():
    out, m = L.run_bt(W, p, cost=V4.NET, **cfg)
    nav = out["nav"]
    navs[nm] = nav
    mets[nm] = m
    r = V4.summarize(nav, nm, m)
    rows.append(r)
    nav.to_csv(RES / f"v4_r1_nav_{nm}.csv", header=["nav"])

knav = L.idx_nav(p, "idx_k200")
navs["KOSPI200"] = knav
rk = metrics_v1(knav)
ro = V4.V3.oos_monthly(knav)
ko = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS25_END], "KOSPI200")
k24 = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS16_24_END], "KOSPI200")
k26 = V4.V3.monthly_metrics(ro.loc["2025-01-31":V4.OOS25_END], "KOSPI200")
rows.append({"strategy": "KOSPI200", "cagr_full": rk["cagr"], "sharpe_full": rk["sharpe"], "mdd_full": rk["mdd"],
             "oos_cagr": ko["cagr"], "oos_sharpe": ko["sharpe"], "oos_mdd": ko["mdd"],
             "oos1624_cagr": k24["cagr"], "oos1624_sharpe": k24["sharpe"], "oos1624_mdd": k24["mdd"],
             "oos2526_cagr": k26["cagr"], "oos2526_sharpe": k26["sharpe"], "oos2526_mdd": k26["mdd"]})
tab = pd.DataFrame(rows)
k = tab[tab["strategy"] == "KOSPI200"].iloc[0].to_dict()
ver = [V4.verdict_row(r, k) for _, r in tab[tab["strategy"] != "KOSPI200"].iterrows()]
tab.to_csv(RES / "v4_r1_table.csv", index=False)
pd.DataFrame(ver).to_csv(RES / "v4_r1_verdict.csv", index=False)
pd.set_option("display.width", 300)
print("\n=== v4 R1 table ===")
print(tab.round(3).to_string(index=False))
print("\n=== verdict ===")
print(pd.DataFrame(ver).to_string(index=False))

# ---- 스트레스: 지연1일+슬리피지0.3%, 슬리피지0.3%, 슬리피지2배 ----
def shift_series(s, cal, n=1):
    out = []
    for d in s.index:
        pos = cal.get_loc(d)
        out.append(cal[pos + n] if pos + n < len(cal) else pd.NaT)
    return pd.Series(s.values, index=pd.DatetimeIndex(out)).dropna()

def shift_w(W, cal, n=1):
    W2 = W.copy()
    W2.index = V4.shift_exec(ctx, W.index, n)
    return W2[~W2.index.isna()]

cal = ctx["cal"]
srows = []
for nm, (W, cfg) in cands.items():
    Wd = shift_w(W, cal, 1)
    ed = shift_series(cfg["exposure"], cal, 1)
    ed = ed[~ed.index.duplicated()]
    for tag, Wx, ex, cost in [("delay1_slip03", Wd, ed, V4.SLIP03), ("slip03", W, cfg["exposure"], V4.SLIP03), ("slip2x", W, cfg["exposure"], V4.SLIP2)]:
        out, m = L.run_bt(Wx, p, cost=cost, **dict(cfg, exposure=ex))
        r = V4.summarize(out["nav"], f"{nm}__{tag}", m)
        srows.append(r)
        print("stress", nm, tag, "full %.2f/%.3f/%.1f" % (r["cagr_full"] * 100, r["sharpe_full"], r["mdd_full"] * 100),
              "oos %.2f/%.3f/%.1f" % (r["oos_cagr"] * 100, r["oos_sharpe"], r["oos_mdd"] * 100), flush=True)
stab = pd.DataFrame(srows)
stab.to_csv(RES / "v4_r1_stress.csv", index=False)

# ---- 부트스트랩: 월간 초과수익 블록(12개월) 2,000회 (full / OOS) ----
def boot(ra, rb, n_boot=2000, block=12, seed=12345):
    idx = ra.index.intersection(rb.index)
    x = (ra.loc[idx] - rb.loc[idx]).dropna().to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    means = np.empty(n_boot)
    for i in range(n_boot):
        st = rng.integers(0, n - block + 1, size=nb)
        means[i] = np.concatenate([x[s:s + block] for s in st])[:n].mean() * 12.0
    return {"alpha_ann": float(x.mean() * 12.0), "ci_lo": float(np.percentile(means, 2.5)),
            "ci_hi": float(np.percentile(means, 97.5)), "p_alpha_gt0": float((means > 0).mean()), "n_months": n}

brows = []
r_bench_full = V4.V3.monthly_ret(knav)
r_bench_oos = V4.V3.oos_monthly(knav)
for nm in cands:
    ra_full = V4.V3.monthly_ret(navs[nm])
    ra_oos = V4.V3.oos_monthly(navs[nm])
    bf = boot(ra_full, r_bench_full)
    bo = boot(ra_oos, r_bench_oos)
    brows.append({"strategy": nm, "scope": "full", **bf})
    brows.append({"strategy": nm, "scope": "oos", **bo})
bt = pd.DataFrame(brows)
bt.to_csv(RES / "v4_r1_bootstrap.csv", index=False)
print("\n=== bootstrap ===")
print(bt.round(3).to_string(index=False))

pd.DataFrame({"signal_date": exp_vt.index, "e_vt": exp_vt.values, "e_g": exp_g.reindex(exp_vt.index).values}).to_csv(
    RES / "v4_r1_exposure_vt.csv", index=False)
print("\nDONE v4 R1", flush=True)
