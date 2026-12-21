"""v3 데이터 진단(탐색용, 사전등록 실험 아님) — 팩터 IC·레짐 의존성·매크로 관계."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L
import v3_lib as V3

pd.set_option("display.width", 250)
p = V3.load_panels_f32()
f = V3.build_features_f32(p)
sd, ed = L.calendar(p["close"])
mac = V3.macro_features(p, sd, lag=1)
extra = V3.extra_at_signals(p, f, sd)
panel = V3.cross_section_panel(p, f, sd, mac, extra=extra)
panel["year"] = panel["sd"].dt.year
print("panel", panel.shape, "years", panel["year"].min(), panel["year"].max())

# 레짐(신호일 기준 KOSPI200 200일선 & 12m)
k2 = p["idx_k200"]["close"]
sma = k2.rolling(200, min_periods=200).mean()
r252 = k2 / k2.shift(252) - 1
reg = pd.DataFrame({"k2": k2, "sma": sma, "r252": r252})
reg["bull"] = (reg["k2"] > reg["sma"]) & (reg["r252"] >= 0)
reg["above"] = reg["k2"] > reg["sma"]
bull_map = reg["bull"].to_dict()
panel["bull"] = panel["sd"].map(bull_map).astype(bool)

# ---------- 1) 팩터별 연도별 IC (Spearman with fwd_ret) ----------
rows = []
for y, g in panel.groupby("year"):
    d = {"year": y, "bull_share": g.groupby("sd")["bull"].first().mean()}
    for c in ["mom_12_1", "mom_6_1", "r21", "r63_21", "vol60", "ma_gap200", "dd252", "beta252", "skew63", "log_to20", "to_ratio", "max21"]:
        ics = []
        for _, gg in g.groupby("sd"):
            x = gg[[c, "fwd_ret"]].dropna()
            if len(x) > 30:
                ics.append(spearmanr(x[c], x["fwd_ret"]).statistic)
        d[c + "_IC"] = float(np.mean(ics)) if ics else np.nan
    rows.append(d)
icdf = pd.DataFrame(rows).set_index("year")
print("\n=== Yearly mean monthly Spearman IC (factor z vs fwd 1m ret) ===")
print(icdf.round(3).to_string())
icdf.to_csv(ROOT / "results" / "v3_diag_factor_ic.csv")

# 레짐별 IC
print("\n=== Mean IC by regime ===")
rr = []
for c in ["mom_12_1", "mom_6_1", "r21", "r63_21", "vol60", "ma_gap200", "beta252", "skew63", "log_to20", "to_ratio"]:
    for b, nm in [(True, "bull"), (False, "bear")]:
        ics = []
        for _, gg in panel[panel["bull"] == b].groupby("sd"):
            x = gg[[c, "fwd_ret"]].dropna()
            if len(x) > 30:
                ics.append(spearmanr(x[c], x["fwd_ret"]).statistic)
        rr.append({"factor": c, "regime": nm, "IC": np.mean(ics), "n_months": len(ics)})
rrdf = pd.DataFrame(rr).pivot(index="factor", columns="regime", values="IC")
rrdf["diff(bull-bear)"] = rrdf["bull"] - rrdf["bear"]
print(rrdf.round(3).to_string())
rrdf.to_csv(ROOT / "results" / "v3_diag_factor_ic_regime.csv")

# ---------- 2) 3팩터 z 상위-하위 30% 스프레드 by regime/year ----------
from v2_lib import rank_z
rows = []
for sdate, gg in panel.groupby("sd"):
    z = (gg["mom_12_1"] + gg["vol60"] + gg["ma_gap200"]) / 3.0
    ok = z.notna() & gg["fwd_ret"].notna()
    if ok.sum() < 60:
        continue
    q = z[ok].rank(pct=True)
    top = gg.loc[ok][q >= 0.8]["fwd_ret"].mean()
    bot = gg.loc[ok][q <= 0.2]["fwd_ret"].mean()
    rows.append({"sd": sdate, "year": sdate.year, "bull": bool(gg["bull"].iloc[0]), "top": top, "bot": bot, "spread": top - bot,
                 "univ": gg.loc[ok, "fwd_ret"].mean(), "top_ex": top - gg.loc[ok, "fwd_ret"].mean()})
sp = pd.DataFrame(rows)
print("\n=== 3-factor z top20% vs bottom20% monthly spread by year (%) ===")
print((sp.groupby("year")[["spread", "top", "bot", "unwrap" if False else "univ"]].mean() * 100).round(2).to_string())
print("\n=== by regime (monthly, %) ===")
print((sp.groupby("bull")[["spread", "top_ex", "top", "univ"]].mean() * 100).round(2).to_string())
sp.to_csv(ROOT / "results" / "v3_diag_factor_spread.csv", index=False)

# ---------- 3) 매크로 피처와 시장/종목 수익의 관계 (진단) ----------
print("\n=== Macro feature correlations with next-month KOSPI200 return (sd date) ===")
k2m = k2.loc[sd].pct_change().shift(-1)  # fwd 1m index return
mm = mac.copy()
mm["fwd_k200"] = k2m
cor = mm.corr(numeric_only=True)["fwd_k200"].drop("fwd_k200").sort_values()
print(cor.round(3).to_string())
print("\n=== Macro feature vs 3-factor top-spread (same signal date) ===")
sp_idx = sp.set_index("sd")
mm2 = mac.loc[sp_idx.index].copy()
mm2["spread"] = sp_idx["spread"].values
mm2["top_ex"] = sp_idx["top_ex"].values
cor2 = mm2.corr(numeric_only=True)[["spread", "top_ex"]]
print(cor2.round(3).to_string())
