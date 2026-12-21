"""v3 ML 트랙 진단(사전등록 스펙 §ML): 종목 단면 피처만으로 다음 달 초과수익 단면순위 예측.

- 피처: STOCK_FEATS 18개(단면 순위 z, 매크로 없음)
- 타깃: fwd_rank (다음 달 유니버스 내 수익률 백분위 0~1)
- Expanding window, 매년 재학습(2016~2026 검증), 학습-검증 경계 1개월 embargo(직전 12월 신호 제외)
- 하이퍼파라미터 사전 고정 1세트: Ridge(alpha=1.0), HGB(max_depth=3, lr=0.05, max_iter=100, l2=1.0, min_samples_leaf=100)
- 평가: 월별 Spearman IC 평균·t값(유효표본=달 수), 연도별 IC. 기준선: 3팩터 z 평균.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
import v3_lib as V3  # noqa: E402

RES = ROOT / "results"
p = V3.load_panels_f32()
f = V3.build_features_f32(p)
L.attach_mcap(f, p["mcap"])
sd, ed = L.calendar(p["close"])
to_daily = (p["close"] * V3.split_factor_daily(p) * p["volume"]).astype(np.float32)
mac = V3.macro_features(p, sd, lag=1)
extra = V3.extra_at_signals(p, f, sd, to_daily=to_daily)
panel = V3.cross_section_panel(p, f, sd, mac, extra=extra)
print("panel rows by year:\n", panel.groupby("year").size().to_string())
panel = panel[panel["year"] >= 2010].copy()
# 3팩터 기준 점수(단면 z 평균; vol60은 낮을수록 +)
panel["z_lv"] = -panel["vol60"]
panel["comp3"] = (panel["mom_12_1"] + panel["ma_gap200"] + panel["z_lv"]) / 3.0

FEATS = V3.STOCK_FEATS
panel[FEATS] = panel[FEATS].clip(-2.5, 2.5)
meandf = panel.groupby("sd")[FEATS].transform("mean")

def monthly_ic(df, pred_col, target="fwd_ret"):
    ics = []
    for sd_, g in df.groupby("sd"):
        x = g[[pred_col, target]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(x) >= 30:
            ics.append(spearmanr(x[pred_col], x[target]).statistic)
    return pd.Series(ics)

rows = []
preds = []
for vy in range(2016, 2027):
    tr = panel[(panel["sd"].dt.year < vy) & (panel["sd"].dt.year >= 2010)].copy()
    # embargo: 검증 첫 신호(vy-01) 이전에 타깃이 끝나는 마지막 학습 신호는 vy-1년 11월까지
    last_tr_year = tr["sd"].dt.year.max()
    # vy-1년 12월 신호 제외(다음 달 수익이 vy-01월과 겹침)
    tr = tr[~((tr["sd"].dt.year == vy - 1) & (tr["sd"].dt.month == 12))].copy()
    va = panel[panel["sd"].dt.year == vy].copy()
    tr = tr.dropna(subset=["fwd_rank"])
    # Ridge: 결측 0 대체
    Xtr = tr[FEATS].fillna(0.0).to_numpy()
    ytr = tr["fwd_rank"].to_numpy()
    Xva = va[FEATS].fillna(0.0).to_numpy()
    ridge = Ridge(alpha=1.0).fit(Xtr, ytr)
    hgb = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0,
                                        min_samples_leaf=100, random_state=0).fit(tr[FEATS].to_numpy(), ytr)
    va["pred_ridge"] = ridge.predict(Xva)
    va["pred_hgb"] = hgb.predict(va[FEATS].to_numpy())
    preds.append(va[["sd", "code", "fwd_ret", "pred_ridge", "pred_hgb", "comp3", "year"]])
    for nm, col in [("Ridge", "pred_ridge"), ("HGB", "pred_hgb"), ("comp3", "comp3")]:
        ic = monthly_ic(va, col)
        rows.append({"year": vy, "model": nm, "ic_mean": ic.mean(), "ic_std": ic.std(ddof=1), "n_months": len(ic),
                     "t": ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic)) if len(ic) > 1 else np.nan,
                     "ic_pos_share": (ic > 0).mean()})
    print("done", vy, "train rows", len(tr), flush=True)

res = pd.DataFrame(rows)
res.to_csv(RES / "v3_ml_ic_yearly.csv", index=False)
pr = pd.concat(preds, ignore_index=True)
pr.to_csv(RES / "v3_ml_predictions.csv", index=False)

summ = []
for nm in ["Ridge", "HGB", "comp3"]:
    r = res[res["model"] == nm]
    ics = monthly_ic(pr, {"Ridge": "pred_ridge", "HGB": "pred_hgb", "comp3": "comp3"}[nm])
    summ.append({"model": nm, "n_months": len(ics), "ic_mean": ics.mean(), "ic_std": ics.std(ddof=1),
                 "t_stat": ics.mean() / ics.std(ddof=1) * np.sqrt(len(ics)),
                 "ic_pos_share": (ics > 0).mean(),
                 "ic_2016_2024": monthly_ic(pr[pr["year"] <= 2024], {"Ridge": "pred_ridge", "HGB": "pred_hgb", "comp3": "comp3"}[nm]).mean(),
                 "ic_2025_2026": monthly_ic(pr[pr["year"] >= 2025], {"Ridge": "pred_ridge", "HGB": "pred_hgb", "comp3": "comp3"}[nm]).mean()})
summ = pd.DataFrame(summ)
summ.to_csv(RES / "v3_ml_ic_summary.csv", index=False)
pd.set_option("display.width", 220)
print("\n=== ML IC summary (2016~2026 OOS, 월별 Spearman IC) ===")
print(summ.round(4).to_string(index=False))
print("\n=== yearly IC ===")
print(res.pivot(index="year", columns="model", values="ic_mean").round(4).to_string())
