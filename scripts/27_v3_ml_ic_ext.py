"""R3 ML 피처 확장 진단: 기존 18피처 + Muse 제안 6피처(고유변동성·하방변동성비중·vol20/63·Amihud·원달러베타·SOX베타).

- 같은 프로토콜(expanding window, 매년 재학습, 1개월 embargo, 하이퍼 고정)로 Ridge/HGB IC 재측정.
- Muse 요청: 초과수익 기준 IC(Pearson/Spearman), 예측 상·하위 20% 스프레드.
"""
import sys
import gc
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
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
extra2 = V3.extra2_at_signals(p, f, sd, to_daily=to_daily)
panel = V3.cross_section_panel(p, f, sd, mac, extra=extra)
EXTRA = ["idio_vol60", "down_share60", "vol20_63", "amihud20", "beta_fx252", "beta_sox252"]
longs = []
for c in EXTRA:
    z = ((extra2[c].rank(axis=1, pct=True) - 0.5) * np.sqrt(12.0)).clip(-2.5, 2.5)
    s = z.stack().rename(c).to_frame()
    s.index.names = ["sd", "code"]
    longs.append(s)
add = pd.concat(longs, axis=1).reset_index()
panel = panel.merge(add, on=["sd", "code"], how="left")
panel = panel[panel["year"] >= 2010].copy()
FEATS_EXT = V3.STOCK_FEATS + EXTRA
print("panel", panel.shape, flush=True)
del extra, extra2, mac, to_daily, p, f
panel = panel.reset_index(drop=True)
gc.collect()

# feature IC vs fwd_ret / fwd_ex (Pearson/Spearman) — 확장 6피처의 단독 IC
rows = []
for c in EXTRA + ["mom_12_1", "vol60", "ma_gap200"]:
    ics = []
    for s_, g in panel.groupby("sd"):
        x = g[[c, "fwd_ret"]].dropna()
        if len(x) > 30:
            ics.append(spearmanr(x[c], x["fwd_ret"]).statistic)
    ics = pd.Series(ics)
    rows.append({"feature": c, "ic_mean": ics.mean(), "t": ics.mean() / ics.std(ddof=1) * np.sqrt(len(ics)), "n_months": len(ics)})
feat_ic = pd.DataFrame(rows)
feat_ic.to_csv(RES / "v3_ml_ext_feature_ic.csv", index=False)
print("\n=== extended feature IC ===")
print(feat_ic.round(4).to_string(index=False))


def eval_pred(pr, col, name):
    ics_s, ics_p, ics_ex = [], [], []
    for _, g in pr.groupby("sd"):
        x = g[[col, "fwd_ret", "fwd_ex"]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(x) < 30:
            continue
        ics_s.append(spearmanr(x[col], x["fwd_ret"]).statistic)
        ics_p.append(pearsonr(x[col], x["fwd_ex"]).statistic)
    # 상·하위 20% 스프레드
    spr = []
    for _, g in pr.groupby("sd"):
        q = g[col].rank(pct=True)
        hi = g.loc[q >= 0.8, "fwd_ret"].mean()
        lo = g.loc[q <= 0.2, "fwd_ret"].mean()
        spr.append(hi - lo)
    spr = pd.Series(spr).dropna()
    ics_s = pd.Series(ics_s)
    return {"model": name, "n_months": len(ics_s), "ic_spearman": ics_s.mean(), "ic_t": ics_s.mean() / ics_s.std(ddof=1) * np.sqrt(len(ics_s)),
            "ic_pearson_ex": float(np.mean(ics_ex)) if ics_ex else np.nan,
            "ic_pearson_fwd_ex": float(np.nanmean(ics_p)),
            "pos_share": (ics_s > 0).mean(),
            "spread_top20_minus_bot20_monthly": spr.mean(), "spread_t": spr.mean() / spr.std(ddof=1) * np.sqrt(len(spr))}


preds = []
for vy in range(2016, 2027):
    tr = panel[(panel["sd"].dt.year < vy) & (panel["sd"].dt.year >= 2010)].copy()
    tr = tr[~((tr["sd"].dt.year == vy - 1) & (tr["sd"].dt.month == 12))].dropna(subset=["fwd_rank"])
    va = panel[panel["sd"].dt.year == vy].copy()
    Xtr = tr[FEATS_EXT].clip(-2.5, 2.5).fillna(0.0).to_numpy()
    ytr = tr["fwd_rank"].to_numpy()
    Xva = va[FEATS_EXT].clip(-2.5, 2.5).fillna(0.0).to_numpy()
    ridge = Ridge(alpha=1.0).fit(Xtr, ytr)
    hgb = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0,
                                        min_samples_leaf=100, random_state=0).fit(tr[FEATS_EXT].to_numpy(), ytr)
    va["pred_ridge_ext"] = ridge.predict(Xva)
    va["pred_hgb_ext"] = hgb.predict(va[FEATS_EXT].to_numpy())
    preds.append(va[["sd", "code", "fwd_ret", "fwd_ex", "pred_ridge_ext", "pred_hgb_ext", "year"]])
    print("fit", vy, len(tr), flush=True)
pr = pd.concat(preds, ignore_index=True)
pr.to_csv(RES / "v3_ml_predictions_ext.csv", index=False)

old = pd.read_csv(RES / "v3_ml_predictions.csv", parse_dates=["sd"], dtype={"code": str})
pr = pr.merge(old[["sd", "code", "pred_ridge", "pred_hgb"]], on=["sd", "code"], how="left")
# 확장 모델의 Ridge 계수(참고: 2026년 학습 모델)
res = []
for col, nm in [("pred_ridge_ext", "Ridge_ext(24)"), ("pred_hgb_ext", "HGB_ext(24)"), ("pred_ridge", "Ridge_base(18)"), ("pred_hgb", "HGB_base(18)")]:
    res.append(eval_pred(pr, col, nm))
summary = pd.DataFrame(res)
summary.to_csv(RES / "v3_ml_ext_ic_summary.csv", index=False)
pd.set_option("display.width", 260)
print("\n=== ML IC & quintile spread (2016~2026 OOS) ===")
print(summary.round(4).to_string(index=False))
