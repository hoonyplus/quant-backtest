"""v4 R6 (B): S_RidgeON — Ridge 피처 18개 + z_ON_126으로 expanding·연 1회 재학습 → 예측 하위 30 제외.

- v3 ML 프로토콜(25_v3_ml_ic.py) 그대로: 타깃 fwd_rank, embargo(전년 12월 제외), Ridge(alpha=1.0), fillna(0).
- 먼저 18피처만으로 재학습해 v3_ml_predictions.csv의 pred_ridge 재현을 확인한다.
"""
import gc
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
import v3_lib as V3  # noqa: E402
import v4_lib as V4  # noqa: E402
from engine import metrics as metrics_v1  # noqa: E402

RES = ROOT / "results"
BASE_CFG = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, min_trade=0.05)


def main():
    ctx = V4.make_ctx()
    p, f, close = ctx["p"], ctx["f"], ctx["close"]
    sd = ctx["sd"]
    knav = L.idx_nav(p, "idx_k200")
    rk = metrics_v1(knav); ro = V4.V3.oos_monthly(knav)
    ko = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS25_END], "K"); k24 = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS16_24_END], "K")
    k26 = V4.V3.monthly_metrics(ro.loc["2025-01-01":V4.OOS25_END], "K")
    krow = {"cagr_full": rk["cagr"], "sharpe_full": rk["sharpe"], "mdd_full": rk["mdd"], "oos_cagr": ko["cagr"],
            "oos_sharpe": ko["sharpe"], "oos_mdd": ko["mdd"], "oos1624_cagr": k24["cagr"], "oos1624_sharpe": k24["sharpe"],
            "oos2526_cagr": k26["cagr"], "oos2526_sharpe": k26["sharpe"]}

    # ON_126
    log_open = np.log(p["open_ff"].where(p["open_ff"] > 0)); log_close = np.log(close.where(close > 0))
    on126 = (log_open - log_close.shift(1)).astype(np.float32).rolling(126, min_periods=100).sum().astype(np.float32)

    # z_ON_126: 신호일 유니버스 단면 순위 z (v3 ML 피처 변환과 동일: ((pct-0.5)*sqrt(12)).clip(-2.5,2.5))
    zrows = []
    for d in sd:
        if d.year < 2010:
            continue
        uni = L.universe_at(f, d)
        if len(uni) < 50:
            continue
        v = on126.loc[d, uni].astype(float)
        r = v.rank(ascending=True, pct=True)
        z = ((r - 0.5) * np.sqrt(12.0)).where(v.notna()).clip(-2.5, 2.5)
        zrows.append(pd.DataFrame({"sd": d, "code": uni, "z_on126": z.values}))
    zon = pd.concat(zrows, ignore_index=True)
    print("zon rows", len(zon), "nan share", zon["z_on126"].isna().mean().round(4), flush=True)

    # v3 ML 패널 재구성
    p["volume"] = pd.read_parquet(ROOT / "data" / "volume.parquet").astype(np.float32)
    to_daily = (p["close"] * V3.split_factor_daily(p) * p["volume"]).astype(np.float32)
    mac = V3.macro_features(p, sd, lag=1)
    extra = V3.extra_at_signals(p, f, sd, to_daily=to_daily)
    panel = V3.cross_section_panel(p, f, sd, mac, extra=extra)
    del extra, mac, to_daily
    gc.collect()
    panel = panel[panel["year"] >= 2010].copy()
    panel["code"] = panel["code"].astype(str)
    panel = panel.merge(zon, on=["sd", "code"], how="left")
    print("panel", panel.shape, "zon missing in panel", panel["z_on126"].isna().mean().round(4), flush=True)

    FE = V3.STOCK_FEATS
    FE2 = V3.STOCK_FEATS + ["z_on126"]

    def fit_predict(feats, tag):
        preds = []
        for vy in range(2016, 2027):
            tr = panel[(panel["sd"].dt.year < vy) & (panel["sd"].dt.year >= 2010)].copy()
            tr = tr[~((tr["sd"].dt.year == vy - 1) & (tr["sd"].dt.month == 12))].dropna(subset=["fwd_rank"])
            va = panel[panel["sd"].dt.year == vy].copy()
            Xtr = tr[feats].fillna(0.0).to_numpy(); ytr = tr["fwd_rank"].to_numpy()
            Xva = va[feats].fillna(0.0).to_numpy()
            m = Ridge(alpha=1.0).fit(Xtr, ytr)
            va["pred"] = m.predict(Xva)
            preds.append(va[["sd", "code", "fwd_ret", "pred", "year"]])
        pr = pd.concat(preds, ignore_index=True)
        pr = pr.rename(columns={"pred": tag})
        return pr, m

    pr_base, _ = fit_predict(FE, "pred_base")
    pr_on, m_on = fit_predict(FE2, "pred_on")
    old = pd.read_csv(RES / "v3_ml_predictions.csv", parse_dates=["sd"], dtype={"code": str})
    chk = pr_base.merge(old[["sd", "code", "pred_ridge"]], on=["sd", "code"], how="inner")
    print("reproduction check: corr=%.6f max_abs_diff=%.6f n=%d" % (
        np.corrcoef(chk["pred_base"], chk["pred_ridge"])[0, 1], (chk["pred_base"] - chk["pred_ridge"]).abs().max(), len(chk)), flush=True)
    print("Ridge coefs (last year fit) z_on126=%.4f" % m_on.coef_[-1], flush=True)

    pr = pr_on.merge(pr_base[["sd", "code", "pred_base"]], on=["sd", "code"], how="left")
    pr = pr.merge(old[["sd", "code", "pred_ridge"]], on=["sd", "code"], how="left")
    pr.to_csv(RES / "v4_r6_ml_predictions.csv", index=False)

    # IC
    rows = []
    for col, nm in [("pred_base", "Ridge_base18"), ("pred_ridge", "v3_pred_ridge_check"), ("pred_on", "Ridge_ON19")]:
        ics = []
        for _, g in pr.groupby("sd"):
            x = g[[col, "fwd_ret"]].dropna()
            if len(x) >= 30:
                ics.append(spearmanr(x[col], x["fwd_ret"]).statistic)
        ics = pd.Series(ics)
        rows.append({"model": nm, "n_months": len(ics), "ic_mean": ics.mean(), "ic_std": ics.std(ddof=1),
                     "t": ics.mean() / ics.std(ddof=1) * np.sqrt(len(ics)), "pos_share": (ics > 0).mean()})
    icdf = pd.DataFrame(rows)
    icdf.to_csv(RES / "v4_r6_ml_ic.csv", index=False)
    print(icdf.round(4).to_string(index=False), flush=True)

    # S_RidgeON 가중치
    pred_on = {d: g.set_index("code")["pred_on"].astype(float) for d, g in pr.groupby("sd")}
    rows_w = {}
    for a, b in ctx["q_pairs"]:
        sel = V4.select_final(ctx, a, screen="none")  # clean_mcap + vol60 drop
        if sel is None or len(sel) < 25:
            continue
        if a.year >= 2016 and a in pred_on:
            pm = pred_on[a].reindex(sel.index).dropna()
            if len(pm) >= 60:
                sel = sel.drop(pm.nsmallest(30).index)
        if len(sel) < 25:
            continue
        z = L.factor_z(f, a, sel.index.tolist())
        if z.notna().sum() < 20:
            continue
        w = sel * np.exp(0.5 * z.reindex(sel.index).fillna(0.0))
        rows_w[b] = w / w.sum()
    W_sr = pd.DataFrame.from_dict(rows_w, orient="index").fillna(0.0)
    out, m = L.run_bt(W_sr, p, cost=V4.NET, exposure=ctx["light_e"], max_weight=0.30, **BASE_CFG)
    r = V4.summarize(out["nav"], "S_RidgeON", m)
    for kk, v in V4.extended_metrics(out["nav"], knav).items():
        r["full_" + kk] = v
    for kk, v in V4.extended_metrics(out["nav"], knav, start=V4.OOS_START).items():
        r["oos_" + kk] = v
    out["nav"].to_csv(RES / "v4_r6_nav_S_RidgeON.csv", header=["nav"])
    pd.DataFrame([r]).to_csv(RES / "v4_r6_ml_table.csv", index=False)
    print("\nS_RidgeON full %.2f/%.3f/%.1f oos %.2f/%.3f/%.1f SortinoO %.2f CalmarO %.2f effN %.1f turnover %.2f" % (
        r["cagr_full"] * 100, r["sharpe_full"], r["mdd_full"] * 100, r["oos_cagr"] * 100, r["oos_sharpe"], r["oos_mdd"] * 100,
        r["oos_sortino"], r["oos_calmar"], r["avg_eff_n"], r["ann_turnover"]), flush=True)
    print("meets 0.662:", bool(r["oos_sharpe"] >= 0.662), flush=True)
    print("DONE R6 part B", flush=True)


if __name__ == "__main__":
    main()
