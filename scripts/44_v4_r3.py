"""v4 R3: (A) breadth 레짐 게이트 변형 1개, (B) 신규 가격 피처 5후보 IC 진단, (c) 업종 중립 IC 진단(비적용).

사전등록: results/v4_r3_preregistration.md
- BreadthGate: 유니버스 중 200일선 위 비율 < 30% → e=0.5 (월간), 아니면 1.0. REG_G 대체(BASE 대비 비교).
- 신규 피처(신호일 sd 종가까지): ON_126, ID_126, RAM, HIGH52, R2_126, DBETA.
  선택 IC는 2010~2015 분기 표본, 2016~2026은 진단. 잔차 IC는 기존 3팩터·주요 가격 피처·log mcap에 대해.
- 업종 중립 모멘텀: 현재 업종 분류(naver_industry.json) 소급 한계 명시, IC 진단만.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
import v3_lib as V3  # noqa: E402
import v4_lib as V4  # noqa: E402
from engine import metrics as metrics_v1  # noqa: E402

RES = ROOT / "results"
FEATS = ["ON_126", "ID_126", "RAM", "HIGH52", "R2_126", "DBETA"]
PRE_SIGN = {"ON_126": -1, "ID_126": +1, "RAM": +1, "HIGH52": +1, "R2_126": +1, "DBETA": -1}


def nw_tstat(x, lag=3):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return np.nan
    mu = x.mean()
    xc = x - mu
    s = (xc @ xc) / n
    for l in range(1, lag + 1):
        gl = (xc[l:] @ xc[:-l]) / n
        s += 2 * (1 - l / (lag + 1)) * gl
    se = np.sqrt(max(s, 1e-18) / n)
    return mu / se


def main():
    ctx = V4.make_ctx()
    p, f, close, cal = ctx["p"], ctx["f"], ctx["close"], ctx["cal"]
    sd, ed = ctx["sd"], ctx["ed"]
    sd_all = [d for d in sd if d >= pd.Timestamp("2010-01-01")]
    next_sd = {sd_all[i]: sd_all[i + 1] for i in range(len(sd_all) - 1)}
    q_sd = [d for d in sd_all if d.month in (3, 6, 9, 12)]
    next_q = {q_sd[i]: q_sd[i + 1] for i in range(len(q_sd) - 1)}

    # ---------- (A) breadth gate ----------
    breadth = {}
    for d in sd:
        uni = L.universe_at(f, d)
        if len(uni) >= 50:
            mg = f["ma_gap"].loc[d, uni].astype(float)
            breadth[d] = float((mg > 0).mean())
    b = pd.Series(breadth)
    gate_b = b < 0.30
    e_map = {}
    for a, bd in zip(sd, ed):
        if bd < pd.Timestamp(V4.BT_START):
            continue
        if a in b.index:
            e_map[bd] = 0.5 if gate_b.loc[a] else 1.0
        else:
            e_map[bd] = 1.0
    b_e = pd.Series(e_map)
    print("breadth gate active months:", int(gate_b.sum()), "of", len(b), "| breadth<0.3 min/max breadth:",
          round(b[gate_b].min(), 3) if gate_b.any() else None, round(b[gate_b].max(), 3) if gate_b.any() else None)
    reg_gate = (ctx["light_e"] < 1.0)
    common = b_e.index.intersection(reg_gate.index)
    print("REG_G gate months:", int(reg_gate.reindex(common).sum()), "| overlap with breadth gate:",
          int(((b_e.reindex(common) < 1) & reg_gate.reindex(common)).sum()),
          "| breadth_only:", int(((b_e.reindex(common) < 1) & ~reg_gate.reindex(common)).sum()),
          "| REG_only:", int(((b_e.reindex(common) == 1) & reg_gate.reindex(common)).sum()), flush=True)

    W_base = V4.build_weights(ctx, screen="ridge")
    out_b, m_b = L.run_bt(W_base, p, cost=V4.NET, partial=1.0, band_rel=0.2, band_abs=0.0005, min_trade=0.05,
                          max_weight=0.30, exposure=b_e)
    nav_b = out_b["nav"]
    nav_b.to_csv(RES / "v4_r3_nav_BreadthGate.csv", header=["nav"])
    knav = L.idx_nav(p, "idx_k200")
    rk = metrics_v1(knav)
    ro = V4.V3.oos_monthly(knav)
    ko = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS25_END], "KOSPI200")
    k24 = V4.V3.monthly_metrics(ro.loc[V4.OOS_START:V4.OOS16_24_END], "KOSPI200")
    k26 = V4.V3.monthly_metrics(ro.loc["2025-01-31":V4.OOS25_END], "KOSPI200")
    k = {"cagr_full": rk["cagr"], "sharpe_full": rk["sharpe"], "mdd_full": rk["mdd"],
         "oos_cagr": ko["cagr"], "oos_sharpe": ko["sharpe"], "oos_mdd": ko["mdd"],
         "oos1624_cagr": k24["cagr"], "oos1624_sharpe": k24["sharpe"], "oos2526_cagr": k26["cagr"], "oos2526_sharpe": k26["sharpe"]}
    # BASE 재계산(비교용)
    out_0, m_0 = L.run_bt(W_base, p, cost=V4.NET, partial=1.0, band_rel=0.2, band_abs=0.0005, min_trade=0.05,
                          max_weight=0.30, exposure=ctx["light_e"])
    rows = [V4.summarize(out_0["nav"], "BASE_FINAL_cap30", m_0), V4.summarize(nav_b, "BreadthGate", m_b)]
    tab = pd.DataFrame(rows)
    ver = [V4.verdict_row(r, k) for _, r in tab.iterrows()]
    tab.to_csv(RES / "v4_r3_gate_table.csv", index=False)
    pd.DataFrame(ver).to_csv(RES / "v4_r3_gate_verdict.csv", index=False)
    pd.set_option("display.width", 300)
    print("\n=== BreadthGate table ===")
    print(tab.round(3).to_string(index=False))
    print(pd.DataFrame(ver).to_string(index=False), flush=True)

    # ---------- (B) 신규 가격 피처 계산 ----------
    # 일별 수익률 기반 구성요소
    log_open = np.log(p["open_ff"].where(p["open_ff"] > 0))
    log_close = np.log(close.where(close > 0))
    on_ret = (log_open - log_close.shift(1)).astype(np.float32)
    id_ret = (log_close - log_open).astype(np.float32)
    on126 = on_ret.rolling(126, min_periods=100).sum()
    id126 = id_ret.rolling(126, min_periods=100).sum()
    ram = (f["r252_21"] / f["vol60"].where(f["vol60"] > 0)).astype(np.float32)
    high52 = (close / close.rolling(252, min_periods=150).max() - 1.0).astype(np.float32)

    # 추세 품질 R²: 최근 126일 ln(close) ~ 시간 추세의 결정계수
    x = pd.Series(np.arange(len(cal), dtype=np.float64), index=cal)
    xbar = x.rolling(126, min_periods=100).mean()
    ybar = log_close.rolling(126, min_periods=100).mean()
    xy = log_close.mul(x, axis=0)
    xybar = xy.rolling(126, min_periods=100).mean()
    cov = xybar.sub(ybar.mul(xbar, axis=0))
    vx = x.pow(2).rolling(126, min_periods=100).mean().sub(xbar.pow(2))
    vy = log_close.pow(2).rolling(126, min_periods=100).mean().sub(ybar.pow(2))
    r2 = cov.pow(2).div(vy.mul(vx, axis=0)).clip(0, 1).astype(np.float32)
    del xy, xybar, cov, vx, vy, ybar, xbar
    gc.collect()

    # 하방 베타: 시장(KOSPI200) 하락일만 대상 252일 공분산/분산
    k2r = p["idx_k200"]["close"].pct_change()
    ret = p["ret"]
    down_mask = (k2r < 0).astype(np.float32)
    mk = k2r.mul(down_mask)
    r_d = ret.mul(down_mask, axis=0)
    cov_d = r_d.rolling(252, min_periods=120).mean().sub(ret.rolling(252, min_periods=120).mean().mul(mk.rolling(252, min_periods=120).mean(), axis=0))
    var_d = (k2r.pow(2).mul(down_mask)).rolling(252, min_periods=120).mean().sub(mk.rolling(252, min_periods=120).mean().pow(2))
    dbeta = cov_d.div(var_d.replace(0, np.nan), axis=0).astype(np.float32)
    n_down = down_mask.rolling(252, min_periods=120).sum()
    dbeta = dbeta.where(n_down >= 60)
    del cov_d, var_d, r_d, mk, n_down
    gc.collect()

    feat_daily = {"ON_126": on126, "ID_126": id126, "RAM": ram, "HIGH52": high52, "R2_126": r2, "DBETA": dbeta}

    # 거래대금(분할보정) 및 로그 시총 (잔차화용 기존 피처)
    to_daily = ctx["to20"] * 20.0  # 근사: 20일 평균 × 20 = 20일 합 (평균 거래대금 ×20)
    log_mcap = np.log(p["mcap"].astype(float).where(p["mcap"] > 0))
    vol_ratio = (f["vol40"] / f["vol252"].where(f["vol252"] > 0)).astype(np.float32)

    # 업종 분류(진단용)
    ind_map = json.loads((ROOT / "data" / "naver_industry.json").read_text())
    ind_code = pd.Series({c: (v.get("industryCode") or "NA") for c, v in ind_map.items()})

    def build_cs(d, horizon):
        uni = L.universe_at(f, d)
        nd = next_q.get(d) if horizon == "q" else next_sd.get(d)
        if nd is None:
            return None
        cs = pd.DataFrame(index=uni)
        for kfeat, mat in feat_daily.items():
            cs[kfeat] = mat.loc[d, uni].astype(float)
        cs["fwd"] = close.loc[nd, uni].values / close.loc[d, uni].values - 1.0
        cs["ind"] = ind_code.reindex(uni).fillna("NA").values
        # 기존 피처(잔차화용): z3 구성요소 + log mcap + r21, r126_21, vol40, vol60, vol_ratio, log_to20, to_ratio
        cs["z_mom"] = L.rank_z(f["r252_21"].loc[d, uni])
        cs["z_lv"] = L.rank_z(-f["vol60"].loc[d, uni])
        cs["z_tr"] = L.rank_z(f["ma_gap"].loc[d, uni])
        cs["log_mcap"] = log_mcap.loc[d, uni].values
        cs["z_r21"] = L.rank_z(f["r21"].loc[d, uni])
        cs["z_r126"] = L.rank_z(f["r126_21"].loc[d, uni])
        cs["z_vol40"] = L.rank_z(f["vol40"].loc[d, uni])
        cs["z_vol60"] = L.rank_z(f["vol60"].loc[d, uni])
        cs["z_volratio"] = L.rank_z(vol_ratio.loc[d, uni])
        cs["z_logto"] = L.rank_z(np.log(to_daily.loc[d, uni].clip(lower=1.0)))
        return cs

    # 업종 중립 모멘텀(진단): mom_12_1 z − 업종 평균 z
    detail = []
    ind_rows = []
    for d in sd_all:
        for horizon in ["q", "m"]:
            cs = build_cs(d, horizon)
            if cs is None:
                continue
            # winsorize
            for kf in FEATS:
                v = cs[kf].astype(float)
                lo, hi = v.quantile(0.01), v.quantile(0.99)
                cs[kf] = v.clip(lo, hi)
            # 업종 중립 모멘텀: 전체 유니버스 단면 rank_z(mom_12_1) − 업종평균
            z_mom_raw = L.rank_z(f["r252_21"].loc[d, cs.index])
            ind_mean = z_mom_raw.groupby(cs["ind"]).transform("mean")
            cs["IND_mom"] = z_mom_raw - ind_mean
            for kf in FEATS + ["IND_mom"]:
                x = cs[[kf, "fwd"]].dropna()
                if len(x) < 30:
                    continue
                ic = spearmanr(x[kf], x["fwd"]).statistic
                qq = cs[kf].rank(pct=True)
                spread = cs.loc[qq >= 0.7, "fwd"].mean() - cs.loc[qq <= 0.3, "fwd"].mean()
                # 잔차 IC (기존 피처 z들에 단면 회귀)
                cov_cols = ["z_mom", "z_lv", "z_tr", "log_mcap", "z_r21", "z_r126", "z_vol40", "z_vol60", "z_volratio", "z_logto"]
                sub = cs[[kf, "fwd"] + cov_cols].dropna()
                resid_ic = np.nan
                if len(sub) >= 60:
                    X = np.column_stack([np.ones(len(sub)), sub[cov_cols].to_numpy(float)])
                    beta = np.linalg.lstsq(X, sub[kf].to_numpy(float), rcond=None)[0]
                    res = sub[kf].to_numpy(float) - X @ beta
                    resid_ic = spearmanr(res, sub["fwd"]).statistic
                detail.append({"sd": d, "year": d.year, "horizon": horizon, "feature": kf, "n": len(x),
                               "ic_fwd": ic, "spread": spread, "resid_ic": resid_ic})
        if d.year == 2010 and d.month == 6:
            print("...cs progress", d.date(), flush=True)
    det = pd.DataFrame(detail)
    det.to_csv(RES / "v4_r3_feat_ic_detail.csv", index=False)

    def agg(sub, label):
        out = []
        for kf in FEATS + ["IND_mom"]:
            s = sub[sub["feature"] == kf].sort_values("sd")
            if len(s) == 0:
                continue
            x = s["ic_fwd"].to_numpy(float)
            r = s["resid_ic"].to_numpy(float)
            n = int(np.isfinite(x).sum())
            out.append({"period": label, "feature": kf, "pre_sign": PRE_SIGN.get(kf, 1), "n_obs": n,
                        "ic_mean": float(np.nanmean(x)), "t_simple": float(np.nanmean(x) / np.nanstd(x, ddof=1) * np.sqrt(n)),
                        "t_nw3": float(nw_tstat(x, 3)), "ic_pos_share": float(np.nanmean(x > 0)),
                        "spread_mean": float(np.nanmean(s["spread"])),
                        "resid_ic_mean": float(np.nanmean(r)),
                        "resid_t": float(np.nanmean(r) / np.nanstd(r, ddof=1) * np.sqrt(np.isfinite(r).sum())),
                        "sign_ok_sel": bool(np.sign(np.nanmean(x)) == PRE_SIGN.get(kf, 1))})
        return pd.DataFrame(out)

    q = det[det["horizon"] == "q"]
    m = det[det["horizon"] == "m"]
    summ = pd.concat([
        agg(q[q["year"] <= 2015], "Q_2010_2015_선택"),
        agg(q[q["year"] >= 2016], "Q_2016_2026_진단"),
        agg(m[m["year"] <= 2015], "M1_2010_2015_진단"),
        agg(m[m["year"] >= 2016], "M1_2016_2026_진단"),
    ], ignore_index=True)
    summ.to_csv(RES / "v4_r3_feat_ic_summary.csv", index=False)
    print("\n=== v4 R3 new feature IC ===")
    print(summ.round(4).to_string(index=False))
    print("\nDONE v4 R3", flush=True)


if __name__ == "__main__":
    main()
