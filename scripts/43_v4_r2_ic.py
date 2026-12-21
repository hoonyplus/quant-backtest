"""v4 R2 1단계: 수급 피처 F1~F5 IC 진단 (사전등록: results/v4_r2_preregistration.md).

- 1거래일 랙 피처(42_v4_investor_features.py에서 신호일 t-1까지로 계산됨).
- 1차 지평: 다음 분기 수익률(분기 신호일 3·6·9·12월 말). 선택 구간 2010~2015, 2016~2026은 선택 잠근 뒤 진단.
- 월별 다음 1개월 IC는 진단 전용.
- 잔차 IC: z3 구성요소(mom_12_1, -vol60, ma_gap200) + log mcap에 단면 회귀 후 잔차.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
import v3_lib as V3  # noqa: E402

RES = ROOT / "results"
FEATS = ["F1", "F2", "F3", "F4", "F5"]


def nw_tstat(x, lag=3):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return np.nan, np.nan
    mu = x.mean()
    xc = x - mu
    g0 = (xc @ xc) / n
    s = g0
    for l in range(1, lag + 1):
        gl = (xc[l:] @ xc[:-l]) / n
        s += 2 * (1 - l / (lag + 1)) * gl
    se = np.sqrt(max(s, 1e-18) / n)
    return mu, mu / se


def main():
    p = V3.load_panels_f32()
    f = V3.build_features_f32(p)
    L.attach_mcap(f, p["mcap"])
    close = p["close"]
    sd, ed = L.calendar(close)
    feats = pd.read_parquet(RES / "v4_investor_feats_signal.parquet")
    feats["code"] = feats["code"].astype(str)

    sd_all = [d for d in sd if d >= pd.Timestamp("2010-01-01")]
    next_sd = {sd_all[i]: sd_all[i + 1] for i in range(len(sd_all) - 1)}
    q_sd = [d for d in sd_all if d.month in (3, 6, 9, 12)]
    next_q = {q_sd[i]: q_sd[i + 1] for i in range(len(q_sd) - 1)}

    fmap = {d: g.set_index("code") for d, g in feats.groupby("sd")}

    def cross_section(d, horizon):
        uni = L.universe_at(f, d)
        g = fmap.get(d)
        raw = pd.DataFrame(index=uni)
        for k in FEATS:
            raw[k] = g[k].reindex(uni).astype(float) if g is not None else np.nan
        if horizon == "q":
            nd = next_q.get(d)
        else:
            nd = next_sd.get(d)
        if nd is None:
            return None
        raw["fwd"] = (close.loc[nd, uni].values / close.loc[d, uni].values) - 1.0
        raw["fwd_ex"] = raw["fwd"] - raw["fwd"].mean()
        # z3 구성요소 + log mcap (잔차화용)
        raw["z_mom"] = L.rank_z(f["r252_21"].loc[d, uni])
        raw["z_lv"] = L.rank_z(-f["vol60"].loc[d, uni])
        raw["z_tr"] = L.rank_z(f["ma_gap"].loc[d, uni])
        raw["log_mcap"] = np.log(p["mcap"].loc[d, uni].astype(float).clip(lower=1.0))
        # 1/99 winsorize
        for k in FEATS + ["z_mom", "z_lv", "z_tr", "log_mcap"]:
            v = raw[k].astype(float)
            lo, hi = v.quantile(0.01), v.quantile(0.99)
            raw[k] = v.clip(lo, hi)
        return raw

    detail = []
    for d in sd_all:
        for horizon in ["q", "m"]:
            cs = cross_section(d, horizon)
            if cs is None:
                continue
            miss = cs[FEATS].isna().mean().to_dict()
            for k in FEATS:
                x = cs[[k, "fwd", "fwd_ex"]].dropna()
                if len(x) < 30:
                    continue
                ic = spearmanr(x[k], x["fwd"]).statistic
                ic_ex = spearmanr(x[k], x["fwd_ex"]).statistic
                q = cs[k].rank(pct=True)
                hi = cs.loc[q >= 0.7, "fwd"].mean()
                lo = cs.loc[q <= 0.3, "fwd"].mean()
                # 잔차 IC
                sub = cs[[k, "z_mom", "z_lv", "z_tr", "log_mcap", "fwd"]].dropna()
                resid_ic = np.nan
                if len(sub) >= 40:
                    X = np.column_stack([np.ones(len(sub)), sub[["z_mom", "z_lv", "z_tr", "log_mcap"]].to_numpy(float)])
                    beta = np.linalg.lstsq(X, sub[k].to_numpy(float), rcond=None)[0]
                    res = sub[k].to_numpy(float) - X @ beta
                    resid_ic = spearmanr(res, sub["fwd"]).statistic
                detail.append({"sd": d, "year": d.year, "horizon": horizon, "feature": k, "n": len(x),
                               "ic_fwd": ic, "ic_ex": ic_ex, "spread_top30_bot30": hi - lo,
                               "resid_ic": resid_ic, "missing_share": miss[k]})
    det = pd.DataFrame(detail)
    det.to_csv(RES / "v4_r2_ic_detail.csv", index=False)

    def agg(sub, label):
        rows = []
        for k in FEATS:
            s = sub[sub["feature"] == k].sort_values("sd")
            x = s["ic_fwd"].to_numpy(float)
            mu = np.nanmean(x)
            sd_ = np.nanstd(x, ddof=1)
            t_simple = mu / sd_ * np.sqrt(np.isfinite(x).sum()) if np.isfinite(x).sum() > 2 else np.nan
            mu_nw, t_nw = nw_tstat(x, lag=3)
            r = s["resid_ic"].to_numpy(float)
            t_resid = np.nanmean(r) / np.nanstd(r, ddof=1) * np.sqrt(np.isfinite(r).sum()) if np.isfinite(r).sum() > 2 else np.nan
            rows.append({"period": label, "feature": k, "n_obs": int(np.isfinite(x).sum()),
                         "ic_mean": mu, "ic_std": sd_, "t_simple": t_simple, "t_nw3": t_nw,
                         "ic_pos_share": float(np.nanmean(x > 0)), "spread_mean": float(np.nanmean(s["spread_top30_bot30"])),
                         "ic_ex_mean": float(np.nanmean(s["ic_ex"])),
                         "resid_ic_mean": float(np.nanmean(r)), "resid_t": t_resid,
                         "missing_share": float(np.nanmean(s["missing_share"]))})
        return pd.DataFrame(rows)

    out = []
    # 1차 지평: 분기 신호, 다음 분기 수익률
    q = det[det["horizon"] == "q"]
    out.append(agg(q[(q["year"] >= 2010) & (q["year"] <= 2015)], "Q_2010_2015_선택"))
    out.append(agg(q[(q["year"] >= 2016) & (q["year"] <= 2026)], "Q_2016_2026_진단"))
    out.append(agg(q, "Q_all_진단"))
    # 월별 다음 1개월 IC (진단 전용)
    m = det[det["horizon"] == "m"]
    out.append(agg(m[(m["year"] >= 2010) & (m["year"] <= 2015)], "M1_2010_2015_진단"))
    out.append(agg(m[(m["year"] >= 2016) & (m["year"] <= 2026)], "M1_2016_2026_진단"))
    summ = pd.concat(out, ignore_index=True)
    summ.to_csv(RES / "v4_r2_ic_summary.csv", index=False)
    pd.set_option("display.width", 300)
    print(summ.round(4).to_string(index=False))

    # F3/F4 와 F1/F2 정합성 진단 (상장주식수 변동 왜곡 점검)
    q_check = []
    for d in q_sd:
        cs = cross_section(d, "q")
        if cs is None:
            continue
        for a, b in [("F3", "F1"), ("F4", "F2")]:
            x = cs[[a, b]].dropna()
            if len(x) > 30:
                q_check.append({"sd": d, "pair": f"{a}_vs_{b}", "corr": spearmanr(x[a], x[b]).statistic})
    qc = pd.DataFrame(q_check)
    if len(qc):
        print("\nF3/F4 vs F1/F2 rank corr (quarterly signal) summary:")
        print(qc.groupby("pair")["corr"].describe().round(3).to_string())
    print("\nDONE v4 R2 IC", flush=True)


if __name__ == "__main__":
    main()
