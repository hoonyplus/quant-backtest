"""v6 IC 선행 진단 — 새 피처(D_narrow) IC·커버리지 + 기존 v5 피처 재현.

사전등록: results/v6_preregistration.md §3-1 ("새 피처는 백테스트 전 IC·커버리지를 먼저 보고").
- 표본: 2016-03-31 ~ 2026-06-30 분기 말(다음 분기 수익률), 유니버스 in_universe(상위 200) n≥30.
- 피처: v5 13개 + 좁은 희석 diln_90/180/365(건수) · diln_180_flag.
- 지표: Spearman IC 평균, 단순 t, NW lag3 t, 상·하위 30% 스프레드, 잔차 IC(v4 R3 공변량), 커버리지.
- 구간: 선택 2016-06~2019-12 / 검증 2020-03~2026-06 / 전체.
산출: results/v6_ic_detail.csv, results/v6_ic_summary.csv, results/v6_ic_narrow.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
import v4_lib as V4  # noqa: E402

RES = ROOT / "results"
OD = ROOT / "data" / "opendart"
FEATS = ["roe", "opm", "debt_ratio", "rev_yoy", "op_yoy", "ep", "bp", "Q", "G", "V",
         "dil_180", "diln_180_flag", "diln_90", "diln_180", "diln_365", "risk_180", "buy_180"]
PRE_SIGN = {"roe": 1, "opm": 1, "debt_ratio": -1, "rev_yoy": 1, "op_yoy": 1, "ep": 1, "bp": 1,
            "Q": 1, "G": 1, "V": 1, "dil_180": -1, "diln_180_flag": -1, "diln_90": -1, "diln_180": -1,
            "diln_365": -1, "risk_180": -1, "buy_180": 1}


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


def add_composites(cs):
    def rz(s, sign=1):
        return L.rank_z(s * sign, clip=2.5)
    cs["zQ"] = pd.concat([rz(cs["roe"]), rz(cs["opm"]), rz(cs["debt_ratio"], -1)], axis=1).mean(axis=1, skipna=True)
    cs["zG"] = pd.concat([rz(cs["rev_yoy"]), rz(cs["op_yoy"])], axis=1).mean(axis=1, skipna=True)
    cs["zV"] = pd.concat([rz(cs["ep"]), rz(cs["bp"])], axis=1).mean(axis=1, skipna=True)
    cs["Q"], cs["G"], cs["V"] = cs["zQ"], cs["zG"], cs["zV"]
    return cs


def main():
    ctx = V4.make_ctx()
    p, f, close = ctx["p"], ctx["f"], ctx["close"]
    sd_all = [d for d in ctx["sd"] if d >= pd.Timestamp("2016-01-01")]
    q_sd = [d for d in sd_all if d.month in (3, 6, 9, 12)]
    next_q = {q_sd[i]: q_sd[i + 1] for i in range(len(q_sd) - 1)}

    fund = pd.read_parquet(OD / "fund_pit.parquet")
    discl = pd.read_parquet(OD / "discl_pit.parquet")
    narr = pd.read_parquet(OD / "discl_narrow_pit.parquet")
    feats = fund.merge(discl[["sd", "code", "dil_180", "risk_180", "buy_180"]], on=["sd", "code"], how="outer")
    feats = feats.merge(narr[["sd", "code", "diln_90", "diln_180", "diln_365", "diln_180_flag"]],
                        on=["sd", "code"], how="outer")
    feats["sd"] = pd.to_datetime(feats["sd"])
    feats = feats.set_index(["sd", "code"])

    log_mcap = np.log(p["mcap"].astype(float).where(p["mcap"] > 0))
    vol_ratio = (f["vol40"] / f["vol252"].where(f["vol252"] > 0)).astype(np.float32)

    detail = []
    for d in q_sd:
        if d not in next_q or d < pd.Timestamp("2016-03-31"):
            continue
        nd = next_q[d]
        uni = L.universe_at(f, d)
        if len(uni) < 30:
            continue
        cs = pd.DataFrame(index=uni)
        sub = feats.reindex(pd.MultiIndex.from_product([[d], uni], names=["sd", "code"]))
        sub.index = sub.index.droplevel(0)
        for c in ["roe", "opm", "debt_ratio", "rev_yoy", "op_yoy", "ep", "bp"]:
            cs[c] = pd.to_numeric(sub[c], errors="coerce").astype(float)
        cs["dil_180"] = sub["dil_180"].fillna(0).astype(float)
        cs["risk_180"] = sub["risk_180"].fillna(0).astype(float)
        cs["buy_180"] = sub["buy_180"].fillna(0).astype(float)
        cs["diln_180_flag"] = sub["diln_180_flag"].fillna(0).astype(float)
        for c in ["diln_90", "diln_180", "diln_365"]:
            cs[c] = sub[c].fillna(0).astype(float)
        cs = add_composites(cs)
        cs["fwd"] = close.loc[nd, uni].values / close.loc[d, uni].values - 1.0
        cs["z_mom"] = L.rank_z(f["r252_21"].loc[d, uni])
        cs["z_lv"] = L.rank_z(-f["vol60"].loc[d, uni])
        cs["z_tr"] = L.rank_z(f["ma_gap"].loc[d, uni])
        cs["log_mcap"] = log_mcap.loc[d, uni].values
        cs["z_r21"] = L.rank_z(f["r21"].loc[d, uni])
        cs["z_r126"] = L.rank_z(f["r126_21"].loc[d, uni])
        cs["z_vol40"] = L.rank_z(f["vol40"].loc[d, uni])
        cs["z_vol60"] = L.rank_z(f["vol60"].loc[d, uni])
        cs["z_volratio"] = L.rank_z(vol_ratio.loc[d, uni])
        cs["z_logto"] = L.rank_z(np.log(ctx["to20"].loc[d, uni].astype(float).clip(lower=1.0)))
        cov_cols = ["z_mom", "z_lv", "z_tr", "log_mcap", "z_r21", "z_r126", "z_vol40", "z_vol60", "z_volratio", "z_logto"]
        for kf in FEATS:
            x = cs[[kf, "fwd"]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(x) < 30:
                continue
            ic = spearmanr(x[kf], x["fwd"]).statistic
            qq = cs[kf].rank(pct=True)
            spread = cs.loc[qq >= 0.7, "fwd"].mean() - cs.loc[qq <= 0.3, "fwd"].mean()
            subr = cs[[kf, "fwd"] + cov_cols].replace([np.inf, -np.inf], np.nan).dropna()
            resid_ic = np.nan
            if len(subr) >= 60 and subr[kf].std() > 0:
                X = np.column_stack([np.ones(len(subr)), subr[cov_cols].to_numpy(float)])
                beta = np.linalg.lstsq(X, subr[kf].to_numpy(float), rcond=None)[0]
                res = subr[kf].to_numpy(float) - X @ beta
                resid_ic = spearmanr(res, subr["fwd"]).statistic
            detail.append({"sd": d, "year": d.year, "feature": kf, "n": len(x), "ic_fwd": ic,
                           "spread": spread, "resid_ic": resid_ic, "coverage_pct": len(x) / len(uni) * 100})
        print(d.date(), "n_uni", len(uni), "done", flush=True)

    det = pd.DataFrame(detail)
    det.to_csv(RES / "v6_ic_detail.csv", index=False)

    periods = {
        "sel_2016_2019": ("2016-06-01", "2019-12-31"),
        "val_2020_2026": ("2020-01-01", "2026-12-31"),
        "full_2016_2026": ("2016-06-01", "2026-12-31"),
    }
    rows = []
    for label, (a, b) in periods.items():
        sub = det[(det["sd"] >= a) & (det["sd"] <= b)]
        for kf in FEATS:
            s = sub[sub["feature"] == kf].sort_values("sd")
            x = s["ic_fwd"].to_numpy(float)
            r = s["resid_ic"].to_numpy(float)
            n = int(np.isfinite(x).sum())
            if n == 0:
                continue
            rows.append({"period": label, "feature": kf, "pre_sign": PRE_SIGN.get(kf, 1), "n_obs": n,
                         "ic_mean": float(np.nanmean(x)),
                         "t_simple": float(np.nanmean(x) / np.nanstd(x, ddof=1) * np.sqrt(n)) if np.nanstd(x) > 0 else np.nan,
                         "t_nw3": float(nw_tstat(x, 3)),
                         "ic_pos_share": float(np.nanmean(x > 0)),
                         "spread_mean": float(np.nanmean(s["spread"])),
                         "resid_ic_mean": float(np.nanmean(r)),
                         "resid_t": float(np.nanmean(r) / np.nanstd(r, ddof=1) * np.sqrt(np.isfinite(r).sum())) if np.nanstd(r) > 0 else np.nan,
                         "sign_ok": bool(np.sign(np.nanmean(x)) == PRE_SIGN.get(kf, 1))})
    summ = pd.DataFrame(rows)
    summ.to_csv(RES / "v6_ic_summary.csv", index=False)

    narr_feats = ["dil_180", "diln_180_flag", "diln_90", "diln_180", "diln_365", "V", "ep", "bp"]
    nar = summ[summ["feature"].isin(narr_feats)].copy()
    nar.to_csv(RES / "v6_ic_narrow.csv", index=False)

    pd.set_option("display.width", 320)
    for label in periods:
        print("\n===", label, "===")
        print(summ[(summ["period"] == label) & (summ["feature"].isin(["V", "ep", "bp", "dil_180", "diln_180_flag", "diln_90", "diln_180", "diln_365"]))]
              .round(4).to_string(index=False))
    print("\ncoverage mean% (full):", det.groupby("feature")["coverage_pct"].mean().round(1).to_dict())
    print("\nDONE IC", flush=True)


if __name__ == "__main__":
    main()
