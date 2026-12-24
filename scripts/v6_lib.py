"""v6 공통 라이브러리 — 레지스트리(DSR), 부트스트랩, 비용 모델, 주기 신호일.

v3·v4·v5 레지스트리(N=111)를 그대로 이어받아 v6 변형을 가산한다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
import v4_lib as V4  # noqa: E402
import engine_v2 as E2  # noqa: E402

RES = ROOT / "results"
OD = ROOT / "data" / "opendart"
HOLDOUT_START = "2020-01-31"
BASE_CFG = dict(partial=1.0, band_rel=0.2, band_abs=0.0005, min_trade=0.05)
N_BOOT, BLOCK, SEED = 2000, 12, 12345

# 비용 민감도: 거래비용 0× / 0.5× / 1× / 2× (수수료·슬리피지·거래세를 같은 배율)
GROSS = E2.NO_COST
HALF = E2.CostModel(0.00015 * 0.5, 0.001 * 0.5, lambda d: 0.5 * E2.kospi_tax_rate(d), "half")
NET = V4.NET
DOUBLE = E2.CostModel(0.00015 * 2.0, 0.001 * 2.0, lambda d: 2.0 * E2.kospi_tax_rate(d), "double")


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
        s += 2 * (1 - l / (lag + 1)) * ((xc[l:] @ xc[:-l]) / n)
    se = np.sqrt(max(s, 1e-18) / n)
    return float(mu / se)


def boot_pair(nav, bench, start=None, n_boot=N_BOOT, block=BLOCK, seed=SEED):
    """KOSPI200 대비 월간 초과수익 블록 부트스트랩 (v5 66_v5_experiments.boot_pair와 동일)."""
    ra = V4.V3.monthly_ret(nav).dropna()
    rb = V4.V3.monthly_ret(bench).dropna()
    idx = ra.index.intersection(rb.index)
    if start is not None:
        idx = idx[idx >= pd.Timestamp(start)]
    a, b = ra.loc[idx].to_numpy(float), rb.loc[idx].to_numpy(float)
    n = len(a)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    alphas, srs = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        st = rng.integers(0, n - block + 1, size=nb)
        seg = np.concatenate([np.arange(s, s + block) for s in st])[:n]
        aa, bb = a[seg], b[seg]
        alphas[i] = (aa - bb).mean() * 12.0
        srs[i] = aa.mean() / aa.std(ddof=1) * np.sqrt(12.0) - bb.mean() / bb.std(ddof=1) * np.sqrt(12.0)
    return {"alpha_ann": float((a - b).mean() * 12.0), "alpha_ci_lo": float(np.percentile(alphas, 2.5)),
            "alpha_ci_hi": float(np.percentile(alphas, 97.5)), "p_alpha_gt0": float((alphas > 0).mean()),
            "sharpe_obs": float(a.mean() / a.std(ddof=1) * np.sqrt(12.0)),
            "sharpe_diff_ci_lo": float(np.percentile(srs, 2.5)), "sharpe_diff_ci_hi": float(np.percentile(srs, 97.5)),
            "p_sharpe_diff_gt0": float((srs > 0).mean()), "n_months": int(n)}


def paired_boot(ra, rb, start=None, n_boot=N_BOOT, block=BLOCK, seed=SEED):
    """기준선 대비 짝지은(paired) 월간 수익률 차이의 블록 부트스트랩 (v5.1 70번과 동일)."""
    idx = ra.index.intersection(rb.index)
    if start is not None:
        idx = idx[idx >= pd.Timestamp(start)]
    a, b = ra.loc[idx].to_numpy(float), rb.loc[idx].to_numpy(float)
    n = len(a)
    d = a - b
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    diffs, srs = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        st = rng.integers(0, n - block + 1, size=nb)
        seg = np.concatenate([np.arange(s, s + block) for s in st])[:n]
        aa, bb = a[seg], b[seg]
        diffs[i] = (aa - bb).mean() * 12.0
        srs[i] = aa.mean() / aa.std(ddof=1) * np.sqrt(12.0) - bb.mean() / bb.std(ddof=1) * np.sqrt(12.0)
    sr_a = a.mean() / a.std(ddof=1) * np.sqrt(12.0)
    sr_b = b.mean() / b.std(ddof=1) * np.sqrt(12.0)
    return {"diff_ann": float(d.mean() * 12.0), "diff_ci_lo": float(np.percentile(diffs, 2.5)),
            "diff_ci_hi": float(np.percentile(diffs, 97.5)), "p_diff_gt0": float((diffs > 0).mean()),
            "sharpe_diff_obs": float(sr_a - sr_b),
            "sharpe_diff_ci_lo": float(np.percentile(srs, 2.5)), "sharpe_diff_ci_hi": float(np.percentile(srs, 97.5)),
            "p_sharpe_diff_gt0": float((srs > 0).mean()), "diff_nw3_t": nw_tstat(d, 3), "n_months": int(n)}


def load_registry():
    """v3·v4·v5.1 레지스트리 (전략명 중복 제거). v5.1 기준 N=111."""
    trial = {}
    for fn, col in [("v3_r3_table.csv", "oos_sharpe"), ("v3_r4_table.csv", "oos_sharpe"), ("v3_r5_table.csv", "oos_sharpe"),
                    ("v3_r7_table.csv", "oos_sharpe"), ("v3_r9_table.csv", "oos_sharpe"), ("v3_r10_table.csv", "oos_sharpe")]:
        fp = RES / fn
        if fp.exists():
            d = pd.read_csv(fp)
            if col in d.columns:
                for _, r in d.iterrows():
                    if pd.notna(r.get(col)):
                        trial.setdefault("v3:" + str(r["strategy"]), float(r[col]))
    for fn in ["v3_r1_oos_metrics.csv", "v3_r2_oos_metrics.csv"]:
        fp = RES / fn
        if fp.exists():
            d = pd.read_csv(fp)
            if "window" in d.columns:
                d = d[d["window"].astype(str).str.contains("OOS")]
            for _, r in d.iterrows():
                if pd.notna(r.get("sharpe")):
                    trial.setdefault("v3:" + str(r["strategy"]), float(r["sharpe"]))
    for fn in ["v4_r1_table.csv", "v4_r3_gate_table.csv", "v4_r3_apply_table.csv", "v4_r4_robust_table.csv",
               "v4_r6_table.csv", "v4_r7_table.csv", "v4_r10_table.csv"]:
        fp = RES / fn
        if not fp.exists():
            continue
        d = pd.read_csv(fp)
        for _, r in d.iterrows():
            if str(r.get("strategy")) in ("KOSPI200", "nan") or pd.isna(r.get("oos_sharpe")):
                continue
            trial.setdefault("v4:" + str(r["strategy"]), float(r["oos_sharpe"]))
    for fn, pref in [("v5_ablation_table.csv", "v5r1"), ("v5_r2_table.csv", "v5r2")]:
        fp = RES / fn
        if not fp.exists():
            continue
        d = pd.read_csv(fp)
        for _, r in d.iterrows():
            if str(r["strategy"]).startswith("V5_"):
                trial.setdefault(pref + ":" + str(r["strategy"]), float(r["oos_sharpe"]))
    for fn in ["v5_r2_screen_neighbors.csv"]:
        fp = RES / fn
        if fp.exists():
            d = pd.read_csv(fp)
            for _, r in d.iterrows():
                if str(r["strategy"]) in ("V_screen10", "V_screen30"):
                    trial.setdefault("v5neighbor:" + str(r["strategy"]), float(r["oos_sharpe"]))
    return trial


def add_v6_trials(trial, v6_sharpes: dict):
    trial = dict(trial)
    for k, v in v6_sharpes.items():
        trial["v6:" + str(k)] = float(v)
    return trial


def dsr_from_trials(nav, trial_sr_ann, N=None, scope="oos"):
    """Deflated Sharpe (v5와 같은 sr0 산식). scope: 'oos' | 'full'."""
    rs = V4.V3.monthly_ret(nav)
    r_ = rs.loc[V4.OOS_START:].to_numpy() if scope == "oos" else rs.to_numpy()
    sr_m = r_.mean() / r_.std(ddof=1)
    sk, ku = float(pd.Series(r_).skew()), float(pd.Series(r_).kurt() + 3.0)
    tr = np.asarray(trial_sr_ann, dtype=float) / np.sqrt(12.0)
    N_ = int(N if N is not None else len(tr))
    g = 0.5772156649
    # N이 레지스트리보다 큰 경우(민감도) sr0를 분위수 배수로 스케일
    var = np.var(tr, ddof=1)
    mult = (1 - g) * norm.ppf(1 - 1 / N_) + g * norm.ppf(1 - 1 / (N_ * np.e))
    sr0 = np.sqrt(var) * mult
    z = (sr_m - sr0) * np.sqrt(len(r_) - 1) / np.sqrt(1 - sk * sr_m + (ku - 1) / 4 * sr_m ** 2)
    return {"scope": scope, "T": int(len(r_)), "N_trials": N_, "sr0_ann": float(sr0 * np.sqrt(12.0)),
            "sr_obs_ann": float(sr_m * np.sqrt(12.0)), "dsr_prob": float(norm.cdf(z)), "z": float(z)}


def shift_exec(ctx, idx, n=1):
    cal = ctx["cal"]
    out = []
    for d in idx:
        pos = cal.get_loc(d)
        out.append(cal[pos + n] if pos + n < len(cal) else pd.NaT)
    return pd.DatetimeIndex(out)


def shift_series(s, cal, n=1):
    out = []
    for d in s.index:
        pos = cal.get_loc(d)
        out.append(cal[pos + n] if pos + n < len(cal) else pd.NaT)
    r = pd.Series(s.values, index=pd.DatetimeIndex(out)).dropna()
    return r[~r.index.duplicated(keep="first")]


def shift_weights(ctx, W, n=1):
    W2 = W.copy()
    W2.index = shift_exec(ctx, W.index, n)
    return W2[~W2.index.isna()]


def make_exposure_ffill(monthly_e, rebal_index):
    """월간 REG_G 노출을 리밸런스 실행일에도 이어 붙인 노출 벡터.

    각 날짜 d의 노출 = d 이하 가장 최근 월간 노출값(ffill), 월간 노출일 이전은 1.0.
    """
    me = monthly_e.sort_index()
    idx = pd.DatetimeIndex(sorted(set(me.index) | set(pd.DatetimeIndex(rebal_index))))
    vals = []
    j, cur = 0, 1.0
    for d in idx:
        while j < len(me.index) and me.index[j] <= d:
            cur = float(me.iloc[j])
            j += 1
        vals.append(cur)
    return pd.Series(vals, index=idx)


def top2_conc(W, cap=0.30):
    t2 = []
    for _, row in W.iterrows():
        w = row[row > 0].astype(float)
        w = w / w.sum()
        w = E2._cap_weights(w, cap)
        t2.append(float(w.nlargest(2).sum()))
    return (float(np.mean(t2)), float(np.max(t2))) if t2 else (np.nan, np.nan)
