"""v5.1 추가 통계 — 기준선(FINAL_cap30_fix) 대비 짝지은(paired) 부트스트랩 + DSR 탐색량 민감도.

Muse PR #8 리뷰 반영:
- 기존 부트스트랩은 "전략 vs KOSPI200" 차이만 봤다. 정작 판정에 필요한 "전략 vs 기준선" 월간 수익률 차이의
  유의성을 같은 블록 부트스트랩(월간, block=12, 2000회, seed=12345)으로 낸다. 두 NAV의 월 수익률을 같은
  월에 짝지어(a−b) 리샘플링하는 paired 차이다.
- DSR은 N=111(전략명 중복 제거 레지스트리) 기준인데, 실제 탐색량은 IC 피처 탐색, R1/R2 설계, 이웃 진단(10/30%),
  v5.1 버그 수정 재실행까지 포함해 더 크다. N을 늘렸을 때 DSR이 어떻게 변하는지 민감도만 병기한다(본문 DSR은 N=111 유지).

입력: results/v5_nav_FINAL_cap30_fix.csv, v5_nav_V5_*.csv, v5_nav_V_screen10.csv, v5_nav_V_screen30.csv
      results/v5_r2_screen_neighbors_dsr.csv (N=111 sr0_ann 확인용)
산출: results/v5_paired_bootstrap.csv, results/v5_v51_dsr_sensitivity.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v4_lib as V4  # noqa: E402

RES = ROOT / "results"
HOLDOUT_START = "2020-01-31"
N_BOOT, BLOCK, SEED = 2000, 12, 12345

# 기준선 대비 비교 대상 (표시 이름 → NAV 파일)
VARIANTS = [
    ("V5_Q_tilt", "v5_nav_V5_Q_tilt.csv"),
    ("V5_Q_screen20", "v5_nav_V5_Q_screen20.csv"),
    ("V5_G_tilt", "v5_nav_V5_G_tilt.csv"),
    ("V5_V_tilt", "v5_nav_V5_V_tilt.csv"),
    ("V5_D_excl180", "v5_nav_V5_D_excl180.csv"),
    ("V5_D_pen180", "v5_nav_V5_D_pen180.csv"),
    ("V5_V_tilt1", "v5_nav_V5_V_tilt1.csv"),
    ("V5_V_screen20", "v5_nav_V5_V_screen20.csv"),
    ("V_screen10", "v5_nav_V_screen10.csv"),
    ("V_screen30", "v5_nav_V_screen30.csv"),
]


def load_nav(fn):
    s = pd.read_csv(RES / fn, index_col=0, parse_dates=True).iloc[:, 0]
    return s.dropna()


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


def paired_boot(ra, rb, start=None):
    """월간 수익률 a, b (같은 월 짝) → (a−b)의 블록 부트스트랩."""
    idx = ra.index.intersection(rb.index)
    if start is not None:
        idx = idx[idx >= pd.Timestamp(start)]
    a, b = ra.loc[idx].to_numpy(float), rb.loc[idx].to_numpy(float)
    n = len(a)
    d = a - b
    rng = np.random.default_rng(SEED)
    nb = int(np.ceil(n / BLOCK))
    diffs, srs = np.empty(N_BOOT), np.empty(N_BOOT)
    for i in range(N_BOOT):
        st = rng.integers(0, n - BLOCK + 1, size=nb)
        seg = np.concatenate([np.arange(s, s + BLOCK) for s in st])[:n]
        aa, bb = a[seg], b[seg]
        diffs[i] = (aa - bb).mean() * 12.0
        srs[i] = aa.mean() / aa.std(ddof=1) * np.sqrt(12.0) - bb.mean() / bb.std(ddof=1) * np.sqrt(12.0)
    sr_a = a.mean() / a.std(ddof=1) * np.sqrt(12.0)
    sr_b = b.mean() / b.std(ddof=1) * np.sqrt(12.0)
    return {
        "diff_ann": float(d.mean() * 12.0),
        "diff_ci_lo": float(np.percentile(diffs, 2.5)),
        "diff_ci_hi": float(np.percentile(diffs, 97.5)),
        "p_diff_gt0": float((diffs > 0).mean()),
        "sharpe_diff_obs": float(sr_a - sr_b),
        "sharpe_diff_ci_lo": float(np.percentile(srs, 2.5)),
        "sharpe_diff_ci_hi": float(np.percentile(srs, 97.5)),
        "p_sharpe_diff_gt0": float((srs > 0).mean()),
        "diff_nw3_t": nw_tstat(d, 3),
        "n_months": int(n),
    }


def dsr_sensitivity(navs):
    """N=111 기준 sr0를 앵커로 N을 키운 DSR 민감도(탐색량 과소계상 한계 명시용)."""
    anchor = pd.read_csv(RES / "v5_r2_screen_neighbors_dsr.csv")
    sr0_111 = float(anchor.loc[anchor["scope"] == "oos", "sr0_ann"].iloc[0])
    g = 0.5772156649

    def mult(N):
        return (1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * np.e))

    rows = []
    for nm in ["FINAL_cap30_fix", "V_screen10", "V_screen20", "V_screen30"]:
        nav = navs[nm]
        rs = V4.V3.monthly_ret(nav)
        for scope in ["oos", "full"]:
            r_ = rs.loc[V4.OOS_START:].to_numpy() if scope == "oos" else rs.to_numpy()
            sr_m = r_.mean() / r_.std(ddof=1)
            sk, ku = float(pd.Series(r_).skew()), float(pd.Series(r_).kurt() + 3.0)
            for N in [111, 150, 200, 300, 500]:
                sr0_ann = sr0_111 * mult(N) / mult(111)
                sr0 = sr0_ann / np.sqrt(12.0)
                z = (sr_m - sr0) * np.sqrt(len(r_) - 1) / np.sqrt(1 - sk * sr_m + (ku - 1) / 4 * sr_m ** 2)
                rows.append({"strategy": nm, "scope": scope, "N_trials": N, "sr0_ann": sr0_ann,
                             "sr_obs_ann": sr_m * np.sqrt(12.0), "dsr_prob": float(norm.cdf(z))})
    return pd.DataFrame(rows)


def main():
    base = load_nav("v5_nav_FINAL_cap30_fix.csv")
    rb = V4.V3.monthly_ret(base)
    navs = {"FINAL_cap30_fix": base}
    rows = []
    for nm, fn in VARIANTS:
        nav = load_nav(fn)
        navs[nm] = nav
        ra = V4.V3.monthly_ret(nav)
        for scope, start in [("oos", V4.OOS_START), ("hold2020", HOLDOUT_START), ("full", None)]:
            rows.append({"strategy": nm, "scope": scope, **paired_boot(ra, rb, start=start)})
    # V_screen20(68/69 재계산 NAV) vs V5_V_screen20(67 R2 NAV) 일치 확인
    navs["V_screen20"] = load_nav("v5_nav_V_screen20.csv")
    v20b = load_nav("v5_nav_V5_V_screen20.csv").reindex(navs["V_screen20"].index)
    print("V_screen20/V5_V_screen20 NAV max abs diff:",
          float((navs["V_screen20"] - v20b).abs().max()))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "v5_paired_bootstrap.csv", index=False)

    ds = dsr_sensitivity(navs)
    ds.to_csv(RES / "v5_v51_dsr_sensitivity.csv", index=False)

    pd.set_option("display.width", 300)
    show = out.copy()
    for c in ["diff_ann", "diff_ci_lo", "diff_ci_hi", "sharpe_diff_obs", "sharpe_diff_ci_lo", "sharpe_diff_ci_hi"]:
        show[c] = (show[c].astype(float) * 100).round(2)
    show["p_diff_gt0"] = show["p_diff_gt0"].round(3)
    show["p_sharpe_diff_gt0"] = show["p_sharpe_diff_gt0"].round(3)
    show["diff_nw3_t"] = show["diff_nw3_t"].round(2)
    print("\n=== paired bootstrap vs FINAL_cap30_fix (diff_ann %, sharpe_diff ×100) ===")
    print(show.to_string(index=False))
    print("\n=== DSR sensitivity to N (oos) ===")
    print(ds[ds["scope"] == "oos"].round(4).to_string(index=False))
    print("\nDONE paired bootstrap", flush=True)


if __name__ == "__main__":
    main()
