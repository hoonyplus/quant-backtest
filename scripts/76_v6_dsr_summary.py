"""v6 통합 DSR (N=120) — v5.1 레지스트리(111) + v6 사전등록 변형 9개.

v6 변형 9: FREQ_M, FREQ_2W, FREQ_W, FREQ_D (4) + V_screen20_v6, V_screen30_v6 (2)
          + Dn_excl180, Dn_pen180, V30_Dn_pen180 (3)
진단 2개(V_screen20_nofin, V_screen30_nofin)는 N에 포함하지 않고 별도로 표시.
N 민감도: 111 / 120 / 150 / 200 / 300.

산출: results/v6_dsr.csv, results/v6_dsr_sensitivity.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v6_lib as V6  # noqa: E402

RES = ROOT / "results"


def main():
    reg = V6.load_registry()
    print("registry (v3·v4·v5.1):", len(reg), flush=True)
    v6_trials = {}
    ft = pd.read_csv(RES / "v6_freq_table.csv")
    for _, r in ft.iterrows():
        if str(r["strategy"]).startswith("FREQ_"):
            v6_trials[r["strategy"]] = float(r["oos_sharpe"])
    st = pd.read_csv(RES / "v6_screen_table.csv")
    for nm in ["V_screen20_v6", "V_screen30_v6", "Dn_excl180", "Dn_pen180", "V30_Dn_pen180"]:
        v6_trials[nm] = float(st.loc[st["strategy"] == nm, "oos_sharpe"].iloc[0])
    assert len(v6_trials) == 9, v6_trials
    trial = V6.add_v6_trials(reg, v6_trials)
    trial_sr = np.array(list(trial.values()), dtype=float)
    N = len(trial_sr)
    print("N =", N, flush=True)

    # 평가 대상 NAV
    names = ["FINAL_cap30_fix", "FREQ_M", "FREQ_2W", "FREQ_W", "FREQ_D",
             "V_screen20_v6", "V_screen30_v6", "Dn_excl180", "Dn_pen180", "V30_Dn_pen180",
             "V_screen20_nofin", "V_screen30_nofin"]
    navs = {}
    for nm in names:
        fp = RES / f"v6_nav_{nm}.csv"
        if fp.exists():
            navs[nm] = pd.read_csv(fp, index_col=0, parse_dates=True).iloc[:, 0]

    rows = []
    for nm, nav in navs.items():
        for scope in ["oos", "full"]:
            r = V6.dsr_from_trials(nav, trial_sr, N=N, scope=scope)
            rows.append({"strategy": nm, "in_N": not nm.endswith("_nofin"), **r})
    d = pd.DataFrame(rows)
    d.to_csv(RES / "v6_dsr.csv", index=False)

    # N 민감도 (핵심 후보)
    sens_rows = []
    g = 0.5772156649
    tr_m = trial_sr / np.sqrt(12.0)
    var = np.var(tr_m, ddof=1)

    def mult(n):
        return (1 - g) * norm.ppf(1 - 1 / n) + g * norm.ppf(1 - 1 / (n * np.e))

    key = ["FINAL_cap30_fix", "V_screen20_v6", "V_screen30_v6", "V30_Dn_pen180", "V_screen30_nofin", "FREQ_2W"]
    for nm in key:
        if nm not in navs:
            continue
        rs = V6.V4.V3.monthly_ret(navs[nm])
        for scope in ["oos", "full"]:
            r_ = rs.loc[V6.V4.OOS_START:].to_numpy() if scope == "oos" else rs.to_numpy()
            sr_m = r_.mean() / r_.std(ddof=1)
            sk, ku = float(pd.Series(r_).skew()), float(pd.Series(r_).kurt() + 3.0)
            for nn in [111, 120, 150, 200, 300]:
                sr0 = np.sqrt(var) * mult(nn)
                z = (sr_m - sr0) * np.sqrt(len(r_) - 1) / np.sqrt(1 - sk * sr_m + (ku - 1) / 4 * sr_m ** 2)
                sens_rows.append({"strategy": nm, "scope": scope, "N_trials": nn,
                                  "sr0_ann": float(sr0 * np.sqrt(12.0)), "sr_obs_ann": float(sr_m * np.sqrt(12.0)),
                                  "dsr_prob": float(norm.cdf(z))})
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(RES / "v6_dsr_sensitivity.csv", index=False)

    pd.set_option("display.width", 300)
    print("\n=== DSR (N=%d) ===" % N)
    print(d.round(4).to_string(index=False))
    print("\n=== DSR sensitivity (oos) ===")
    print(sens[sens["scope"] == "oos"].pivot(index="strategy", columns="N_trials", values="dsr_prob").round(4).to_string())
    print("\nDONE dsr summary", flush=True)


if __name__ == "__main__":
    main()
