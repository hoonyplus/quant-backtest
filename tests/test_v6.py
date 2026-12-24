"""단위 테스트: v6 — 리밸런스 주기 신호일·노출 ffill·좁은 희석 공시 PIT·비금융 커버리지 마스크·DSR 레지스트리.

실행: python3 tests/test_v6.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
DATA = ROOT / "data"
RES = ROOT / "results"


def _load(fn, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / fn)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------------------
# 1) 좁은 희석 공시 분류 — 포함/제외 패턴
# ---------------------------------------------------------------------------
def test_narrow_classification():
    M72 = _load("72_v6_narrow_disclosure.py", "m72")
    pos = [
        "주요사항보고서(유상증자결정)", "유상증자결정", "주요사항보고서(유무상증자결정)",
        "주요사항보고서(전환사채권발행결정)", "전환사채발행결정",
        "주요사항보고서(신주인수권부사채권발행결정)", "주요사항보고서(교환사채권발행결정)",
        "주요사항보고서(감자결정)", "감자결정",
        "주요사항보고서(유상증자결정)(자회사의 주요경영사항)",
        "[정정명령부과]주요사항보고서(교환사채권발행결정)",
    ]
    neg = [
        "주요사항보고서(자기주식처분결정)", "주요사항보고서(상각형조건부자본증권발행결정)",
        "주요사항보고서(자기전환사채만기전취득결정)", "주요사항보고서(자기전환사채매도결정)",
        "주요사항보고서(제3자의전환사채매수선택권행사)", "주요사항보고서(전환사채매수선택권행사자지정)",
        "주요사항보고서(자기신주인수권부사채만기전취득결정)", "주요사항보고서(자기신주인수권부사채매도결정)",
        "주요사항보고서(신탁계약에의한자기주식처분결정)", "주요사항보고서(자기주식취득결정)",
    ]
    for s in pos:
        assert M72.is_narrow(s), f"should be narrow: {s}"
    for s in neg:
        assert not M72.is_narrow(s), f"should NOT be narrow: {s}"


# ---------------------------------------------------------------------------
# 2) 좁은 희석 PIT 창 경계: rcept_dt < sd, rcept_dt > sd − window (엄격 부등호)
# ---------------------------------------------------------------------------
def test_narrow_pit_window_boundaries():
    M72 = _load("72_v6_narrow_disclosure.py", "m72")
    sd = pd.Timestamp("2016-06-30")
    sds = pd.DatetimeIndex([sd])
    ev = pd.DataFrame([
        ("A", "2016-06-30", "주요사항보고서(유상증자결정)"),        # == sd → 제외
        ("A", "2016-06-29", "주요사항보고서(유상증자결정)"),        # 90/180/365 포함
        ("B", "2016-04-01", "주요사항보고서(전환사채권발행결정)"),    # == sd−90 → 90 제외, 180/365 포함
        ("B", "2016-04-02", "주요사항보고서(전환사채권발행결정)"),    # 90/180/365 포함
        ("C", "2016-01-02", "주요사항보고서(감자결정)"),            # == sd−180 → 180 제외, 365 포함
        ("C", "2016-01-03", "주요사항보고서(감자결정)"),            # 180/365 포함
        ("D", "2015-07-01", "주요사항보고서(유무상증자결정)"),        # == sd−365 → 365 제외
        ("D", "2015-07-02", "주요사항보고서(유무상증자결정)"),        # 365 포함
        ("E", "2016-06-29", "주요사항보고서(자기주식처분결정)"),      # broad-only → narrow 0
    ], columns=["stock_code", "rcept_dt", "core"])
    ev["rcept_dt"] = pd.to_datetime(ev["rcept_dt"])
    grid, ne = M72.build_narrow_flags(ev, sds, ["A", "B", "C", "D", "E"], windows=(90, 180, 365))
    g = grid.set_index("code")
    assert g.loc["A", "diln_90"] == 1 and g.loc["A", "diln_180"] == 1 and g.loc["A", "diln_365"] == 1, g.loc["A"].to_dict()
    assert g.loc["B", "diln_90"] == 1 and g.loc["B", "diln_180"] == 2 and g.loc["B", "diln_365"] == 2, g.loc["B"].to_dict()
    assert g.loc["C", "diln_90"] == 0 and g.loc["C", "diln_180"] == 1 and g.loc["C", "diln_365"] == 2, g.loc["C"].to_dict()
    assert g.loc["D", "diln_365"] == 1, g.loc["D"].to_dict()
    assert g.loc["E", ["diln_90", "diln_180", "diln_365"]].sum() == 0, g.loc["E"].to_dict()
    assert (g["diln_180_flag"] == (g["diln_180"] > 0).astype(int)).all()
    assert len(ne) == 8  # narrow 이벤트만


# ---------------------------------------------------------------------------
# 3) 좁은 희석 캐시 PIT 불변식 (캐시 있으면 실측 대조)
# ---------------------------------------------------------------------------
def test_narrow_pit_cache_invariants_if_present():
    fp = ROOT / "data" / "opendart" / "discl_narrow_pit.parquet"
    evp = ROOT / "data" / "opendart" / "discl_events.parquet"
    if not fp.exists() or not evp.exists():
        print("[skip] discl_narrow_pit.parquet 없음 — 실측 대조 건너뜀")
        return
    M72 = _load("72_v6_narrow_disclosure.py", "m72")
    g = pd.read_parquet(fp)
    g["sd"] = pd.to_datetime(g["sd"])
    ev = pd.read_parquet(evp)
    ev["rcept_dt"] = pd.to_datetime(ev["rcept_dt"])
    ev["narrow"] = ev["core"].map(M72.is_narrow)
    ne = ev[ev["narrow"]]
    for sd in sorted(g["sd"].unique())[:6] + [g["sd"].max()]:
        sub = g[g["sd"] == sd]
        assert (sub["diln_90"] <= sub["diln_180"]).all() and (sub["diln_180"] <= sub["diln_365"]).all()
        # 무작위 2종목 직접 재계산
        for code in sub["diln_180"].nlargest(2).index.to_series().values:
            code = sub.loc[code, "code"] if "code" in sub.columns else code
            x = ne[(ne["stock_code"] == code) & (ne["rcept_dt"] < sd) & (ne["rcept_dt"] > sd - pd.Timedelta(days=180))]
            got = int(sub.loc[sub["code"] == code, "diln_180"].iloc[0])
            assert got == len(x), f"{sd} {code}: {got} != {len(x)}"
    assert (g["diln_180_flag"].values == (g["diln_180"].values > 0).astype(int)).all()


# ---------------------------------------------------------------------------
# 4) 주기별 신호일: 실행일 = 신호일 다음 거래일, 미래 정보 없음, 달력 정렬
# ---------------------------------------------------------------------------
def test_signal_pairs_no_lookahead():
    clp = DATA / "close.parquet"
    if not clp.exists():
        print("[skip] close.parquet 없음")
        return
    close = pd.read_parquet(clp)
    cal = close.index
    M74 = _load("74_v6_rebalance_freq.py", "m74")
    pairs = M74.build_signal_pairs(close, cal)
    pos = pd.Series(np.arange(len(cal)), index=cal)
    month_last = pd.Series(cal, index=cal.to_period("M")).groupby(level=0).max().values
    month_last = set(pd.DatetimeIndex(month_last))
    iso = cal.isocalendar()
    wk = pd.Series(iso["year"].astype(str).values + "-" + iso["week"].astype(str).values, index=cal)
    week_last = set(pd.DatetimeIndex(pd.Series(cal, index=cal).groupby(wk.values).max().values))
    for fr, ps in pairs.items():
        assert len(ps) > 0, fr
        execs = [b for _, b in ps]
        assert len(execs) == len(set(execs)), f"{fr} duplicate exec dates"
        assert execs == sorted(execs), f"{fr} exec dates not sorted"
        for a, b in ps:
            assert b > a, fr
            assert b == cal[int(pos[a]) + 1], f"{fr}: exec not next trading day {a}->{b}"
            assert pd.Timestamp("2010-01-04") <= b <= pd.Timestamp("2026-12-21")
            if fr in ("Q", "M"):
                assert a in month_last
            if fr == "Q":
                assert a.month in (3, 6, 9, 12)
            if fr == "W":
                assert a in week_last
        if fr == "2W":
            assert ps == pairs["W"][::2]
        if fr == "D":
            exp = [(cal[i], cal[i + 1]) for i in range(len(cal) - 1)
                   if pd.Timestamp("2010-01-04") <= cal[i + 1] <= pd.Timestamp("2026-12-21")]
            assert ps == exp


# ---------------------------------------------------------------------------
# 5) 노출 ffill: 월간 게이트를 주기 리밸런스일에도 이어붙임
# ---------------------------------------------------------------------------
def test_make_exposure_ffill():
    import v6_lib as V6
    e = pd.Series([0.5, 1.0], index=pd.to_datetime(["2020-01-02", "2020-04-01"]))
    reb = pd.to_datetime(["2019-12-30", "2020-01-03", "2020-02-03", "2020-04-02"])
    s = V6.make_exposure_ffill(e, reb)
    assert s.loc[pd.Timestamp("2019-12-30")] == 1.0  # 첫 월간 노출 전 → 기본 1.0
    assert s.loc[pd.Timestamp("2020-01-02")] == 0.5
    assert s.loc[pd.Timestamp("2020-01-03")] == 0.5
    assert s.loc[pd.Timestamp("2020-02-03")] == 0.5
    assert s.loc[pd.Timestamp("2020-04-01")] == 1.0
    assert s.loc[pd.Timestamp("2020-04-02")] == 1.0
    assert list(s.index) == sorted(s.index)
    # 월간 시리즈와 리밸런스 일자의 합집합
    assert set(s.index) == set(e.index) | set(reb)


# ---------------------------------------------------------------------------
# 6) Ridge 예측 최신 월말 lookup: 미래 월말 예측을 쓰지 않는다
# ---------------------------------------------------------------------------
def test_latest_pred_no_lookahead():
    M74 = _load("74_v6_rebalance_freq.py", "m74")
    keys = pd.DatetimeIndex(["2016-01-29", "2016-02-29", "2016-03-31"])
    arr = np.array(keys, dtype="datetime64[ns]")
    pred = {keys[0]: pd.Series({"A": 1.0}), keys[1]: pd.Series({"A": 2.0}), keys[2]: pd.Series({"A": 3.0})}
    assert M74.latest_pred(pd.Timestamp("2015-12-31"), arr, pred) is None       # 2015년은 Ridge 미적용
    assert M74.latest_pred(pd.Timestamp("2016-01-15"), arr, pred) is None       # 첫 월말 예측 전
    assert float(M74.latest_pred(pd.Timestamp("2016-01-29"), arr, pred)["A"]) == 1.0
    assert float(M74.latest_pred(pd.Timestamp("2016-02-12"), arr, pred)["A"]) == 1.0  # 미래(2/29) 예측 금지
    assert float(M74.latest_pred(pd.Timestamp("2016-03-30"), arr, pred)["A"]) == 2.0
    assert float(M74.latest_pred(pd.Timestamp("2016-04-01"), arr, pred)["A"]) == 3.0


# ---------------------------------------------------------------------------
# 7) 비금융 커버리지 고정 마스크: 금융업 zV는 NaN, 비금융 zV는 비금융 분포 기준
# ---------------------------------------------------------------------------
def test_nofin_mask():
    import v2_lib as L
    M75 = _load("75_v6_screen_recheck.py", "m75")
    sd = pd.Timestamp("2020-06-30")
    codes = ["A"] + [f"N{i:02d}" for i in range(34)]  # 유니버스 최소 표본(≥30) 충족
    n = len(codes)
    rng = np.random.default_rng(0)
    fund = pd.DataFrame({
        "sd": [sd] * n, "code": codes,
        "ep": rng.permutation(np.linspace(0.5, 5.0, n)),
        "bp": rng.permutation(np.linspace(1.0, 6.0, n)),
        "roe": rng.normal(0.1, 0.05, n), "opm": rng.normal(0.1, 0.05, n),
        "debt_ratio": rng.uniform(0.5, 3.0, n), "rev_yoy": rng.normal(0.1, 0.1, n),
        "op_yoy": rng.normal(0.1, 0.1, n),
    }).set_index(["sd", "code"])
    f = {"in_universe": pd.DataFrame([[True] * n], index=[sd], columns=codes)}
    z_all = M75.fund_z_at_masked(fund, f, sd, None)
    z_fin = M75.fund_z_at_masked(fund, f, sd, {"A"})
    assert np.isnan(z_fin.loc["A", "zV"]), "금융업 zV는 마스크되어야 함"
    assert z_fin.drop(index=["A"])["zV"].notna().all()
    assert not np.isnan(z_all.loc["A", "zV"])
    # 비금융 zV = 비금융 34종목만으로 순위 z 평균과 일치
    sub = fund.xs(sd, level="sd").drop(index=["A"])
    manual = pd.concat([L.rank_z(sub["ep"]), L.rank_z(sub["bp"])], axis=1).mean(axis=1)
    assert np.allclose(z_fin.drop(index=["A"])["zV"].values, manual.loc[z_fin.drop(index=["A"]).index].values)


# ---------------------------------------------------------------------------
# 8) 비용 모델 배율·DSR 레지스트리
# ---------------------------------------------------------------------------
def test_cost_models_and_registry():
    import v6_lib as V6
    d = pd.Timestamp("2026-01-02")
    assert V6.GROSS.commission == 0 and V6.GROSS.slippage == 0 and V6.GROSS.tax(d) == 0
    assert abs(V6.HALF.commission * 2 - V6.NET.commission) < 1e-15
    assert abs(V6.DOUBLE.commission - V6.NET.commission * 2) < 1e-15
    assert abs(V6.DOUBLE.tax(d) - 2 * V6.NET.tax(d)) < 1e-15
    assert abs(V6.HALF.tax(d) - 0.5 * V6.NET.tax(d)) < 1e-15
    if (RES / "v5_ablation_table.csv").exists():
        reg = V6.load_registry()
        assert len(reg) == 111, len(reg)
        tr = V6.add_v6_trials(reg, {f"X{i}": 0.5 for i in range(9)})
        assert len(tr) == 120


# ---------------------------------------------------------------------------
# 9) 캐시 산출물 대조 (있으면): 기준선 주기 가중치·V_screen NAV가 v5와 동일
# ---------------------------------------------------------------------------
def test_outputs_match_v5_if_present():
    wq = RES / "v6_cache" / "freq_W_Q.parquet"
    if wq.exists():
        W = pd.read_parquet(wq)
        assert len(W) == 68 and W.index.is_monotonic_increasing
        assert np.allclose(W.sum(axis=1).values, 1.0, atol=1e-9)
        dg = pd.read_csv(RES / "v6_freq_diag.csv")
        assert bool(dg.loc[dg["freq"] == "Q", "q_matches_v4"].iloc[0])
    for nm, fn in [("V_screen20_v6", "v5_nav_V_screen20.csv"), ("V_screen30_v6", "v5_nav_V_screen30.csv")]:
        a, b = RES / f"v6_nav_{nm}.csv", RES / fn
        if a.exists() and b.exists():
            x = pd.read_csv(a, index_col=0, parse_dates=True).iloc[:, 0]
            y = pd.read_csv(b, index_col=0, parse_dates=True).iloc[:, 0]
            c = x.index.intersection(y.index)
            assert float((x.reindex(c) - y.reindex(c)).abs().max()) < 1e-4, nm


def main():
    for fn in [test_narrow_classification, test_narrow_pit_window_boundaries,
               test_narrow_pit_cache_invariants_if_present, test_signal_pairs_no_lookahead,
               test_make_exposure_ffill, test_latest_pred_no_lookahead, test_nofin_mask,
               test_cost_models_and_registry, test_outputs_match_v5_if_present]:
        fn()
        print("PASS", fn.__name__)
    print("ALL V6 TESTS PASSED")


if __name__ == "__main__":
    main()
