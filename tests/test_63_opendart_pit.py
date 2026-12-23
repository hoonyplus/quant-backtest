"""단위 테스트: v5.1 OpenDART PIT 피처 버그 수정 (Muse PR #8 리뷰 반영).

검증 항목:
  (a) `_latest_before` — 기재정정으로 옛 연도 보고서가 늦게 접수돼도 최신 '보고 기간(연도·보고서 종류)' 보고서를
      선택하고, 같은 기간이면 최신 접수일을 택한다. (현대차 2015~2020 사업보고서 2022-02-17 일괄 접수 사례)
  (b) `pick_fs` — 연결(CFS)에 BS(자산/자본)가 없고 별도(OFS)에 있으면 OFS를 고른다. 둘 다 있으면 CFS 우선.
  (c) 미래 접수(`date_col >= sd`) 보고서를 절대 고르지 않는다(보수적 PIT).
  (d) (선택) 로컬 OpenDART 캐시가 있으면 `fund_pit.parquet`의 모든 스냅샷에 대해 미래 접수 보고서가 없음을 확인.

실행: python3 tests/test_63_opendart_pit.py
"""
import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _load_mod():
    spec = importlib.util.spec_from_file_location("opendart_features_63", ROOT / "scripts" / "63_opendart_features.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M = _load_mod()


def _rep_df(rows):
    """rows: (stock, year, rep, rcept_dt[, ni]) → _latest_before용 ttm 유사 프레임."""
    df = pd.DataFrame(rows, columns=["stock_code", "year", "rep", "rcept_dt", "ni_ttm"])
    df["rcept_dt"] = pd.to_datetime(df["rcept_dt"])
    df["eff_dt_ttm"] = df["rcept_dt"]
    return df


# ---------------------------------------------------------------------------
# (a) 늦게 정정 접수된 옛 연도 보고서가 최신 연도 보고서를 덮지 않아야 한다
# ---------------------------------------------------------------------------
def test_latest_before_not_shadowed_by_late_old_amendment():
    # 현대차 축약: 2021·2022 사업보고서 기재정정 2024-03-14, 2023 사업보고서는 2024-03-13 접수
    df = _rep_df([
        ("005380", 2021, "11011", "2024-03-14", 1.0),
        ("005380", 2022, "11011", "2024-03-14", 2.0),
        ("005380", 2023, "11011", "2024-03-13", 3.0),
    ])
    sd = pd.Timestamp("2024-03-29")
    pick = M._latest_before(df, "rcept_dt", sd)
    assert len(pick) == 1
    assert int(pick["year"].iloc[0]) == 2023, pick
    assert str(pick["rep"].iloc[0]) == "11011"
    assert float(pick["ni_ttm"].iloc[0]) == 3.0

    # 2015~2020 사업보고서가 전부 같은 날(2022-02-17) 접수된 뒤, 2021 3Q(2021-11-15 접수)가 먼저, 그다음 정정 무리
    df2 = _rep_df([
        ("005380", 2015, "11011", "2022-02-17", 15.0),
        ("005380", 2016, "11011", "2022-02-17", 16.0),
        ("005380", 2020, "11011", "2022-02-17", 20.0),
        ("005380", 2021, "11014", "2021-11-15", 21.3),
    ])
    pick2 = M._latest_before(df2, "rcept_dt", pd.Timestamp("2022-03-31"))
    assert (int(pick2["year"].iloc[0]), str(pick2["rep"].iloc[0])) == (2021, "11014"), pick2

    # 같은 접수일 tie에서도 보고 기간 최신(2020 사업보고서)이 이겨야 한다(이전 코드는 quicksort tie로 2015를 골랐다)
    pick3 = M._latest_before(df2[df2["rep"] == "11011"], "rcept_dt", pd.Timestamp("2022-03-31"))
    assert int(pick3["year"].iloc[0]) == 2020 and float(pick3["ni_ttm"].iloc[0]) == 20.0, pick3

    # 기간 순서: 1Q < 반기 < 3Q < 사업보고서
    df3 = _rep_df([
        ("AAA", 2021, "11011", "2022-03-15", 1.0),
        ("AAA", 2021, "11013", "2021-05-15", 2.0),
        ("AAA", 2021, "11014", "2021-11-15", 4.0),
        ("AAA", 2021, "11012", "2021-08-15", 3.0),
    ])
    assert M._latest_before(df3, "rcept_dt", pd.Timestamp("2022-06-30"))["ni_ttm"].iloc[0] == 1.0  # 2022-03-15 사업
    assert M._latest_before(df3, "rcept_dt", pd.Timestamp("2022-03-16"))["ni_ttm"].iloc[0] == 1.0  # 사업보고서(3-15)
    assert M._latest_before(df3[df3["rep"] != "11011"], "rcept_dt", pd.Timestamp("2022-03-16"))["ni_ttm"].iloc[0] == 4.0


def test_latest_before_same_period_latest_rcept_wins():
    df = _rep_df([
        ("AAA", 2023, "11011", "2024-03-01", 1.0),
        ("AAA", 2023, "11011", "2024-03-20", 2.0),
        ("AAA", 2022, "11011", "2023-03-15", 9.0),
    ])
    pick = M._latest_before(df, "rcept_dt", pd.Timestamp("2024-03-31"))
    assert float(pick["ni_ttm"].iloc[0]) == 2.0, pick


def test_latest_before_extra_filter_and_eff_dt():
    # extra_filter: 최신 기간의 값이 결측이면 그 기간을 건너뛰고 직전 유효 보고서로 대체
    df = _rep_df([
        ("AAA", 2023, "11011", "2024-03-15", float("nan")),
        ("AAA", 2022, "11011", "2023-03-15", 5.0),
        ("BBB", 2023, "11011", "2024-03-15", 7.0),
    ])
    pick = M._latest_before(df, "rcept_dt", pd.Timestamp("2024-06-30"), lambda m: m["ni_ttm"].notna())
    got = pick.set_index("stock_code")["ni_ttm"].to_dict()
    assert got == {"AAA": 5.0, "BBB": 7.0}, got
    # eff_dt_ttm 기준으로도 같은 규칙
    pick_eff = M._latest_before(df, "eff_dt_ttm", pd.Timestamp("2024-06-30"), lambda m: m["ni_ttm"].notna())
    assert pick_eff.set_index("stock_code")["ni_ttm"].to_dict() == {"AAA": 5.0, "BBB": 7.0}


# ---------------------------------------------------------------------------
# (b) pick_fs: BS 있는 재무제표 우선 → CFS 우선 → 최신 접수
# ---------------------------------------------------------------------------
def _wide(rows):
    cols = ["stock_code", "bsns_year", "reprt_code", "fs_div", "rcept_dt", "assets_v", "equity_v"]
    df = pd.DataFrame(rows, columns=cols)
    df["rcept_dt"] = pd.to_datetime(df["rcept_dt"])
    return df


def test_pick_fs_prefers_ofs_when_cfs_has_no_bs():
    wide = _wide([
        ("AAA", 2023, "11011", "CFS", "2024-03-15", float("nan"), float("nan")),  # 연결 BS 없음
        ("AAA", 2023, "11011", "OFS", "2024-03-15", 1000.0, 600.0),               # 별도 BS 있음
        ("BBB", 2023, "11011", "CFS", "2024-03-15", 2000.0, 1200.0),
        ("BBB", 2023, "11011", "OFS", "2024-03-15", 1900.0, 1100.0),
        ("CCC", 2023, "11011", "CFS", "2024-03-15", float("nan"), float("nan")),  # 둘 다 BS 없음 → CFS 유지
        ("CCC", 2023, "11011", "OFS", "2024-03-15", float("nan"), float("nan")),
        ("DDD", 2023, "11011", "CFS", "2024-03-10", 3000.0, 1500.0),              # 같은 기간 접수일 다르면 최신
        ("DDD", 2023, "11011", "CFS", "2024-03-20", 3100.0, 1600.0),
    ])
    out = M.pick_fs(wide).set_index("stock_code")
    assert out.loc["AAA", "fs_div"] == "OFS" and out.loc["AAA", "equity_v"] == 600.0, out.loc["AAA"]
    assert out.loc["BBB", "fs_div"] == "CFS" and out.loc["BBB", "equity_v"] == 1200.0, out.loc["BBB"]
    assert out.loc["CCC", "fs_div"] == "CFS", out.loc["CCC"]
    assert out.loc["DDD", "equity_v"] == 1600.0 and out.loc["DDD", "rcept_dt"] == pd.Timestamp("2024-03-20")
    assert out.index.is_unique and len(out) == 4


# ---------------------------------------------------------------------------
# (c) 미래 접수(rcept_dt >= sd) 보고서를 절대 고르지 않는다
# ---------------------------------------------------------------------------
def test_never_selects_future_report():
    df = _rep_df([
        ("AAA", 2023, "11011", "2024-03-15", 1.0),
        ("AAA", 2024, "11013", "2024-05-15", 2.0),  # sd 이후 접수
    ])
    sd = pd.Timestamp("2024-03-31")
    pick = M._latest_before(df, "rcept_dt", sd)
    assert len(pick) == 1 and int(pick["year"].iloc[0]) == 2023

    # 접수일이 sd와 정확히 같으면 사용 금지(접수 당일 금지 — 보수적)
    pick_eq = M._latest_before(_rep_df([("AAA", 2023, "11011", "2024-03-31", 1.0)]), "rcept_dt", sd)
    assert len(pick_eq) == 0

    # sd 이전에 이용 가능한 보고서가 하나도 없으면 빈 프레임
    pick_none = M._latest_before(df, "rcept_dt", pd.Timestamp("2024-02-01"))
    assert len(pick_none) == 0

    # eff_dt_ttm 기준: TTM 이용 가능일이 sd 이상이면 그 보고서는 선택 불가
    df_eff = _rep_df([("AAA", 2023, "11014", "2023-11-15", 1.0), ("AAA", 2023, "11011", "2024-03-20", 2.0)])
    df_eff["eff_dt_ttm"] = pd.to_datetime(["2024-03-20", "2024-03-20"])  # 전기 보고서 정정으로 지연
    pick_eff = M._latest_before(df_eff, "eff_dt_ttm", pd.Timestamp("2024-03-15"))
    assert len(pick_eff) == 0


# ---------------------------------------------------------------------------
# (d) 캐시가 있으면 실제 fund_pit 스냅샷의 PIT 불변식 확인 (없으면 건너뜀)
# ---------------------------------------------------------------------------
def test_fund_pit_pit_invariants_if_cache_present():
    fp = ROOT / "data" / "opendart" / "fund_pit.parquet"
    if not fp.exists():
        print("[skip] data/opendart/fund_pit.parquet 없음 — 실측 불변식 검증 건너뜀")
        return
    f = pd.read_parquet(fp)
    sd = pd.to_datetime(f["sd"])
    rbs = pd.to_datetime(f["rcept_dt_bs"])
    assert (rbs.isna() | (rbs < sd)).all(), "rcept_dt_bs >= sd 스냅샷 존재"
    rg = pd.to_datetime(f["rcept_dt_g"])
    assert (rg.isna() | (rg < sd)).all(), "rcept_dt_g >= sd 스냅샷 존재"
    et = pd.to_datetime(f["eff_dt_ttm"])
    assert (et.isna() | (et < sd)).all(), "eff_dt_ttm >= sd 스냅샷 존재"
    # 현대차: 2022-03-31 스냅샷의 BS는 2015 사업보고서(2022-02-17 접수 tie에서 임의 선택)가 아니라 2021 3Q여야 한다
    h = f[(f["code"] == "005380")].copy()
    h["sd"] = pd.to_datetime(h["sd"])
    row = h[h["sd"] == pd.Timestamp("2022-03-31")]
    if len(row):
        assert str(row["src_rep_bs"].iloc[0]) == "202111014", row[["sd", "src_rep_bs"]].to_dict("records")
    row24 = h[h["sd"] == pd.Timestamp("2024-03-29")]
    if len(row24):
        assert str(row24["src_rep_bs"].iloc[0]) == "202311011", row24[["sd", "src_rep_bs"]].to_dict("records")


def main():
    for fn in [test_latest_before_not_shadowed_by_late_old_amendment,
               test_latest_before_same_period_latest_rcept_wins,
               test_latest_before_extra_filter_and_eff_dt,
               test_pick_fs_prefers_ofs_when_cfs_has_no_bs,
               test_never_selects_future_report,
               test_fund_pit_pit_invariants_if_cache_present]:
        fn()
        print("PASS", fn.__name__)
    print("ALL OPENDART PIT TESTS PASSED")


if __name__ == "__main__":
    main()
