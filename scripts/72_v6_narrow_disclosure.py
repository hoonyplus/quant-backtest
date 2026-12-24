"""v6 축 C — 좁은 희석 공시 피처 `D_narrow` PIT 구축.

v5 광의 희석성(3,667건)에는 비희석·오탐 이벤트가 섞여 있었다:
- 자기주식처분결정(1,240), 상각형조건부자본증권발행결정(148) — 보통주 희석 아님
- 자기전환사채만기전취득결정(58), 자기전환사채매도결정(29), 제3자의전환사채매수선택권행사(9),
  자기신주인수권부사채만기전취득결정(8), 전환사채매수선택권행사자지정(6), 자기신주인수권부사채매도결정(3)
  — "전환사채/신주인수권부사채" 부분문자열 매칭으로 끌려온 행사·취득·매도 공시(발행 아님)

좁은 정의(v6 사전등록 `results/v6_preregistration.md` §3):
- 포함: 유상증자결정, 유무상증자결정, 전환사채권발행결정(전환사채발행결정), 신주인수권부사채권발행결정,
  교환사채권발행결정, 감자결정 (자회사의 주요경영사항·정정명령부과 표기 포함)
- 제외: 자기주식처분, 상각형조건부자본증권, 자기전환사채*, 자기신주인수권부사채*, 제3자*, 행사자지정,
  매수선택권행사, 매도결정, 만기전취득

PIT·중복 제거는 v5 `discl_pit`과 동일(입력은 v5 `discl_events.parquet` — 같은 core 60일 내 재접수 1건 제거 완료).
산출:
- data/opendart/discl_narrow_pit.parquet — (sd, code) × diln_90/180/365, diln_180_flag
- results/v6_narrow_events_summary.csv — 연도별 narrow/broad 이벤트 건수
- results/v6_narrow_coverage.csv — 분기 신호일별 유니버스/선정 50종목 flag 비율
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OD = ROOT / "data" / "opendart"
RES = ROOT / "results"
DATA = ROOT / "data"

# 포함 패턴: "발행/결정"으로 끝나는 실제 발행·증자·감자 결정
INCLUDE_PATTERNS = [
    "유상증자결정", "유무상증자결정", "전환사채권발행결정", "전환사채발행결정",
    "신주인수권부사채권발행결정", "교환사채권발행결정", "감자결정",
]
# 제외 패턴: 포함 패턴과 겹치더라도 명시적으로 뺀다(발행이 아닌 취득·행사·매도·처분, 하이브리드 증권)
EXCLUDE_PATTERNS = [
    "자기전환사채", "자기신주인수권부사채", "제3자", "행사자지정", "매수선택권행사",
    "매도결정", "만기전취득", "자기주식처분", "상각형조건부자본증권",
]


def is_narrow(core: str) -> bool:
    """좁은 희석 이벤트 분류(문자열 규칙)."""
    c = str(core)
    return any(k in c for k in INCLUDE_PATTERNS) and not any(k in c for k in EXCLUDE_PATTERNS)


def signal_dates():
    """v5 63_opendart_features.signal_dates와 동일: 분기 말(2015-03-31~2026-09-30)."""
    close = pd.read_parquet(DATA / "close.parquet")
    cal = close.index
    ym = cal.to_period("M")
    month_ends = pd.Series(cal, index=ym).groupby(level=0).max()
    sds = pd.DatetimeIndex(month_ends.values)
    q = sds[[d.month in (3, 6, 9, 12) for d in sds]]
    return q[(q >= pd.Timestamp("2015-03-31")) & (q <= pd.Timestamp("2026-09-30"))]


def build_narrow_flags(events: pd.DataFrame, sds, all_codes, windows=(90, 180, 365)):
    """(sd, code) 그리드에 좁은 희석 이벤트 트레일링 창 건수 PIT 플래그.

    규칙: rcept_dt < sd (접수 당일 제외) 이고 rcept_dt > sd - window.
    """
    ev = events.copy()
    ev["rcept_dt"] = pd.to_datetime(ev["rcept_dt"])
    ev["narrow"] = ev["core"].map(is_narrow)
    ne = ev[ev["narrow"]].copy()
    rows = []
    for sd in sds:
        for win in windows:
            lo = sd - pd.Timedelta(days=win)
            x = ne[(ne["rcept_dt"] < sd) & (ne["rcept_dt"] > lo)]
            agg = x.groupby("stock_code").size()
            rows.append({"sd": sd, "win": win, "stock_code": agg.index, "cnt": agg.values})
    out = []
    for win in windows:
        parts = [pd.DataFrame({"sd": r["sd"], "code": r["stock_code"], f"diln_{win}": r["cnt"]})
                 for r in rows if r["win"] == win]
        out.append(pd.concat(parts, ignore_index=True) if parts else
                   pd.DataFrame(columns=["sd", "code", f"diln_{win}"]))
    grid = pd.MultiIndex.from_product([sds, all_codes], names=["sd", "code"]).to_frame(index=False)
    for p in out:
        grid = grid.merge(p, on=["sd", "code"], how="left")
    cols = [c for c in grid.columns if c.startswith("diln_")]
    grid[cols] = grid[cols].fillna(0).astype(int)
    grid["diln_180_flag"] = (grid["diln_180"] > 0).astype(int)
    return grid, ne


def main():
    ev = pd.read_parquet(OD / "discl_events.parquet")
    meta = pd.read_csv(DATA / "panel_meta.csv", dtype={"Unnamed: 0": str})
    all_codes = meta["Unnamed: 0"].str.zfill(6).tolist()
    sds = signal_dates()
    grid, ne = build_narrow_flags(ev, sds, all_codes)
    grid.to_parquet(OD / "discl_narrow_pit.parquet", index=False)
    print("narrow pit:", grid.shape, "events narrow:", len(ne), flush=True)

    # 이벤트 요약
    ev2 = ev.copy()
    ev2["rcept_dt"] = pd.to_datetime(ev2["rcept_dt"])
    ev2["narrow"] = ev2["core"].map(is_narrow)
    summ = ev2.groupby(ev2["rcept_dt"].dt.year).agg(events_all=("core", "size"),
                                                   dilution_broad=("is_dilution", "sum"),
                                                   dilution_narrow=("narrow", "sum")).reset_index()
    summ.columns = ["year", "events_all", "dilution_broad", "dilution_narrow"]
    summ.to_csv(RES / "v6_narrow_events_summary.csv", index=False)
    print(summ.to_string(index=False), flush=True)
    print("\nnarrow core counts:")
    print(ne["core"].value_counts().to_string(), flush=True)
    print("\nexcluded from broad (broad & not narrow) core counts:")
    ex = ev2[ev2["is_dilution"] & ~ev2["narrow"]]
    print(ex["core"].value_counts().to_string(), flush=True)

    # 커버리지: 유니버스·선정 50종목 내 flag 비율 (분기 신호일)
    import v2_lib as L  # noqa: E402
    import v4_lib as V4  # noqa: E402
    ctx = V4.make_ctx()
    f = ctx["f"]
    rows = []
    for a, b in ctx["q_pairs"]:
        try:
            g = grid[grid["sd"] == a].set_index("code")
        except Exception:
            continue
        uni = L.universe_at(f, a)
        sel = V4.select_final(ctx, a, screen="ridge")
        sel_idx = sel.index.tolist() if sel is not None else []
        un_flag = float(g.reindex(uni)["diln_180_flag"].fillna(0).mean()) if len(uni) else np.nan
        se_flag = float(g.reindex(sel_idx)["diln_180_flag"].fillna(0).mean()) if len(sel_idx) else np.nan
        rows.append({"sd": a, "n_universe": len(uni), "uni_flagged_pct": un_flag * 100,
                     "n_selected": len(sel_idx), "sel_flagged_pct": se_flag * 100,
                     "n_sel_flagged": int(g.reindex(sel_idx)["diln_180_flag"].fillna(0).sum()) if len(sel_idx) else 0})
    cov = pd.DataFrame(rows)
    cov.to_csv(RES / "v6_narrow_coverage.csv", index=False)
    print("\ncoverage by year:")
    print(cov.assign(year=pd.to_datetime(cov["sd"]).dt.year).groupby("year")[
        ["uni_flagged_pct", "sel_flagged_pct", "n_sel_flagged"]].mean().round(2).to_string(), flush=True)
    print("\noverall selected-50 flagged mean %:", round(float(cov["sel_flagged_pct"].mean()), 2), flush=True)
    print("DONE narrow disclosure", flush=True)


if __name__ == "__main__":
    main()
