"""OpenDART PIT(시점 일치) 재무·공시 피처 구축 (v5).

입력:
- data/opendart/fin/{year}_{reprt}.parquet (61_fetch_opendart_fin.py)
- data/opendart/discl_B/{YYYYMM}.parquet (62_fetch_opendart_disclosures.py)
- data/panel_meta.csv, data/mcap.parquet, data/close.parquet (신호일·시총·캘린더)

PIT 규칙:
- 모든 보고서의 이용 가능일(eff_dt) = rcept_no 앞 8자리(접수일). 신호일(sd) 종가 시점에는
  eff_dt < sd 인 보고서만 사용(접수 당일 사용 금지 — 보수적).
- TTM처럼 여러 보고서를 합칠 때는 사용한 보고서들의 eff_dt 최댓값.
- 공시 이벤트: rcept_dt < sd 이고 sd - window < rcept_dt 인 것만.
- fs_div: 연결(CFS) 우선, 없으면 별도(OFS). (v5.1: BS 있는 재무제표 우선 → CFS 우선 → 최신 접수 순)
- 보고서 선택: rcept_dt < sd 인 보고서 중 보고 기간(bsns_year, reprt_code) 최신 → 같은 기간이면 최신 rcept_dt (v5.1 수정).

피처(모두 신호일 sd 기준):
- roe = TTM 순이익 / 자본총계, opm = TTM 영업이익 / TTM 매출, debt_ratio = 부채총계 / 자본총계
- ep = TTM 순이익 / 시총, bp = 자본총계 / 시총
- rev_yoy, op_yoy = 최신 보고서의 누적 동기 대비 성장률(보고서의 frmtrm=전기동기 누적)
- TTM 미가용(2016 분기보고서 등) 종목은 그 시점 이전 마지막 유효 TTM 보고서(예: 직전 사업보고서)로 대체.
- 공시: dil_90/180/365(유상증자·CB·BW·교환사채·감자·신종자본·자기주식처분), risk_180(회생·부도·영업정지 등),
  buy_180(자기주식취득) — 주요사항보고서(pblntf_ty=B), 기재정정 중복 제거.

산출:
- data/opendart/fund_pit.parquet — (sd, code) 스냅샷
- data/opendart/discl_pit.parquet — (sd, code) 공시 플래그·건수
- results/v5_opendart_coverage.csv, results/v5_opendart_panel_meta.json
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OD = ROOT / "data" / "opendart"
RES = ROOT / "results"
DATA = ROOT / "data"

ACCOUNT_MAP = {
    "rev": ["매출액", "수익(매출액)", "영업수익", "매출"],
    "op": ["영업이익", "영업이익(손실)"],
    "ni": ["당기순이익(손실)", "당기순이익", "분기순이익(손실)", "분기순이익", "반기순이익(손실)", "반기순이익"],
    "assets": ["자산총계"],
    "liab": ["부채총계"],
    "equity": ["자본총계"],
    "capital": ["자본금"],
    "ca": ["유동자산"],
    "cl": ["유동부채"],
    "re": ["이익잉여금"],
}
REV2ACC = {a: k for k, v in ACCOUNT_MAP.items() for a in v}


def load_fin():
    files = sorted(glob.glob(str(OD / "fin" / "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.drop_duplicates()
    df["rcept_dt"] = pd.to_datetime(df["rcept_no"].str[:8], format="%Y%m%d", errors="coerce")
    df["acc"] = df["account_nm"].map(REV2ACC)
    df = df[df["acc"].notna() & df["rcept_dt"].notna() & df["thstrm_amount"].notna()].copy()
    df = df.sort_values(["stock_code", "bsns_year", "reprt_code", "fs_div", "acc"])
    g = df.groupby(["stock_code", "bsns_year", "reprt_code", "fs_div", "acc"], as_index=False).agg(
        val=("thstrm_amount", "first"), prev=("frmtrm_amount", "first"), rcept_dt=("rcept_dt", "max"))
    parts = []
    for vcol, tag in [("val", "v"), ("prev", "p")]:
        pv = g.pivot_table(index=["stock_code", "bsns_year", "reprt_code", "fs_div", "rcept_dt"],
                           columns="acc", values=vcol, aggfunc="first").reset_index()
        pv.columns = [c if c in ("stock_code", "bsns_year", "reprt_code", "fs_div", "rcept_dt")
                      else f"{c}_{tag}" for c in pv.columns]
        parts.append(pv)
    m = pd.merge(parts[0], parts[1],
                 on=["stock_code", "bsns_year", "reprt_code", "fs_div", "rcept_dt"], how="outer")
    return m


def pick_fs(wide):
    """(stock, year, reprt)마다 fs_div 선택: 자산/자본 있는 것(has_bs=True) 우선, 그다음 CFS 우선, 그다음 최신 rcept_dt.

    v5.1 수정(Muse 리뷰): 이전에는 정렬 키 순서가 fs_div → has_bs 여서 연결재무제표(CFS)에 BS가 없어도
    별도(OFS) 대신 CFS가 선택됐다. 우선순위를 has_bs → CFS → rcept_dt로 바로잡았다.
    """
    wide = wide.copy()
    wide["has_bs"] = wide["assets_v"].notna() | wide["equity_v"].notna()
    wide["_fs_pref"] = (wide["fs_div"] == "CFS").astype(int)  # 1 = CFS 우선
    w = wide.sort_values(["stock_code", "bsns_year", "reprt_code", "has_bs", "_fs_pref", "rcept_dt"],
                         ascending=[True, True, True, False, False, False], kind="mergesort")
    w = w.drop_duplicates(["stock_code", "bsns_year", "reprt_code"], keep="first").drop(columns="_fs_pref").copy()
    w["year"] = w["bsns_year"].astype(int)
    w["rep"] = w["reprt_code"].astype(str)
    return w


def build_ttm(rep_df):
    """report-level 레코드: TTM(분기 누적 조합), 성장률(누적 동기 YoY), 비율, eff_dt."""
    idx = rep_df.set_index(["stock_code", "year", "rep"])
    rows = []
    for _, r in rep_df.iterrows():
        code, y, rep = r["stock_code"], r["year"], r["rep"]
        d = {"stock_code": code, "year": y, "rep": rep, "fs_div": r["fs_div"], "rcept_dt": r["rcept_dt"],
             "assets": r.get("assets_v"), "liab": r.get("liab_v"), "equity": r.get("equity_v"),
             "rev_cum": r.get("rev_v"), "op_cum": r.get("op_v"), "ni_cum": r.get("ni_v"),
             "rev_prev": r.get("rev_p"), "op_prev": r.get("op_p"), "ni_prev": r.get("ni_p")}
        # 누적 동기 YoY 성장률 (보고서 자체의 전기동기 금액 사용)
        with np.errstate(divide="ignore", invalid="ignore"):
            d["rev_g"] = (r.get("rev_v") / r.get("rev_p") - 1.0) if (pd.notna(r.get("rev_v")) and pd.notna(r.get("rev_p")) and r.get("rev_p") > 0) else np.nan
            d["op_g"] = (r.get("op_v") / r.get("op_p") - 1.0) if (pd.notna(r.get("op_v")) and pd.notna(r.get("op_p")) and r.get("op_p") > 0) else np.nan
        if rep == "11011":
            d["rev_ttm"], d["op_ttm"], d["ni_ttm"] = r.get("rev_v"), r.get("op_v"), r.get("ni_v")
            d["eff_dt_ttm"] = r["rcept_dt"]
            d["src_ttm"] = f"{y}A"
        else:
            try:
                prev_a = idx.loc[(code, y - 1, "11011")]
                prev_q = idx.loc[(code, y - 1, rep)]
            except KeyError:
                prev_a = prev_q = None
            if prev_a is not None and prev_q is not None:
                for k, col in [("rev_ttm", "rev"), ("op_ttm", "op"), ("ni_ttm", "ni")]:
                    cur_v = r.get(col + "_v")
                    a_v = prev_a.get(col + "_v")
                    pq_v = prev_q.get(col + "_v")
                    d[k] = cur_v + a_v - pq_v if pd.notna(cur_v) and pd.notna(a_v) and pd.notna(pq_v) else np.nan
                d["eff_dt_ttm"] = max(r["rcept_dt"], prev_a["rcept_dt"], prev_q["rcept_dt"])
            else:
                d["rev_ttm"] = d["op_ttm"] = d["ni_ttm"] = np.nan
                d["eff_dt_ttm"] = r["rcept_dt"]
            d["src_ttm"] = f"{y}{rep}"
        with np.errstate(divide="ignore", invalid="ignore"):
            d["roe"] = (d["ni_ttm"] / d["equity"]) if (pd.notna(d["ni_ttm"]) and pd.notna(d["equity"]) and d["equity"] > 0) else np.nan
            d["opm"] = (d["op_ttm"] / d["rev_ttm"]) if (pd.notna(d["op_ttm"]) and pd.notna(d["rev_ttm"]) and d["rev_ttm"] > 0) else np.nan
            d["debt_ratio"] = (d["liab"] / d["equity"]) if (pd.notna(d["liab"]) and pd.notna(d["equity"]) and d["equity"] > 0) else np.nan
        rows.append(d)
    return pd.DataFrame(rows)


def signal_dates():
    close = pd.read_parquet(DATA / "close.parquet")
    cal = close.index
    ym = cal.to_period("M")
    month_ends = pd.Series(cal, index=ym).groupby(level=0).max()
    sds = pd.DatetimeIndex(month_ends.values)
    q = sds[[d.month in (3, 6, 9, 12) for d in sds]]
    return q[(q >= pd.Timestamp("2015-03-31")) & (q <= pd.Timestamp("2026-09-30"))]


# 보고 기간 순서: 1분기(11013) → 반기(11012) → 3분기(11014) → 사업보고서(11011)
REPRT_ORDER = {"11013": 0, "11012": 1, "11014": 2, "11011": 3}


def _latest_before(df, date_col, sd, extra_filter=None):
    """신호일 sd 이전에 이용 가능한(date_col < sd) 보고서 중 **보고 기간(bsns_year, reprt_code)이 가장 최신**인 것을 고른다.

    v5.1 수정(Muse 리뷰): 이전에는 date_col 최대(최신 접수일)만 봤기 때문에, 기재정정으로 옛 연도 보고서가
    늦게 접수되면(예: 현대차 2015~2020 사업보고서가 2022-02-17 접수) 그 옛 보고서가 최신 연도 보고서를 덮었다.
    이제 (연도, 보고서 종류) 기준 최신 기간을 우선하고, 같은 기간이면 최신 date_col(접수일)을 택한다.
    미래 접수(date_col >= sd) 보고서는 절대 선택하지 않는다(보수적 PIT 유지).
    """
    m = df[df[date_col] < sd]
    if extra_filter is not None:
        m = m[extra_filter(m)]
    if m.empty:
        return m
    m = m.copy()
    m["_rep_ord"] = m["rep"].astype(str).map(REPRT_ORDER)
    if m["_rep_ord"].isna().any():
        raise ValueError("unknown reprt_code in _latest_before")
    m["_period"] = m["year"].astype(int) * 10 + m["_rep_ord"].astype(int)
    m = m.sort_values(["stock_code", "_period", date_col], ascending=[True, True, True], kind="mergesort")
    return m.drop_duplicates("stock_code", keep="last").drop(columns=["_rep_ord", "_period"])


def build_fund_pit(ttm):
    sds = signal_dates()
    mcap = pd.read_parquet(DATA / "mcap.parquet")
    ttm = ttm.copy()
    for c in ["ni_ttm", "equity", "rev_ttm", "op_ttm"]:
        ttm[c] = pd.to_numeric(ttm[c], errors="coerce").astype(float)
    out = []
    for sd in sds:
        # (1) 재무상태표: sd 이전 접수된 가장 최신 보고서
        bs = _latest_before(ttm, "rcept_dt", sd).set_index("stock_code")
        # (2) TTM 유효 보고서: eff_dt_ttm < sd, TTM 값 존재
        tt = _latest_before(ttm, "eff_dt_ttm", sd, lambda m: m["ni_ttm"].notna() | m["rev_ttm"].notna()).set_index("stock_code")
        # (3) 성장률: sd 이전 접수 보고서 중 rev_g/op_g 존재
        gr = _latest_before(ttm, "rcept_dt", sd, lambda m: m["rev_g"].notna() | m["op_g"].notna()).set_index("stock_code")
        codes = bs.index.unique()
        mc = pd.to_numeric(mcap.loc[sd], errors="coerce").astype(float)
        snap = pd.DataFrame(index=codes)
        snap["sd"] = sd
        snap["equity"] = bs["equity"]
        snap["assets"] = bs["assets"]
        snap["liab"] = bs["liab"]
        snap["debt_ratio"] = bs["debt_ratio"]
        snap["src_rep_bs"] = [f"{y}{p}" for y, p in zip(bs["year"], bs["rep"])]
        snap["fs_div"] = bs["fs_div"]
        snap["rcept_dt_bs"] = bs["rcept_dt"]
        snap["lag_days"] = (sd - bs["rcept_dt"]).dt.days
        snap["roe"] = tt["roe"].reindex(codes)
        snap["opm"] = tt["opm"].reindex(codes)
        snap["ni_ttm"] = tt["ni_ttm"].reindex(codes)
        snap["rev_ttm"] = tt["rev_ttm"].reindex(codes)
        snap["op_ttm"] = tt["op_ttm"].reindex(codes)
        snap["src_rep_ttm"] = tt["src_ttm"].reindex(codes)
        snap["eff_dt_ttm"] = tt["eff_dt_ttm"].reindex(codes)
        snap["rev_yoy"] = gr["rev_g"].reindex(codes)
        snap["op_yoy"] = gr["op_g"].reindex(codes)
        snap["src_rep_g"] = [f"{y}{p}" if pd.notna(y) else None for y, p in zip(gr["year"].reindex(codes), gr["rep"].reindex(codes))]
        snap["rcept_dt_g"] = gr["rcept_dt"].reindex(codes)
        snap["mcap"] = pd.to_numeric(mc.reindex(snap.index), errors="coerce").astype(float).to_numpy()
        snap["ni_ttm"] = pd.to_numeric(snap["ni_ttm"], errors="coerce").astype(float)
        snap["equity"] = pd.to_numeric(snap["equity"], errors="coerce").astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            snap["ep"] = np.where(snap["mcap"] > 0, snap["ni_ttm"] / snap["mcap"], np.nan)
            snap["bp"] = np.where(snap["mcap"] > 0, snap["equity"] / snap["mcap"], np.nan)
        snap = snap.reset_index().rename(columns={"index": "code"})
        if "stock_code" in snap.columns:
            snap = snap.rename(columns={"stock_code": "code"})
        out.append(snap)
    fp = pd.concat(out, ignore_index=True)
    # 컬럼 순서 정리
    front = ["sd", "code", "roe", "opm", "debt_ratio", "rev_yoy", "op_yoy", "ep", "bp",
             "ni_ttm", "rev_ttm", "op_ttm", "equity", "assets", "liab", "mcap",
             "src_rep_bs", "src_rep_ttm", "src_rep_g", "fs_div", "rcept_dt_bs", "eff_dt_ttm", "rcept_dt_g", "lag_days"]
    fp = fp[[c for c in front if c in fp.columns]]
    return fp


# ---------------- 공시 이벤트 ----------------
DILUTION_KEYS = ["유상증자", "유무상증자", "전환사채", "신주인수권부사채", "교환사채", "감자결정", "상각형조건부자본증권",
                 "자기주식처분", "신탁계약에의한자기주식처분"]
RISK_KEYS = ["회생절차", "부도발생", "영업정지", "채권은행등의관리절차", "상장폐지", "소송등의제기", "횡령", "배임",
             "해산사유"]
BUYBACK_KEYS = ["자기주식취득결정", "자기주식취득신탁계약체결결정"]


def classify(report_nm):
    core = str(report_nm)
    for pre in ["[기재정정]", "[첨부정정]", "[첨부추가]", "[연장결정]", "[정정]"]:
        core = core.replace(pre, "")
    core = core.strip()
    is_sub = "자회사의 주요경영사항" in core
    tags = set()
    if any(k in core for k in DILUTION_KEYS):
        tags.add("dilution")
    if any(k in core for k in RISK_KEYS):
        tags.add("risk")
    if any(k in core for k in BUYBACK_KEYS):
        tags.add("buyback")
    if is_sub:
        tags = {t + "_sub" for t in tags}
    return core, tags


def build_discl_pit():
    files = sorted(glob.glob(str(OD / "discl_B" / "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(["stock_code", "rcept_no"])
    df["rcept_dt"] = pd.to_datetime(df["rcept_dt"], format="%Y%m%d", errors="coerce")
    df = df[df["rcept_dt"].notna()].copy()
    ct = df["report_nm"].map(classify)
    df["core"] = [c for c, _ in ct]
    df["tags"] = [t for _, t in ct]
    df["is_dilution"] = df["tags"].map(lambda s: ("dilution" in s) or ("dilution_sub" in s))
    df["is_risk"] = df["tags"].map(lambda s: ("risk" in s) or ("risk_sub" in s))
    df["is_buyback"] = df["tags"].map(lambda s: ("buyback" in s) or ("buyback_sub" in s))
    # 기재정정·연장결정 등 같은 이벤트 중복 접수 제거(같은 core 60일 내 재접수는 1건)
    df = df.sort_values(["stock_code", "core", "rcept_dt"])
    df["prev_dt"] = df.groupby(["stock_code", "core"])["rcept_dt"].shift(1)
    df["dup_corr"] = ((df["rcept_dt"] - df["prev_dt"]).dt.days <= 60)
    df = df[~df["dup_corr"]].copy()

    sds = signal_dates()
    parts = []
    for win in (90, 180, 365):
        w = df[df["rcept_dt"] < sds.max()]  # 전체
        rows = []
        for sd in sds:
            lo = sd - pd.Timedelta(days=win)
            x = df[(df["rcept_dt"] < sd) & (df["rcept_dt"] > lo)]
            agg = x.groupby("stock_code").agg(**{
                f"dil_{win}": ("is_dilution", "sum"), f"risk_{win}": ("is_risk", "sum"),
                f"buy_{win}": ("is_buyback", "sum")})
            agg["sd"] = sd
            rows.append(agg.reset_index())
        parts.append(pd.concat(rows, ignore_index=True))
    long = parts[0]
    for p in parts[1:]:
        long = long.merge(p, on=["sd", "stock_code"], how="outer")
    meta = pd.read_csv(DATA / "panel_meta.csv", dtype={"Unnamed: 0": str})
    all_codes = meta["Unnamed: 0"].str.zfill(6).tolist()
    grid = pd.MultiIndex.from_product([sds, all_codes], names=["sd", "code"]).to_frame(index=False)
    grid = grid.merge(long.rename(columns={"stock_code": "code"}), on=["sd", "code"], how="left")
    cnt_cols = [c for c in grid.columns if c.startswith(("dil_", "risk_", "buy_"))]
    grid[cnt_cols] = grid[cnt_cols].fillna(0).astype(int)
    return grid, df


def main():
    print("loading fin...", flush=True)
    wide = load_fin()
    rep = pick_fs(wide)
    print("reports:", len(rep), "stocks:", rep["stock_code"].nunique(), flush=True)
    ttm = build_ttm(rep)
    fund = build_fund_pit(ttm)
    fund.to_parquet(OD / "fund_pit.parquet", index=False)
    print("fund_pit:", fund.shape, flush=True)

    discl, ddf = build_discl_pit()
    discl.to_parquet(OD / "discl_pit.parquet", index=False)
    ddf[["stock_code", "rcept_dt", "core", "is_dilution", "is_risk", "is_buyback", "tags"]].to_parquet(
        OD / "discl_events.parquet", index=False)
    print("discl_pit:", discl.shape, "events:", len(ddf), flush=True)

    meta = pd.read_csv(DATA / "panel_meta.csv", dtype={"Unnamed: 0": str})
    meta["code"] = meta["Unnamed: 0"].str.zfill(6)
    f = fund.copy()
    f["has_any"] = f[["roe", "opm", "debt_ratio"]].notna().any(axis=1)
    cov = f.groupby("sd").agg(n_bs=("debt_ratio", lambda s: s.notna().sum()),
                              n_roe=("roe", lambda s: s.notna().sum()),
                              n_opm=("opm", lambda s: s.notna().sum()),
                              n_ep=("ep", lambda s: s.notna().sum()),
                              n_bp=("bp", lambda s: s.notna().sum()),
                              n_revyoy=("rev_yoy", lambda s: s.notna().sum()),
                              n_opyoy=("op_yoy", lambda s: s.notna().sum()),
                              n_codes=("code", "nunique")).reset_index()
    d = discl.groupby("sd").agg(n_dil_180=("dil_180", lambda s: (s > 0).sum()),
                                n_dil_365=("dil_365", lambda s: (s > 0).sum()),
                                n_risk_180=("risk_180", lambda s: (s > 0).sum())).reset_index()
    cov = cov.merge(d, on="sd", how="left")
    cov["cov_roe_pct"] = cov["n_roe"] / cov["n_codes"] * 100
    cov.to_csv(RES / "v5_opendart_coverage.csv", index=False)
    print(cov.round(1).to_string(index=False), flush=True)

    call_fin = OD / "fin_calls.jsonl"
    n_calls_fin = sum(1 for _ in open(call_fin)) if call_fin.exists() else 0
    call_disc = OD / "discl_calls.jsonl"
    n_calls_disc = sum(1 for _ in open(call_disc)) if call_disc.exists() else 0
    summary = {
        "universe_codes": int(meta["code"].nunique()),
        "fin_reports": int(len(rep)),
        "fin_stocks": int(rep["stock_code"].nunique()),
        "fin_years": [int(x) for x in sorted(rep["year"].unique().tolist())],
        "fin_reprt_codes": sorted(rep["rep"].unique().tolist()),
        "fs_div_used": {str(k): int(v) for k, v in rep["fs_div"].value_counts().items()},
        "fin_api_calls_logged": int(n_calls_fin),
        "discl_api_pages_logged": int(n_calls_disc),
        "discl_universe_rows": int(len(ddf)),
        "discl_stocks": int(ddf["stock_code"].nunique()),
        "discl_events_dilution": int(ddf["is_dilution"].sum()),
        "discl_events_risk": int(ddf["is_risk"].sum()),
        "discl_events_buyback": int(ddf["is_buyback"].sum()),
        "signal_dates": [str(pd.Timestamp(d).date()) for d in signal_dates()],
        "coverage_last3": [{k: (str(v.date()) if k == "sd" else v) for k, v in rec.items()} for rec in cov.tail(3).to_dict("records")],
    }
    (RES / "v5_opendart_panel_meta.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "coverage_last3"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
