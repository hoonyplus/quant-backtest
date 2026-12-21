"""v4 R2: 네이버 투자자별 매매동향에서 월말 신호일 수급 피처(F1~F5)를 만든다 (1거래일 랙).

F1 = 20일 외국인 순매수량 합 ÷ 같은 기간 거래량 합
F2 = 60일 동일
F3 = 외국인 보유율(t-1) − 외국인 보유율(t-21)
F4 = 외국인 보유율(t-1) − 외국인 보유율(t-61)
F5 = 20일 기관 순매수량 합 ÷ 같은 기간 거래량 합
(t = 신호일. t-1 = 신호일 직전 거래일. API에 거래대금 필드가 없어 수량 비율을 사용.)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_lib as L  # noqa: E402
import v3_lib as V3  # noqa: E402

INV = ROOT / "data" / "naver_investor"
RES = ROOT / "results"


def main():
    p = V3.load_panels_f32()
    close = p["close"]
    cal = close.index
    sd, ed = L.calendar(close)
    # 신호일별 직전 거래일 위치
    pos = pd.Series(np.arange(len(cal)), index=cal)
    chk = []
    codes = sorted([f.stem for f in INV.glob("*.parquet")])
    print("parquet files:", len(codes), flush=True)

    # 월말 신호일별로 피처를 계산해 보관: 각 신호일 t-1 위치
    feats = {k: {} for k in ["F1", "F2", "F3", "F4", "F5"]}
    aux = {"fratio_mismatch": [], "missing_share": []}
    # 신호일 리스트 (2010-01~2026-12)
    sd_use = [d for d in sd if d >= pd.Timestamp("2010-01-01")]
    prev_pos = {d: pos[d] - 1 for d in sd_use if pos[d] >= 1}

    for i, code in enumerate(codes):
        df = pd.read_parquet(INV / f"{code}.parquet").set_index("date")
        df = df.reindex(cal)
        fnet, onet, inet = df["fnet"], df["onet"], df["inet"]
        vol, fratio, fhold = df["vol"], df["fratio"], df["fhold"]
        for name, net in [("F1", fnet), ("F2", fnet), ("F5", onet)]:
            win = 20 if name in ("F1", "F5") else 60
            s_net = net.rolling(win, min_periods=int(win * 0.7)).sum()  # NaN 스킵 합
            s_vol = vol.rolling(win, min_periods=int(win * 0.7)).sum()
            val = (s_net / s_vol.where(s_vol > 0))
            for d, pp in prev_pos.items():
                feats[name].setdefault(d, {})[code] = val.iloc[pp]
        for name, lag in [("F3", 21), ("F4", 61)]:
            val = fratio - fratio.shift(lag)
            for d, pp in prev_pos.items():
                v = val.iloc[pp] if pp >= lag else np.nan
                feats[name].setdefault(d, {})[code] = v
        # 진단: 보유율 변화 vs 순매수/상장주식수 근사 불일치 (60일)
        if i % 100 == 0:
            print("done", i, code, flush=True)

    # long format 저장
    rows = []
    for d in sd_use:
        dfd = pd.DataFrame({k: pd.Series(feats[k].get(d, {})) for k in feats})
        dfd["sd"] = d
        dfd["code"] = dfd.index
        rows.append(dfd.reset_index(drop=True))
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(RES / "v4_investor_feats_signal.parquet", index=False)
    n_codes = out.groupby("sd")["code"].nunique()
    print("signal dates:", len(sd_use), "feature coverage per month: median", n_codes.median(), "min", n_codes.min(), "max", n_codes.max())
    print("NaN shares:", out[["F1", "F2", "F3", "F4", "F5"]].isna().mean().round(4).to_dict())
    # 커버리지 요약 (종목별 최초/최종일)
    cov = []
    for code in codes:
        df = pd.read_parquet(INV / f"{code}.parquet", columns=["date"])
        cov.append({"code": code, "first": df["date"].min(), "last": df["date"].max(), "n": len(df)})
    cov = pd.DataFrame(cov)
    cov.to_csv(RES / "v4_investor_coverage.csv", index=False)
    print(cov.describe(include="all").to_string())
    print("codes starting after 2010-01:", int((cov["first"] > pd.Timestamp("2010-01-05")).sum()),
          "| codes ending before 2026-11:", int((cov["last"] < pd.Timestamp("2026-11-01")).sum()))
    print("DONE features", flush=True)


if __name__ == "__main__":
    main()
