"""Step 2b: 워밍업용 과거 구간(2008-01-01~2009-12-31) 추가 다운로드 → cache/prices_pre/.

백테스트 성과 기간을 2010-01-04부터 시작하기 위해 12개월 모멘텀·200일 MA 계산용 과거 데이터를 확보한다.
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "prices_pre"
CACHE.mkdir(parents=True, exist_ok=True)
H = {"User-Agent": "Mozilla/5.0"}


def parse(text):
    t = text.strip().replace("'", '"')
    t = t[t.find("["):]
    rows = __import__("json").loads(t)
    df = pd.DataFrame(rows[1:], columns=[c.strip() for c in rows[0]])
    ren = {"날짜": "date", "시가": "open", "고가": "high", "저가": "low", "종가": "close", "거래량": "volume", "외국인소진율": "foreign"}
    df = df.rename(columns=ren)
    for c in ["open", "high", "low", "close", "volume", "foreign"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    return df.dropna(subset=["date"]).sort_values("date").drop_duplicates("date")[["date", "open", "high", "low", "close", "volume", "foreign"]]


def fetch_one(code):
    p = CACHE / f"{code}.csv"
    if p.exists() and p.stat().st_size > 50:
        return code, "cached", 0
    try:
        r = requests.get("https://api.finance.naver.com/siseJson.naver",
                         params={"symbol": code, "requestType": 1, "startTime": "20080101", "endTime": "20091231", "timeframe": "day"},
                         headers=H, timeout=60)
        r.raise_for_status()
        df = parse(r.text)
        df.to_csv(p, index=False)
        return code, "ok", len(df)
    except Exception as e:
        return code, f"ERR {type(e).__name__}: {e}", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    codes = pd.read_csv(ROOT / "data" / "universe_kospi_common.csv", dtype={"code": str})["code"].tolist()
    for sym in ["KOSPI", "KPI200", "KOSDAQ"]:
        print("[index]", sym, fetch_one(sym), flush=True)
    from concurrent.futures import ThreadPoolExecutor, as_completed
    errs = 0
    n = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_one, c) for c in codes]
        for f in as_completed(futs):
            code, st, k = f.result()
            n += 1
            if st == "ERR":
                errs += 1
                print(code, st, flush=True)
    print("done", n, "errors", errs)


if __name__ == "__main__":
    main()
