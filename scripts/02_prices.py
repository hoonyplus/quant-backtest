"""Step 2: Naver siseJson API로 국내 일봉(수정주가) 전 종목 다운로드 + 캐시.

- 소스: https://api.finance.naver.com/siseJson.naver?symbol={code}&requestType=1&startTime=...&endTime=...&timeframe=day
- 응답은 JS 배열 문자열: [['날짜','시가','고가','저가','종가','거래량','외국인소진율'], ["20100104", ...], ...]
- 확인: 2018년 삼성전자 50:1 액면분할 구간에서 과거 가격이 분할 조정되어 내려옴(ex 2018-04-25 종가 50,400) → 수정주가.
- 사용: python3 02_prices.py [--workers 2] [--start 20100101] [--end 20261221]
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "prices"
CACHE.mkdir(parents=True, exist_ok=True)
LOG = ROOT / "logs" / "prices_download.log"
H = {"User-Agent": "Mozilla/5.0"}

# 벤치마크 지수 (네이버 symbol)
INDICES = {"KOSPI": "KOSPI", "KOSPI200": "KPI200", "KOSDAQ": "KOSDAQ"}


def parse_naver_js(text: str) -> pd.DataFrame:
    t = text.strip()
    t = t.replace("'", '"')
    i = t.find("[")
    if i < 0:
        raise ValueError("no array in response")
    t = t[i:]
    rows = json.loads(t)
    header = rows[0]
    data = rows[1:]
    df = pd.DataFrame(data, columns=header)
    return df


def fetch(symbol: str, start: str, end: str) -> pd.DataFrame:
    url = "https://api.finance.naver.com/siseJson.naver"
    params = {"symbol": symbol, "requestType": 1, "startTime": start, "endTime": end, "timeframe": "day"}
    r = requests.get(url, params=params, headers=H, timeout=60)
    r.raise_for_status()
    df = parse_naver_js(r.text)
    df.columns = [c.strip() for c in df.columns]
    ren = {"날짜": "date", "시가": "open", "고가": "high", "저가": "low", "종가": "close", "거래량": "volume", "외국인소진율": "foreign"}
    df = df.rename(columns=ren)
    for c in ["open", "high", "low", "close", "volume", "foreign"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates("date")
    return df[["date", "open", "high", "low", "close", "volume", "foreign"]]


def fetch_one(code: str, start: str, end: str):
    path = CACHE / f"{code}.csv"
    if path.exists() and path.stat().st_size > 100:
        return code, "cached", 0
    try:
        df = fetch(code, start, end)
        df.to_csv(path, index=False)
        return code, "ok", len(df)
    except Exception as e:
        return code, f"ERR {type(e).__name__}: {e}", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--start", default="20100101")
    ap.add_argument("--end", default="20261221")
    ap.add_argument("--sleep", type=float, default=0.15)
    args = ap.parse_args()

    uni = pd.read_csv(ROOT / "data" / "universe_kospi_common.csv", dtype={"code": str})
    codes = uni["code"].tolist()
    print("stocks:", len(codes), flush=True)

    # 지수 먼저
    for name, sym in INDICES.items():
        code, st, n = fetch_one(sym, args.start, args.end)
        print(f"[index] {name} {st} {n}", flush=True)

    from concurrent.futures import ThreadPoolExecutor, as_completed
    done = 0
    with open(LOG, "a", encoding="utf-8") as log, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = []
        for c in codes:
            futs.append(ex.submit(fetch_one, c, args.start, args.end))
            time.sleep(args.sleep)
        for f in as_completed(futs):
            code, st, n = f.result()
            done += 1
            if st != "cached":
                line = f"{time.strftime('%H:%M:%S')} {code} {st} {n}"
                log.write(line + "\n")
                log.flush()
                if st == "ok":
                    print(f"[{done}/{len(codes)}] {code} {st} rows={n}", flush=True)
                else:
                    print(f"[{done}/{len(codes)}] {code} {st}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
