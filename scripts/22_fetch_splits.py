"""Yahoo Finance에서 KOSPI 종목별 분할·무상증자(split) 이벤트를 받아 캐시한다(거래대금 보정용).

배경: Naver siseJson은 가격은 분할 조정(수정주가)으로 주지만 거래량은 원주식수(미조정)로 준다.
→ 거래대금(수정종가×원거래량)이 분할 종목의 과거 구간에서 분할배수만큼 과소계산된다(예: 삼성전자 2010년 1/50).
Yahoo split 이벤트(ratio)로 누적 분할배수를 계산해 과거 거래대금을 보정한다.

출력: data/splits_yahoo.json  {"code": [{"date": "YYYY-MM-DD", "ratio": 50.0}, ...]}
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
P1 = int(datetime(2007, 6, 1, tzinfo=timezone.utc).timestamp())
P2 = int(datetime(2026, 12, 22, tzinfo=timezone.utc).timestamp())
H = {"User-Agent": "Mozilla/5.0"}


def fetch_splits(code):
    sym = f"{code}.KS"
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1={P1}&period2={P2}&interval=1mo&events=split"
    for attempt in range(3):
        try:
            r = requests.get(url, headers=H, timeout=20)
            if r.status_code != 200:
                time.sleep(1.0 + attempt)
                continue
            j = r.json()
            res = j["chart"]["result"][0]
            ev = res.get("events", {}).get("splits", {}) or {}
            out = []
            for _, e in ev.items():
                d = datetime.fromtimestamp(e["date"], tz=timezone.utc).strftime("%Y-%m-%d")
                out.append({"date": d, "ratio": float(e["numerator"]) / float(e["denominator"])})
            out.sort(key=lambda x: x["date"])
            return code, out, "ok"
        except Exception as ex:
            time.sleep(1.0 + attempt)
            err = repr(ex)[:120]
    return code, [], f"ERR {err}"


def main():
    uni = pd.read_csv(DATA / "universe_kospi_common.csv", dtype={"code": str})
    codes = [c.zfill(6) for c in uni["code"]]
    fp = DATA / "splits_yahoo.json"
    done = json.loads(fp.read_text()) if fp.exists() else {}
    todo = [c for c in codes if c not in done]
    print("total", len(codes), "todo", len(todo), flush=True)
    n = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch_splits, c) for c in todo]
        for f in as_completed(futs):
            code, out, st = f.result()
            done[code] = out
            n += 1
            if st != "ok":
                print("fail", code, st, flush=True)
            if n % 50 == 0:
                fp.write_text(json.dumps(done, ensure_ascii=False))
                print(n, "done", flush=True)
    fp.write_text(json.dumps(done, ensure_ascii=False))
    nz = {k: v for k, v in done.items() if v}
    print("codes with splits:", len(nz), "of", len(done))
    for k, v in list(nz.items())[:30]:
        print(k, v)


if __name__ == "__main__":
    main()
