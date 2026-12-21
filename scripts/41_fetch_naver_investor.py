"""네이버 Npay 증권 투자자별 매매동향 수집 (v4 R2 데이터 준비).

- 엔드포인트: https://stock.naver.com/api/stockSecurity/investor-trend/v2/domestic/{code}/paged?exchangeType=all&size=200&index={page}
- 2010년 이후 유니버스 등장 종목(현재 상장 824 중)을 유니버스 등장 빈도 내림차순으로 수집.
- 페이지당 200거래일, 신호일 기준 60일 롤링이 2010-01부터 가능하도록 2009-06-01 이후 행만 저장.
- 저장: data/naver_investor/{code}.parquet [date, fnet, onet, inet, fhold, fratio, vol, close_raw]
  (fnet/onet/inet = 외국인/기관/개인 순매수 주식수, fhold = 외국인 보유주식수, fratio = 외국인 보유율(%), vol = 거래량, close_raw = 원주가)
- 인자: 시간예산(초). 예산 내에서 최대한 처리하고 상태를 저장 후 종료한다.
"""
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data" / "naver_investor"
OUT.mkdir(parents=True, exist_ok=True)
STATE = OUT / "_progress.json"
ORDER = OUT / "_codes_order.json"
URL = "https://stock.naver.com/api/stockSecurity/investor-trend/v2/domestic/{code}/paged?exchangeType=all&size=200&index={page}"
CUTOFF = "2009-06-01"
MAX_PAGE = 30


def build_code_order():
    if ORDER.exists():
        return json.loads(ORDER.read_text())
    import v2_lib as L
    import v3_lib as V3
    p = V3.load_panels_f32()
    f = V3.build_features_f32(p)
    sd, _ = L.calendar(p["close"])
    from collections import Counter
    cnt = Counter()
    for s in sd:
        if s >= pd.Timestamp("2010-01-01"):
            for c in L.universe_at(f, s):
                cnt[c] += 1
    codes = [c for c, _ in cnt.most_common()]
    ORDER.write_text(json.dumps(codes))
    return codes


def fetch_code(code, sess):
    rows = []
    for page in range(MAX_PAGE):
        for attempt in range(3):
            try:
                r = sess.get(URL.format(code=code, page=page), timeout=15)
                if r.status_code != 200:
                    raise RuntimeError(f"http {r.status_code}")
                j = r.json()
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.0 + attempt)
        items = j.get("items") or []
        if not items:
            break
        for it in items:
            k = it.get("krx") or {}
            rows.append({
                "date": it.get("localTradedAt"),
                "fnet": k.get("foreignNetVolume"), "onet": k.get("organizationNetVolume"), "inet": k.get("individualNetVolume"),
                "fhold": it.get("foreignHoldingStockQuantity"), "fratio": it.get("foreignHoldingRatio"),
                "vol": k.get("tradingVolume"), "close_raw": k.get("closingPrice"),
            })
        oldest = items[-1].get("localTradedAt")
        if not j.get("hasNext", False) or (oldest is not None and oldest < CUTOFF):
            break
    df = pd.DataFrame(rows)
    if len(df) == 0:
        return None
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] >= pd.Timestamp(CUTOFF)].drop_duplicates("date").sort_values("date").reset_index(drop=True)
    for c in ["fnet", "onet", "inet", "fhold", "fratio", "vol", "close_raw"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float64)
    return df


def main():
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 250.0
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    t0 = time.time()
    codes = build_code_order()
    done = set(json.loads(STATE.read_text())["done"]) if STATE.exists() else set()
    todo = [c for c in codes if c not in done]
    print(f"total codes {len(codes)}, done {len(done)}, todo {len(todo)}, budget {budget}s, workers {workers}", flush=True)
    lock = threading.Lock()
    errs = []

    def work(code):
        if time.time() - t0 > budget:
            return
        fp = OUT / f"{code}.parquet"
        if fp.exists():
            with lock:
                done.add(code)
            return
        try:
            sess = requests.Session()
            sess.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
                                 "Referer": f"https://stock.naver.com/domestic/stock/{code}/tradingTrend"})
            df = fetch_code(code, sess)
            if df is not None:
                df.to_parquet(fp, index=False)
            with lock:
                done.add(code)
        except Exception as e:  # noqa: BLE001
            with lock:
                errs.append((code, str(e)))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(work, todo))
    STATE.write_text(json.dumps({"done": sorted(done), "errors": errs, "updated": time.strftime("%Y-%m-%d %H:%M:%S")}))
    print(f"finished: done {len(done)}/{len(codes)}, errors {len(errs)}, elapsed {time.time() - t0:.1f}s", flush=True)
    if errs[:5]:
        print("sample errors:", errs[:5], flush=True)


if __name__ == "__main__":
    main()
