"""Step 3: Naver 모바일 연간 재무 API로 종목별 BPS/EPS/PBR/PER(최근 3개 확정 회계연도 + 당해 추정) 수집.

- 소스: https://m.stock.naver.com/api/stock/{code}/finance/annual
- 응답: financeInfo.trTitleList (key=YYYY12, isConsensus Y/N), rowList(titles: BPS, EPS, PBR, PER, 당기순이익, ROE ...)
- 한계: Naver가 최근 4개 회계연도만 제공(2023~2026E). 2010~2022년 과거 재무 데이터는 확보 불가(KRX 로그인 차단, FnGuide 차단).
- 사용: python3 03_fundamentals.py [--workers 3]
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "finance"
CACHE.mkdir(parents=True, exist_ok=True)
H = {"User-Agent": "Mozilla/5.0"}


def num(v):
    if v is None:
        return None
    s = str(v).replace(",", "").strip()
    if s in ("", "-", "N/A"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def fetch_one(code):
    p = CACHE / f"{code}.json"
    if p.exists() and p.stat().st_size > 50:
        return code, "cached"
    try:
        r = requests.get(f"https://m.stock.naver.com/api/stock/{code}/finance/annual", headers=H, timeout=30)
        r.raise_for_status()
        d = r.json()
        json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False)
        return code, "ok"
    except Exception as e:
        return code, f"ERR {type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    codes = pd.read_csv(ROOT / "data" / "universe_kospi_common.csv", dtype={"code": str})["code"].tolist()
    from concurrent.futures import ThreadPoolExecutor, as_completed
    errs = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_one, c) for c in codes]
        for i, f in enumerate(as_completed(futs), 1):
            code, st = f.result()
            if st.startswith("ERR"):
                errs += 1
                print(code, st, flush=True)
    print("fetched. errors:", errs)

    rows = []
    for c in codes:
        p = CACHE / f"{c}.json"
        if not p.exists():
            continue
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        fi = d.get("financeInfo") or {}
        titles = fi.get("trTitleList") or []
        rowmap = {r["title"]: {k: num(v.get("value")) for k, v in r.get("columns", {}).items()} for r in fi.get("rowList", [])}
        for t in titles:
            key = t["key"]
            rows.append({
                "code": c,
                "fy": key,
                "is_consensus": t.get("isConsensus"),
                "BPS": rowmap.get("BPS", {}).get(key),
                "EPS": rowmap.get("EPS", {}).get(key),
                "PBR": rowmap.get("PBR", {}).get(key),
                "PER": rowmap.get("PER", {}).get(key),
                "ROE": rowmap.get("ROE", {}).get(key),
                "DPS": rowmap.get("주당배당금", {}).get(key),
                "net_income": rowmap.get("당기순이익", {}).get(key),
                "revenue": rowmap.get("매출액", {}).get(key),
            })
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "data" / "fundamentals_annual.csv", index=False)
    print(df.groupby(["fy", "is_consensus"]).size())
    print("BPS non-null by fy:", df.groupby("fy")["BPS"].count().to_dict())


if __name__ == "__main__":
    main()
