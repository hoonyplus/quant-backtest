"""Step 1: KOSPI 종목 리스트와 현재 시가총액·주식수 추정치를 Naver 모바일 API에서 수집.

- 소스: https://m.stock.naver.com/api/stocks/marketValue/KOSPI?page=N&pageSize=100
- KRX 정보데이터시스템은 2026-12 현재 로그인(카카오/네이버) 필수라 접근 불가 → Naver 사용.
- 시가총액 단위: 억원 (문자열, 콤마 포함). 상장주식수 = 시가총액 / 종가 로 추정.
"""
import json
import time
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)
H = {"User-Agent": "Mozilla/5.0"}


def main():
    base = "https://m.stock.naver.com/api/stocks/marketValue/KOSPI"
    rows = []
    page = 1
    while True:
        r = requests.get(base, params={"page": page, "pageSize": 100}, headers=H, timeout=30)
        r.raise_for_status()
        d = r.json()
        stocks = d.get("stocks", [])
        if not stocks:
            break
        rows.extend(stocks)
        total = d.get("totalCount")
        print(f"page {page}: {len(stocks)} rows, cumulative {len(rows)}/{total}", flush=True)
        if total and len(rows) >= total:
            break
        page += 1
        time.sleep(0.4)

    out = []
    for s in rows:
        mv = s.get("marketValue", "0").replace(",", "")
        cp = s.get("closePrice", "0").replace(",", "")
        try:
            mv_100m = float(mv)  # 억원
            close = float(cp)
        except ValueError:
            continue
        shares = mv_100m * 1e8 / close if close > 0 else None
        out.append({
            "code": s.get("itemCode"),
            "name": s.get("stockName"),
            "stockEndType": s.get("stockEndType"),
            "sosok": s.get("sosok"),
            "close": close,
            "marketValue_100m_krw": mv_100m,
            "shares_est": shares,
            "tradingValue_100m_krw": float(str(s.get("accumulatedTradingValue", "0")).replace(",", "").replace("-", "0") or 0),
        })
    json.dump(rows, open(DATA / "raw_naver_kospi_marketvalue.json", "w", encoding="utf-8"), ensure_ascii=False)
    import pandas as pd
    df = pd.DataFrame(out)
    df.to_csv(DATA / "universe_kospi_current_all.csv", index=False, encoding="utf-8-sig")
    print("total rows:", len(df))
    print(df["stockEndType"].value_counts())
    # 보통주 필터: stockEndType == stock, 코드가 숫자 6자리이며 끝이 0 (우선주는 보통 끝이 5/7/9 등), 이름에 우/우B 제외
    d = df[df["stockEndType"] == "stock"].copy()
    pref = d["name"].str.contains(r"우$|우B$|우C$|\d우B?$", regex=True)
    common = d[~pref & d["code"].str.match(r"^\d{6}$") & d["code"].str.endswith("0")].copy()
    common = common.sort_values("marketValue_100m_krw", ascending=False).reset_index(drop=True)
    common.to_csv(DATA / "universe_kospi_common.csv", index=False)
    print("common stocks:", len(common))
    print(common.head(15).to_string())


if __name__ == "__main__":
    main()
