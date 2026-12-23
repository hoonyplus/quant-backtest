"""OpenDART 공시목록 수집 (v5) — list.json 주요사항보고(pblntf_ty=B) 월별 창 → 캐시.

- 왜 B인가: 유상증자 결정·전환사채(CB)/신주인수권부사채(BW) 발행결정·교환사채·자기주식 취득/처분·
  합병/분할 등 희석·자본거래 이벤트가 '주요사항보고서'로 접수된다.
- 범위: 2015-01 ~ 2026-12 월별 창(bgn_de~end_de 최대 3개월 제한 내), page_count=100 페이지네이션.
- 유니버스(824종목) stock_code 행만 저장(다른 종목 행은 버림). 호출 로그: data/opendart/discl_calls.jsonl
- 캐시: data/opendart/discl_B/{YYYYMM}.parquet (재개 가능)
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OD = ROOT / "data" / "opendart"
DIS = OD / "discl_B"
DIS.mkdir(parents=True, exist_ok=True)
BASE = "https://opendart.fss.or.kr/api/"
CALL_LOG = OD / "discl_calls.jsonl"

KEEP_COLS = ["corp_code", "corp_name", "stock_code", "corp_cls", "report_nm", "rcept_no", "rcept_dt", "flr_nm", "rm"]


def get_key():
    k = os.environ.get("OPENDART_API_KEY", "").strip()
    if not k:
        raise SystemExit("OPENDART_API_KEY environment variable is missing")
    return k


def api_get(endpoint, params):
    q = dict(params)
    q["crtfc_key"] = get_key()
    url = BASE + endpoint + "?" + urlencode(q)
    with urlopen(url, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def months_between(a, b):
    ya, ma = map(int, a.split("-"))
    yb, mb = map(int, b.split("-"))
    out = []
    y, m = ya, ma
    while (y, m) <= (yb, mb):
        out.append(f"{y:04d}{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def fetch_month(ym, uni_stock, max_pages=60):
    import calendar
    y, m = int(ym[:4]), int(ym[4:])
    bgn = f"{ym}01"
    last_day = calendar.monthrange(y, m)[1]
    end = f"{ym}{last_day:02d}"
    rows = []
    pages = 0
    log = []
    pg = 1
    while True:
        for attempt in range(4):
            try:
                j = api_get("list.json", {"pblntf_ty": "B", "bgn_de": bgn, "end_de": end,
                                          "page_no": str(pg), "page_count": "100"})
                break
            except Exception as e:
                print("retry", ym, pg, repr(e), flush=True)
                time.sleep(3 + attempt * 3)
        else:
            raise RuntimeError(f"list failed {ym} {pg}")
        st = j.get("status")
        if st in ("020", "021", "022"):
            print("rate limit", st, ym, flush=True)
            time.sleep(30)
            continue
        items = j.get("list") or []
        pages += 1
        log.append({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "month": ym, "page": pg, "status": st,
                    "rows": len(items)})
        if st != "000" or not items:
            break
        for it in items:
            if (it.get("stock_code") or "").strip() in uni_stock:
                r = {c: it.get(c, "") for c in KEEP_COLS}
                rows.append(r)
        tp = int(j.get("total_page") or 1)
        pg += 1
        if pg > tp or pages >= max_pages:
            break
        time.sleep(0.05)
    return ym, rows, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2015-01")
    ap.add_argument("--end", default="2026-12")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    meta = pd.read_csv(ROOT / "data" / "panel_meta.csv", dtype={"Unnamed: 0": str})
    uni_stock = set(meta["Unnamed: 0"].str.zfill(6))
    months = months_between(args.start, args.end)
    todo = [m for m in months if not (DIS / f"{m}.parquet").exists()]
    print("months todo:", len(todo), flush=True)
    t0 = time.time()
    logs = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_month, m, uni_stock): m for m in todo}
        for f in futs:
            ym, rows, lg = f.result()
            pd.DataFrame(rows, columns=KEEP_COLS).to_parquet(DIS / f"{ym}.parquet", index=False)
            logs.extend(lg)
            print(f"saved {ym}: uni_rows={len(rows)} pages={len(lg)} elapsed={time.time()-t0:.0f}s", flush=True)
    with open(CALL_LOG, "a") as f:
        for r in logs:
            f.write(json.dumps(r) + "\n")
    print("total pages this run:", len(logs), flush=True)


if __name__ == "__main__":
    main()
