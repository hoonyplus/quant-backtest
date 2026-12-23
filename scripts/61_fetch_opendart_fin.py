"""OpenDART 재무제표 수집 (v5) — fnlttMultiAcnt 다중회사 조회 → 연도·보고서별 캐시.

- 키: 환경변수 OPENDART_API_KEY (opendart.fss.or.kr HTTPS 요청에만 전송, 출력 금지).
- 대상: data/panel_meta.csv 의 824종목(KOSPI 보통주) → corpCode.xml 매핑.
- 단위: bsns_year 2015~2026 × reprt_code 11011(사업)/11012(반기)/11013(1Q)/11014(3Q).
- 호출: 다중회사 100개사 배치. fs_div 파라미터와 무관하게 응답에 CFS/OFS 행이 모두 오므로 1회 배치.
- 캐시: data/opendart/fin/{year}_{reprt}.parquet (재개 가능). 호출 로그: data/opendart/fin_calls.jsonl
- 저장 계정: 주요계정 중 분석에 쓰는 계정(매출·영업이익·순이익·자산·부채·자본·자본금·유동자산·유동부채·이익잉여금 계열)
  + 원문 계정명/금액 그대로 보존.
"""
import argparse
import io
import json
import os
import time
import zipfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree as ET

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OD = ROOT / "data" / "opendart"
FIN = OD / "fin"
FIN.mkdir(parents=True, exist_ok=True)
BASE = "https://opendart.fss.or.kr/api/"
CALL_LOG = OD / "fin_calls.jsonl"

# 분석 대상 계정(정확 매칭). 새 계정명이 나오면 여기만 넓히면 된다.
KEEP_ACCOUNTS = {
    "매출액", "수익(매출액)", "영업수익", "매출",
    "영업이익", "영업이익(손실)",
    "당기순이익", "당기순이익(손실)", "분기순이익", "분기순이익(손실)",
    "반기순이익", "반기순이익(손실)", "당기순이익(지배)", "지배기업의 소유주에게 귀속되는 당기순이익",
    "법인세차감전 순이익", "법인세차감전순이익",
    "자산총계", "부채총계", "자본총계", "자본금", "유동자산", "유동부채", "비유동자산", "비유동부채", "이익잉여금",
}
REPORTS = ["11011", "11012", "11013", "11014"]


def get_key():
    k = os.environ.get("OPENDART_API_KEY", "").strip()
    if not k:
        raise SystemExit("OPENDART_API_KEY environment variable is missing")
    return k


def api_get(endpoint, params, raw=False):
    q = dict(params)
    q["crtfc_key"] = get_key()
    url = BASE + endpoint + "?" + urlencode(q)
    with urlopen(url, timeout=90) as r:
        data = r.read()
    if raw:
        return data
    return json.loads(data.decode("utf-8"))


def read_number(s):
    if s is None:
        return None
    t = str(s).strip().replace(",", "")
    if t in ("", "-", "—"):
        return None
    try:
        return float(t)
    except ValueError:
        return None


def load_universe():
    meta = pd.read_csv(ROOT / "data" / "panel_meta.csv", dtype={"Unnamed: 0": str})
    uni = meta["Unnamed: 0"].str.zfill(6).tolist()
    cc = pd.read_csv(OD / "corp_codes.csv", dtype=str, keep_default_na=False)
    listd = cc[cc["stock_code"] != ""].copy()
    mp = dict(zip(listd["stock_code"], listd["corp_code"]))
    nm = dict(zip(listd["stock_code"], listd["corp_name"]))
    rows = [{"stock_code": c, "corp_code": mp.get(c, ""), "corp_name": nm.get(c, "")} for c in uni]
    df = pd.DataFrame(rows)
    df = df[df["corp_code"] != ""].reset_index(drop=True)
    return df


def _fetch_batch(batch, year, report, idx):
    """한 배치(≤100사) 호출. 재시도·레이트리밋 대기 포함. (status, rows_list, log_dict)"""
    for attempt in range(6):
        try:
            j = api_get("fnlttMultiAcnt.json", {"corp_code": ",".join(batch), "bsns_year": str(year),
                                                 "reprt_code": report, "fs_div": "CFS"})
        except Exception as e:
            print("  retry net", year, report, idx, repr(e), flush=True)
            time.sleep(4 + attempt * 4)
            continue
        st = j.get("status")
        if st in ("020", "021", "022", "800") or st == "100":
            print("  transient status", st, j.get("message"), "retry", year, report, idx, flush=True)
            time.sleep(15 + attempt * 10)
            continue
        items = j.get("list") or []
        log = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "year": year, "report": report,
               "batch": idx, "n_codes": len(batch), "status": st, "rows": len(items)}
        rows = []
        for it in items:
            nm = (it.get("account_nm") or "").strip()
            if nm not in KEEP_ACCOUNTS:
                continue
            rows.append({
                "corp_code": it.get("corp_code"), "stock_code": it.get("stock_code"),
                "bsns_year": it.get("bsns_year"), "reprt_code": it.get("reprt_code"),
                "rcept_no": it.get("rcept_no"), "fs_div": it.get("fs_div"), "sj_div": it.get("sj_div"),
                "account_nm": nm,
                "thstrm_amount": read_number(it.get("thstrm_amount")),
                "frmtrm_amount": read_number(it.get("frmtrm_amount")),
            })
        return st, rows, log
    raise RuntimeError(f"API call failed after retries: {year} {report} {idx}")


def fetch_year_report(codes, year, report, log, workers=4):
    from concurrent.futures import ThreadPoolExecutor
    batches = [codes[i:i + 100] for i in range(0, len(codes), 100)]
    out = []
    statuses = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_fetch_batch, b, year, report, i) for i, b in enumerate(batches)]
        for f in futs:
            st, rows, lg = f.result()
            statuses.append(st)
            log.append(lg)
            out.extend(rows)
    status_any = "013" if all(s == "013" for s in statuses) else "000"
    return pd.DataFrame(out), status_any


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2015-2026")
    ap.add_argument("--reports", default=",".join(REPORTS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    a, b = args.years.split("-")
    years = list(range(int(a), int(b) + 1))
    reports = args.reports.split(",")
    uni = load_universe()
    codes = uni["corp_code"].tolist()
    print(f"universe mapped: {len(uni)} corps, years {years}, reports {reports}", flush=True)
    log = []
    t0 = time.time()
    for y in years:
        for rep in reports:
            fp = FIN / f"{y}_{rep}.parquet"
            if fp.exists() and not args.force:
                continue
            df, st = fetch_year_report(codes, y, rep, log)
            df.to_parquet(fp, index=False)
            print(f"saved {fp.name}: status={st} rows={len(df)} corps={df['corp_code'].nunique() if len(df) else 0} elapsed={time.time()-t0:.0f}s", flush=True)
    with open(CALL_LOG, "a") as f:
        for r in log:
            f.write(json.dumps(r) + "\n")
    print("calls this run:", len(log))


if __name__ == "__main__":
    main()
