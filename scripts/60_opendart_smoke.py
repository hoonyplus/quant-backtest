"""OpenDART API 스모크 테스트 (v5).

- 키는 환경변수 OPENDART_API_KEY에서만 읽고, opendart.fss.or.kr HTTPS 요청에만 전송한다.
- 출력·로그에 키를 남기지 않는다.
- 확인 항목: corpCode.xml 파싱(종목코드↔corp_code), fnlttMultiAcnt(다중회사) 연도별 가용성,
  fnlttSinglAcnt, list.json(공시목록, pblntf_ty=B) 페이지 규모, 호출 한도 헤더.
"""
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "opendart"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://opendart.fss.or.kr/api/"


def get_key():
    k = os.environ.get("OPENDART_API_KEY", "").strip()
    if not k:
        raise SystemExit("OPENDART_API_KEY environment variable is missing")
    return k


def call(endpoint, params, raw=False):
    q = dict(params)
    q["crtfc_key"] = get_key()
    url = BASE + endpoint + "?" + urlencode(q)
    with urlopen(url, timeout=60) as r:
        data = r.read()
        hdrs = {k: v for k, v in r.headers.items() if k.lower().startswith("x-") or k.lower() == "content-type"}
    if raw:
        return data, hdrs
    return json.loads(data.decode("utf-8")), hdrs


def fetch_corp_codes():
    fp = OUT / "corp_codes.csv"
    if fp.exists():
        return pd.read_csv(fp, dtype=str)
    data, _ = call("corpCode.xml", {}, raw=True)
    zf = zipfile.ZipFile(io.BytesIO(data))
    name = zf.namelist()[0]
    xml = zf.read(name).decode("utf-8")
    from xml.etree import ElementTree as ET
    root = ET.fromstring(xml)
    rows = []
    for it in root.findall("list"):
        rows.append({
            "corp_code": (it.findtext("corp_code") or "").strip(),
            "corp_name": (it.findtext("corp_name") or "").strip(),
            "stock_code": (it.findtext("stock_code") or "").strip(),
            "modify_date": (it.findtext("modify_date") or "").strip(),
        })
    df = pd.DataFrame(rows)
    df.to_csv(fp, index=False)
    return df


def main():
    print("== 1. corpCode.xml ==")
    cc = fetch_corp_codes()
    print("rows:", len(cc), "listed(stock_code non-empty):", (cc["stock_code"] != "").sum())
    listed = cc[cc["stock_code"] != ""].set_index("stock_code")
    for code in ["005930", "000660", "035420", "005380"]:
        print(code, "→", listed["corp_code"].get(code), listed["corp_name"].get(code))

    print("\n== 2. fnlttMultiAcnt (다중회사 주요계정, 최대 100사) ==")
    sample = listed.loc[["005930", "000660", "035420"], "corp_code"].tolist()
    for year in [2013, 2014, 2015, 2016, 2024, 2025]:
        for fs in ["CFS", "OFS"]:
            j, _ = call("fnlttMultiAcnt.json", {"corp_code": ",".join(sample), "bsns_year": str(year),
                                                  "reprt_code": "11011", "fs_div": fs})
            st = j.get("status"); msg = j.get("message")
            n = len(j.get("list", []) or [])
            print(f"year={year} fs={fs} status={st} msg={msg} n={n}")
            if n:
                it = j["list"][0]
                keys = list(it.keys())
                print("   keys:", keys[:14])
                print("   example:", {k: it.get(k) for k in ["corp_name", "bsns_year", "reprt_code", "rcept_no", "account_nm", "thstrm_amount", "frmtrm_amount"] if k in it})
            time.sleep(0.15)

    print("\n== 3. fnlttSinglAcnt (단일회사) ==")
    j, _ = call("fnlttSinglAcnt.json", {"corp_code": sample[0], "bsns_year": "2024", "reprt_code": "11011"})
    print("status", j.get("status"), "n", len(j.get("list", []) or []))
    for it in (j.get("list") or [])[:7]:
        print("  ", it.get("account_nm"), "|", it.get("thstrm_amount"), "|", it.get("rcept_no"))

    print("\n== 4. list.json (공시목록) — pblntf_ty=B 3개월 창 ==")
    t0 = time.time()
    tot = 0
    pg = 1
    while True:
        j, hdrs = call("list.json", {"pblntf_ty": "B", "bgn_de": "20240901", "end_de": "20241130", "page_no": str(pg), "page_count": "100"})
        st = j.get("status")
        items = j.get("list") or []
        if pg == 1:
            print("status", st, "message", j.get("message"), "total_count", j.get("total_count"), "total_page", j.get("total_page"))
            for it in items[:3]:
                print("  ", it.get("corp_name"), "|", it.get("report_nm"), "|", it.get("rcept_dt"), "|", it.get("corp_code"), "|", it.get("stock_code"))
            print("   headers:", hdrs)
        tot += len(items)
        tp = int(j.get("total_page") or 1)
        pg += 1
        if pg > tp or pg > 80:
            break
        time.sleep(0.12)
    print("type B 3개월 items:", tot, "pages:", pg - 1, "elapsed %.1fs" % (time.time() - t0))

    print("\n== 5. list.json — 기업별 정기공시(사업보고서 rcept_dt 확인) ==")
    j, _ = call("list.json", {"corp_code": sample[0], "bgn_de": "20150101", "end_de": "20260101", "pblntf_ty": "A", "page_count": "100"})
    print("status", j.get("status"), "total", j.get("total_count"))
    for it in (j.get("list") or [])[:6]:
        print("  ", it.get("rcept_dt"), it.get("report_nm"), it.get("rcept_no"))

    print("\n== 6. 다중회사 다년도 쿼터 확인: 100사 1회 호출에 걸리는 시간 ==")
    ccodes = listed["corp_code"].head(100).tolist()
    t0 = time.time()
    j, _ = call("fnlttMultiAcnt.json", {"corp_code": ",".join(ccodes), "bsns_year": "2023", "reprt_code": "11011", "fs_div": "CFS"})
    print("status", j.get("status"), "n", len(j.get("list") or []), "elapsed %.2fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
