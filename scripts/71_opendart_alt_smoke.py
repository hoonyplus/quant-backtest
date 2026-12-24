"""v6 축 A 스모크 테스트 — OpenDART 대체 엔드포인트가 2015~2022 금융업 재무를 주는지 확인.

v5에서 fnlttMultiAcnt(다중회사 주요계정)는 금융업(은행·보험·증권·카드 등)의 2023 사업보고서 전까지
데이터를 주지 않았다(013). 여기서는 단일회사 엔드포인트를 소수 금융 종목·연도로 호출해 확인한다.
- fnlttSinglAcntAll.json (단일회사 전체 재무제표, fs_div=CFS/OFS)
- fnlttSinglAcnt.json (단일회사 주요계정, fs_div=CFS/OFS)
- fnlttXbrl.xml (재무제표 원본 XBRL; KB금융 2020 사업보고서 1건)
- (대조) 비금융 삼성전자 2020 — 000 정상 확인
- 2023 사업보고서(API 개방 시점) — 000 정상 확인(양성 대조)

보안: OPENDART_API_KEY는 환경변수에서만 읽고, 값·URL을 출력·저장하지 않는다.
산출: results/v6_opendart_alt_smoke.csv, results/v6_opendart_alt_smoke.json, data/opendart/alt_calls.jsonl
"""
import json
import os
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError, URLError

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OD = ROOT / "data" / "opendart"
RES = ROOT / "results"
BASE = "https://opendart.fss.or.kr/api/"
LOG = OD / "alt_calls.jsonl"

TEST_CODES = ["105560", "055550", "000810", "024110", "006800", "029780"]  # KB금융·신한지주·삼성화재·기업은행·미래에셋증권·삼성카드
TEST_YEARS = [2015, 2020, 2022, 2023]
TEST_REPORTS = ["11011"]
KEY_ACCOUNTS = ["자산총계", "부채총계", "자본총계", "당기순이익", "당기순이익(손실)", "분기순이익", "분기순이익(손실)",
                "매출액", "영업수익", "수익(매출액)", "영업이익", "영업이익(손실)", "자본금", "이익잉여금"]


def get_key():
    k = os.environ.get("OPENDART_API_KEY", "").strip()
    if not k:
        raise SystemExit("OPENDART_API_KEY environment variable is missing")
    return k


def call(endpoint, params, log, tries=3, timeout=25):
    q = dict(params)
    q["crtfc_key"] = get_key()
    url = BASE + endpoint + "?" + urlencode(q)
    for att in range(tries):
        try:
            with urlopen(url, timeout=timeout) as r:
                raw = r.read()
            txt = raw.decode("utf-8", errors="replace")
            try:
                j = json.loads(txt)
            except Exception:
                # XML 응답(fnlttXbrl.xml 등): <status>·<message> 추출
                import re
                ms = re.search(r"<status>([^<]*)</status>", txt)
                mm = re.search(r"<message>([^<]*)</message>", txt)
                j = {"status": (ms.group(1) if ms else "nonjson"),
                     "message": (mm.group(1) if mm else "non-json"), "list": []}
                log.append({"endpoint": endpoint, "params": dict(params), "status": j["status"], "n": 0})
                return j
            log.append({"endpoint": endpoint, "params": dict(params), "status": j.get("status"),
                        "message": j.get("message"), "n": len(j.get("list") or [])})
            return j
        except HTTPError as e:
            log.append({"endpoint": endpoint, "params": dict(params), "http_error": int(e.code)})
            time.sleep(1 + att)
        except (URLError, TimeoutError) as e:
            log.append({"endpoint": endpoint, "params": dict(params), "net_error": type(e).__name__})
            time.sleep(1 + att)
    return {"status": "ERR", "message": "request failed", "list": []}


def summarize(j):
    items = j.get("list") or []
    names = [str(it.get("account_nm") or "").strip() for it in items]
    return {"status": j.get("status"), "message": j.get("message"), "n_rows": len(items),
            "n_unique_accounts": len(set(names)), "sj_div": sorted(set(str(it.get("sj_div") or "") for it in items)),
            "key_accounts": sorted(set(n for n in names if n in KEY_ACCOUNTS)),
            "rcept_no_sample": (items[0].get("rcept_no") if items else None)}


def main():
    cc = pd.read_csv(OD / "corp_codes.csv", dtype=str, keep_default_na=False)
    mp = dict(zip(cc["stock_code"], cc["corp_code"]))
    nm = dict(zip(cc["stock_code"], cc["corp_name"]))
    log, results = [], []
    t0 = time.time()

    def run(code, year, rep, ep, fs):
        j = call(ep, {"corp_code": mp[code], "bsns_year": str(year), "reprt_code": rep, "fs_div": fs}, log)
        s = summarize(j)
        s.update({"code": code, "name": nm.get(code, ""), "corp_code": mp[code], "year": year,
                  "reprt_code": rep, "endpoint": ep, "fs_div": fs})
        results.append(s)

    for code in TEST_CODES:
        for year in TEST_YEARS:
            for rep in TEST_REPORTS:
                for ep in ["fnlttSinglAcntAll.json", "fnlttSinglAcnt.json"]:
                    for fs in ["CFS", "OFS"]:
                        run(code, year, rep, ep, fs)
    # 양성 대조: 비금융 2020
    for ep in ["fnlttSinglAcntAll.json", "fnlttSinglAcnt.json"]:
        run("005930", 2020, "11011", ep, "CFS")
    # 분기보고서(1Q)도 같은 양상인지 2개사 확인
    for code in ["105560", "000810"]:
        run(code, 2020, "11013", "fnlttSinglAcntAll.json", "CFS")

    df = pd.DataFrame(results)
    df.to_csv(RES / "v6_opendart_alt_smoke.csv", index=False)

    # fnlttXbrl 프로브: KB금융 2020 사업보고서 원문 XBRL 존재 여부
    xbrl = {}
    j = call("list.json", {"corp_code": mp["105560"], "bgn_de": "20200101", "end_de": "20210630",
                           "pblntf_detail_ty": "A001", "page_count": "5"}, log)
    lst = j.get("list") or []
    if lst:
        rcp = lst[0].get("rcept_no")
        xj = call("fnlttXbrl.xml", {"rcept_no": rcp}, log)
        xbrl = {"rcept_no": rcp, "report_nm": lst[0].get("report_nm"), "rcept_dt": lst[0].get("rcept_dt"),
                "status": xj.get("status"), "message": xj.get("message")}

    ok = df[df["status"] == "000"]
    fin_ok_by_year = df[(df["status"] == "000") & (df["code"] != "005930")].groupby("year")["code"].nunique().to_dict()
    out = {
        "n_calls": len(log),
        "test_codes": TEST_CODES, "test_years": TEST_YEARS, "test_reports": TEST_REPORTS,
        "status_counts_all": df["status"].fillna("NA").astype(str).value_counts().to_dict(),
        "status_counts_financial_only": df[df["code"] != "005930"]["status"].fillna("NA").astype(str).value_counts().to_dict(),
        "financial_codes_with_000_by_year": {str(k): int(v) for k, v in fin_ok_by_year.items()},
        "nonfinancial_control_005930_2020": df[(df["code"] == "005930")][
            ["code", "year", "endpoint", "fs_div", "status", "n_rows", "key_accounts"]].to_dict("records"),
        "financial_2023_sample": df[(df["year"] == 2023) & (df["endpoint"] == "fnlttSinglAcntAll.json") &
                                    (df["fs_div"] == "CFS")][
            ["code", "name", "status", "n_rows", "sj_div", "key_accounts", "rcept_no_sample"]].to_dict("records"),
        "fin_1q_2020": df[(df["reprt_code"] == "11013")][["code", "year", "endpoint", "status"]].to_dict("records"),
        "xbrl_probe_105560_2020": xbrl,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (RES / "v6_opendart_alt_smoke.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    with open(LOG, "a") as f:
        for r in log:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("financial_2023_sample", "nonfinancial_control_005930_2020", "fin_1q_2020")},
                     ensure_ascii=False, indent=1, default=str))
    print("\n2023 sample:")
    print(pd.DataFrame(out["financial_2023_sample"]).to_string(index=False))
    # 2015/2020/2022 금융 상태 요약
    print("\nfinancial status by year/endpoint:")
    print(df[df["code"] != "005930"].groupby(["year", "endpoint", "fs_div"])["status"]
          .agg(lambda s: ",".join(sorted(set(s.astype(str))))).reset_index().to_string(index=False))


if __name__ == "__main__":
    main()
