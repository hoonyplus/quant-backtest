#!/usr/bin/env python3
"""v7 뉴스 피처 — NAVER API HUB 1콜 스모크 테스트(키 없으면 skip).

Muse PR #10 리뷰 P1: "NAVER HUB 엔드포인트·format=json 파라미터는 미검증입니다.
키가 없어 실제 호출이 안 됐으니, 키 발급 후 1콜 스모크 테스트 전에는 '동작한다'고 쓰면 안 됩니다."

환경변수 NAVER_CLIENT_ID / NAVER_CLIENT_SECRET 이 없으면 아무것도 호출하지 않고 종료코드 0으로 끝난다.
키가 있으면:
  1) 뉴스 검색 1콜  (/search/v1/news, 또는 NAVER_LEGACY=1이면 openapi.naver.com/v1/search/news.json)
  2) DataLab 검색어 트렌드 1콜 (/search-trend/v1/search, 또는 legacy /v1/datalab/search)
응답 HTTP 코드와 JSON 최상위 키를 출력하고, 실패하면 종료코드 1.

사용:
  python3 scripts/85_v7_naver_smoke.py
  python3 scripts/85_v7_naver_smoke.py --with-datalab
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HUB_BASE = "https://naverapihub.apigw.ntruss.com"
LEGACY_BASE = "https://openapi.naver.com"
UA = "Mozilla/5.0 (v7-naver-smoke; quant-backtest research)"


def _headers(mode: str):
    cid = os.environ.get("NAVER_CLIENT_ID", "").strip()
    csec = os.environ.get("NAVER_CLIENT_SECRET", "").strip()
    if not cid or not csec:
        return None
    if mode == "legacy":
        return {"X-Naver-Client-Id": cid, "X-Naver-Client-Secret": csec}
    return {"X-NCP-APIGW-API-KEY-ID": cid, "X-NCP-APIGW-API-KEY": csec}


def _get(url, headers):
    req = urllib.request.Request(url, headers={**headers, "User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            body = r.read()
            return r.status, json.loads(body.decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, {"_error_body": e.read()[:300].decode("utf-8", "ignore")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-datalab", action="store_true")
    a = ap.parse_args()
    mode = "legacy" if os.environ.get("NAVER_LEGACY") == "1" else "hub"
    headers = _headers(mode)
    if headers is None:
        print("[naver-smoke] SKIP: NAVER_CLIENT_ID / NAVER_CLIENT_SECRET 이 없음")
        return 0
    base = LEGACY_BASE if mode == "legacy" else HUB_BASE
    ok = True
    news_path = "/v1/search/news.json" if mode == "legacy" else "/search/v1/news"
    news_url = f"{base}{news_path}?query=%EC%82%BC%EC%84%B1%EC%A0%84%EC%9E%90&display=5&start=1&sort=date&format=json"
    status, j = _get(news_url, headers)
    print(f"[naver-smoke] news mode={mode} status={status} keys={list(j)[:8] if isinstance(j, dict) else type(j)}")
    if status != 200 or "items" not in j:
        ok = False
        print(f"[naver-smoke] news FAILED: {str(j)[:300]}")
    else:
        print(f"[naver-smoke] news items={len(j['items'])}")
    if a.with_datalab:
        today = (dt.datetime.now() - dt.timedelta(days=1)).strftime("%Y-%m-%d")
        trend_path = "/v1/datalab/search" if mode == "legacy" else "/search-trend/v1/search"
        body = json.dumps({
            "startDate": today, "endDate": today, "timeUnit": "date",
            "keywordGroups": [{"groupName": "005930", "keywords": ["삼성전자"]},
                              {"groupName": "__KOSPI__", "keywords": ["코스피"]}],
        }).encode("utf-8")
        req = urllib.request.Request(f"{base}{trend_path}", data=body,
                                     headers={**headers, "Content-Type": "application/json", "User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                status, j = r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            status, j = e.code, {"_error_body": e.read()[:300].decode("utf-8", "ignore")}
        print(f"[naver-smoke] datalab status={status} keys={list(j)[:8] if isinstance(j, dict) else type(j)}")
        if status != 200 or "results" not in j:
            ok = False
            print(f"[naver-smoke] datalab FAILED: {str(j)[:300]}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
