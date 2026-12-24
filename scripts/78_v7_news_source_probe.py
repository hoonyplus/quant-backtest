#!/usr/bin/env python3
"""v7 뉴스 피처 — 데이터 소스 접근성 프로브 (2026-12-24 실행).

목적: 뉴스 피처 후보 소스가 "지금 이 환경에서 실제로" 쓸 수 있는지 확인한다.
추측 대신 호출 결과(HTTP 상태·응답 요지·파일 크기)만 기록한다.

항목
  1) GDELT DOC 2.0 API — 키 없이 호출. 2017~ 이력 창과 최근 창, 여러 mode.
     (GDELT는 2026년 Spanner 이전 중이라 legacy 검색 API가 과부하 상태라고 공지)
  2) GDELT 원본 GKG 파일(15분 단위 zip) — 존재 여부와 크기(HEAD), 대표 날짜.
  3) Google News RSS — 대표 KOSPI 종목의 최근 7일 기사 수(영문/국문).
  4) Alpha Vantage NEWS_SENTIMENT — demo 키로 AAPL/한국 티커 응답 확인.
  5) Naver 뉴스 검색 API(NAVER API HUB) — 키 없이 호출 시 응답(인증 필요 확인).

출력: results/v7_news_probe.csv (source, probe, target, http, bytes, note, ts_kst)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

UA = "Mozilla/5.0 (v7-news-probe; quant-backtest research)"
KST = dt.timezone(dt.timedelta(hours=9))


def _now() -> str:
    return dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S")


def http_get(url: str, timeout: int = 30, headers: dict | None = None):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            return r.status, body, time.time() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:800], time.time() - t0
    except Exception as e:  # noqa: BLE001
        return -1, str(e).encode(), time.time() - t0


def head(url: str, timeout: int = 20):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, int(r.headers.get("Content-Length") or 0), ""
    except urllib.error.HTTPError as e:
        return e.code, 0, f"HTTPError {e.code}"
    except Exception as e:  # noqa: BLE001
        return -1, 0, str(e)[:120]


def probe_gdelt_doc(rows: list, attempts: int, interval: float):
    base = "https://api.gdeltproject.org/api/v2/doc/doc"
    cases = [
        ("timelinevol", '"Samsung Electronics"', "20170101000000", "20170110000000"),
        ("timelinevolraw", '"Samsung Electronics"', "20240101000000", "20240131000000"),
        ("timelinevolraw", '"Hyundai Motor"', "20250101000000", "20250630000000"),
        ("timelinevol", '"Samsung Electronics"', None, None),  # timespan=1y
        ("artlist", "Samsung", None, None),                    # timespan=3d, maxrecords=5
    ]
    for mode, query, sdt, edt in cases:
        params = {"query": query, "mode": mode, "format": "json"}
        if sdt:
            params.update({"startdatetime": sdt, "enddatetime": edt})
        elif mode == "artlist":
            params.update({"timespan": "3d", "maxrecords": 5})
        else:
            params.update({"timespan": "1y"})
        url = base + "?" + urllib.parse.urlencode(params)
        statuses = []
        note = ""
        bytes_ = 0
        for i in range(attempts):
            st, body, secs = http_get(url, timeout=35)
            statuses.append(st)
            bytes_ = len(body)
            if st == 200 and body[:1] in (b"{", b"["):
                note = f"ok in {i+1}/{attempts}; first={body[:160].decode('utf-8','ignore').replace(chr(10),' ')}"
                break
            note = f"last={body[:150].decode('utf-8','ignore').replace(chr(10),' ')} (~{secs:.1f}s)"
            if i + 1 < attempts:
                time.sleep(interval)
        rows.append(
            {
                "source": "GDELT DOC 2.0",
                "probe": f"mode={mode} window={sdt or 'timespan'}-{edt or ('3d' if mode=='artlist' else '1y')} q={query}",
                "target": url,
                "http": "/".join(map(str, statuses)),
                "bytes": bytes_,
                "note": note,
                "ts_kst": _now(),
            }
        )
        time.sleep(max(interval, 5.5))


def probe_gdelt_raw(rows: list):
    files = [
        "gdeltv2/20150219000000.gkg.csv.zip",
        "gdeltv2/20150219000000.translation.gkg.csv.zip",
        "gdeltv2/20160102000000.gkg.csv.zip",
        "gdeltv2/20170102000000.translation.gkg.csv.zip",
        "gdeltv2/20240102000000.gkg.csv.zip",
        "gdeltv2/20240102120000.translation.gkg.csv.zip",
        "gdeltv2/20261223120000.gkg.csv.zip",
        "gkg/20150102.gkg.csv.zip",
        "gkg/20160102.gkg.csv.zip",
    ]
    for f in files:
        url = "https://data.gdeltproject.org/" + f
        st, size, note = head(url)
        rows.append(
            {
                "source": "GDELT raw GKG (HEAD)",
                "probe": f,
                "target": url,
                "http": st,
                "bytes": size,
                "note": note,
                "ts_kst": _now(),
            }
        )


def probe_google_news_rss(rows: list):
    qs = [
        "Samsung Electronics", "SK Hynix", "Hyundai Motor", "Kia",
        "LG Energy Solution", "Naver", "Kakao", "POSCO Holdings",
        "Celltrion", "Samsung Biologics",
    ]
    for q in qs:
        for lang, hl, gl, ceid in (("EN", "en-US", "US", "US:en"), ("KR", "ko", "KR", "KR:ko")):
            url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
                {"q": f'"{q}" when:7d', "hl": hl, "gl": gl, "ceid": ceid}
            )
            st, body, _ = http_get(url, timeout=25)
            n = len(re.findall(rb"<item>", body)) if st == 200 else -1
            rows.append(
                {
                    "source": "Google News RSS (7d)",
                    "probe": f"{q} [{lang}]",
                    "target": url,
                    "http": st,
                    "bytes": len(body),
                    "note": f"items={n} (RSS 상한 약 100)",
                    "ts_kst": _now(),
                }
            )
            time.sleep(0.8)


def probe_alpha_vantage(rows: list):
    for tick in ("AAPL", "005930.KS"):
        url = f"https://www.alphavantage.co/query?function=NEWS_SENTIMENT&tickers={tick}&apikey=demo"
        st, body, _ = http_get(url, timeout=30)
        note = body[:180].decode("utf-8", "ignore").replace("\n", " ")
        rows.append(
            {
                "source": "Alpha Vantage NEWS_SENTIMENT (demo key)",
                "probe": f"tickers={tick}",
                "target": url,
                "http": st,
                "bytes": len(body),
                "note": note,
                "ts_kst": _now(),
            }
        )


def probe_naver(rows: list):
    url = "https://openapi.naver.com/v1/search/news.json?query=%EC%82%BC%EC%84%B1%EC%A0%84%EC%9E%90&display=1"
    st, body, _ = http_get(url, timeout=20)
    rows.append(
        {
            "source": "Naver 뉴스 검색 (legacy host, no key)",
            "probe": "query=삼성전자",
            "target": url,
            "http": st,
            "bytes": len(body),
            "note": body[:150].decode("utf-8", "ignore").replace("\n", " "),
            "ts_kst": _now(),
        }
    )
    url2 = "https://naverapihub.apigw.ntruss.com/search/v1/news?query=%EC%82%BC%EC%84%B1%EC%A0%84%EC%9E%90&display=1"
    st, body, _ = http_get(url2, timeout=20)
    rows.append(
        {
            "source": "Naver API HUB 뉴스 검색 (no key)",
            "probe": "query=삼성전자",
            "target": url2,
            "http": st,
            "bytes": len(body),
            "note": body[:150].decode("utf-8", "ignore").replace("\n", " "),
            "ts_kst": _now(),
        }
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/v7_news_probe.csv")
    ap.add_argument("--gdelt-attempts", type=int, default=3)
    ap.add_argument("--gdelt-interval", type=float, default=8.0)
    ap.add_argument("--skip", default="", help="comma list: gdelt_doc,gdelt_raw,google,av,naver")
    a = ap.parse_args()
    skip = set(x.strip() for x in a.skip.split(",") if x.strip())
    rows: list[dict] = []
    if "gdelt_doc" not in skip:
        probe_gdelt_doc(rows, a.gdelt_attempts, a.gdelt_interval)
    if "gdelt_raw" not in skip:
        probe_gdelt_raw(rows)
    if "google" not in skip:
        probe_google_news_rss(rows)
    if "av" not in skip:
        probe_alpha_vantage(rows)
    if "naver" not in skip:
        probe_naver(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["source", "probe", "target", "http", "bytes", "note", "ts_kst"])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['source']:35s} | {r['probe'][:70]:70s} | http={r['http']} | {r['bytes']} | {r['note'][:90]}")


if __name__ == "__main__":
    main()
