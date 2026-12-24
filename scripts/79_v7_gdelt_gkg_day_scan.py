#!/usr/bin/env python3
"""v7 뉴스 피처 — GDELT GKG 하루치 스캔 표본 (free, no key).

GDELT 2.0 GKG 15분 파일(영문: YYYYMMDDHHMMSS.gkg.csv.zip, 번역판:
YYYYMMDDHHMMSS.translation.gkg.csv.zip)을 하루치(96개) 내려받아, 정규식으로
한국 종목명 언급 기사 수를 센다. 원본 파일은 cache/news/gkg/{day}/ 에 캐시.
DOC API가 429로 막힌 상황에서 "GDELT 원본 파일이 실제로 어떤 커버리지를 주는지"
확인하기 위한 소규모 표본이다(하루치 영문 약 300MB + 번역판 약 1.1GB).

주의: 정규식 기반 단순 언급 카운트다(기사 단위 distinct; 한 기사에서 한 번 이상).
GKG 원본의 TRANS/번역 여부는 translation 파일 자체로 구분된다.

사용:
  python3 scripts/79_v7_gdelt_gkg_day_scan.py --day 20240102 --kind both \
      --out results/v7_news_gdelt_gkg_day_sample_2024-01-02.csv
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import re
import sys
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

UA = "Mozilla/5.0 (v7-gkg-scan; quant-backtest research)"

# 대표 종목(종목명 + 대조군). 전체 824종목 확장 시 종목명→별칭 사전을 데이터에서 만든다.
KEYWORDS = {
    "Samsung Electronics": r"Samsung\s+Electronics",
    "Samsung": r"\bSamsung\b",
    "SK Hynix": r"\bSK\s+Hynix\b|\bHynix\b",
    "Hyundai Motor": r"Hyundai\s+Motor",
    "Hyundai": r"\bHyundai\b",
    "Kia": r"\bKia\b",
    "LG Energy Solution": r"LG\s+Energy\s+Solution",
    "Naver": r"\bNaver\b",
    "Kakao": r"\bKakao\b",
    "POSCO": r"\bPOSCO\b",
    "Celltrion": r"\bCelltrion\b",
    "Samsung Biologics": r"Samsung\s+Biologics",
    "Apple": r"\bApple\b",
    "Nvidia": r"\bNvidia\b|\bNVIDIA\b",
}
COMP = {k: re.compile(v, re.I) for k, v in KEYWORDS.items()}


def fetch(day: str, ts: str, kind: str, cache_dir: str) -> str | None:
    suffix = ".translation.gkg.csv.zip" if kind == "translation" else ".gkg.csv.zip"
    url = f"https://data.gdeltproject.org/gdeltv2/{ts}{suffix}"
    d = os.path.join(cache_dir, kind, day)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{ts}{suffix}")
    if not (os.path.exists(p) and os.path.getsize(p) > 1000):
        for _ in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=90) as r, open(p + ".part", "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                os.replace(p + ".part", p)
                break
            except Exception:  # noqa: BLE001
                try:
                    os.remove(p + ".part")
                except OSError:
                    pass
    if not (os.path.exists(p) and os.path.getsize(p) > 1000):
        return None
    return p


def process(day: str, ts: str, kind: str, cache_dir: str):
    p = fetch(day, ts, kind, cache_dir)
    if p is None:
        return ts, None, 0, 0
    hits = Counter()
    total = 0
    ko = 0
    try:
        z = zipfile.ZipFile(p)
        with z.open(z.namelist()[0]) as f:
            first = True
            for raw in f:
                if first:
                    first = False
                    continue
                ln = raw.decode("utf-8", "ignore")
                cols = ln.split("\t")
                if len(cols) < 10:
                    continue
                total += 1
                # TranslationInfo 컬럼(27번째)에 srclc:kor 가 있으면 한국어 원문 기사
                if len(cols) > 25 and "srclc:kor" in cols[25]:
                    ko += 1
                for k, pat in COMP.items():
                    if pat.search(ln):
                        hits[k] += 1
    except Exception:  # noqa: BLE001
        return ts, None, 0, 0
    return ts, hits, ko, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True, help="YYYYMMDD")
    ap.add_argument("--kind", default="both", choices=["gkg", "translation", "both"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="cache/news/gkg")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    kinds = ["gkg", "translation"] if a.kind == "both" else [a.kind]
    tss = [f"{a.day}{h:02d}{m:02d}00" for h in range(24) for m in (0, 15, 30, 45)]
    rows = []
    for kind in kinds:
        agg = Counter()
        total = ko = ok = 0
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for res in ex.map(lambda ts: process(a.day, ts, kind, a.cache), tss):
                ts, hits, k, t = res
                if hits is not None:
                    ok += 1
                    agg.update(hits)
                    total += t
                    ko += k
        print(f"day={a.day} kind={kind} files_ok={ok}/96 total_rows={total} korean_source_rows={ko}")
        for kw in KEYWORDS:
            print(f"  {kw:20s} {agg[kw]:6d} ({agg[kw] / max(total, 1) * 100:.3f}%)")
            rows.append(
                {
                    "day": a.day,
                    "kind": kind,
                    "keyword": kw,
                    "articles_mentioning": agg[kw],
                    "total_gkg_rows": total,
                    "korean_source_rows": ko,
                    "files_ok": ok,
                }
            )
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["day", "kind", "keyword", "articles_mentioning", "total_gkg_rows", "korean_source_rows", "files_ok"],
        )
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
