#!/usr/bin/env python3
"""v7 뉴스 피처 — 라이브(상시) 뉴스 수집 스크립트 (하루 1회 실행 가정, 멱등·재개 가능).

수집 소스 (전부 무료; GDELT·Google News RSS는 키 없이 동작)
  1) GDELT 2.0 GKG (영문 + 번역판) 증분: 마지막 처리 시각 이후 15분 파일만 받아
     KOSPI 유니버스 824종목 언급 행과 종목×일 카운트를 data/news_live/ 에 누적.
  2) Google News RSS: 유니버스 상위 N종목(기본 200)의 국문·영문 검색 결과(최근 1일).
  3) Naver 뉴스 검색 API (NAVER API HUB): 종목명으로 최근 기사 검색.
     환경변수 NAVER_CLIENT_ID / NAVER_CLIENT_SECRET 필요(없으면 자동 건너뜀).
  4) (선택) Naver DataLab 검색어 트렌드 API: 종목명 검색량 지수(기준 키워드 병기).
     같은 키를 쓰며 --with-datalab 을 줄 때만 호출.

환경변수 (NAVER API HUB, 2026-07-31 이후 신규 발급 규격)
  NAVER_CLIENT_ID      = Client ID     → 헤더 X-NCP-APIGW-API-KEY-ID
  NAVER_CLIENT_SECRET  = Client Secret → 헤더 X-NCP-APIGW-API-KEY
  (구 개발자센터 키를 쓸 경우 NAVER_LEGACY=1: openapi.naver.com + X-Naver-Client-Id/Secret)

한도·주의 (2026-12 문서 기준)
  - Naver 뉴스 검색: 검색 API 합산 하루 25,000회, display 최대 100, start 최대 1000.
    *날짜 필터가 없어* 과거 백필 불가 · 오늘 이후 수집 전용.
  - Naver 검색어 트렌드: 월 50,000회(한시적 무료). 2016-01-01부터 조회 가능하나
    응답 ratio는 같은 요청 안에서 최댓값=100인 상댓값 → 기준 키워드(코스피)를 항상 함께 요청.
  - GDELT GKG: 15분 파일, 파일 공개까지 수 분 지연 → 20분 전까지의 파일만 처리.
  - Google News RSS: 공식 한도 없음(비공식), 쿼리당 최대 100건 → 상한 도달 시 과소집계.

사용 예 (권장 주기: 매일 08:10 KST 1회, 필요 시 20:10 KST 추가)
  python3 scripts/82_v7_news_live_collect.py
  python3 scripts/82_v7_news_live_collect.py --no-datalab --rss-max-stocks 150
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.util
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE = os.path.join(ROOT, "data", "news_live")           # 수집 산출물 (gitignore)
CACHE = os.path.join(ROOT, "cache", "news")
UA = "Mozilla/5.0 (v7-news-live; quant-backtest research)"
KST = dt.timezone(dt.timedelta(hours=9))
UTC = dt.timezone.utc

NAVER_HUB_BASE = "https://naverapihub.apigw.ntruss.com"
NAVER_LEGACY_BASE = "https://openapi.naver.com"


def load_backfill_module():
    p = os.path.join(ROOT, "scripts", "80_v7_gdelt_gkg_backfill.py")
    spec = importlib.util.spec_from_file_location("v7_backfill", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def now_kst():
    return dt.datetime.now(KST)


def ensure_dirs():
    for sub in ("mentions", "counts", "rss", "naver", "datalab", "state"):
        os.makedirs(os.path.join(LIVE, sub), exist_ok=True)


def append_parquet(path: str, table: pa.Table, keys: list[str]):
    """같은 날 파일이 있으면 합쳐서(중복 제거) 저장."""
    if os.path.exists(path):
        old = pq.read_table(path)
        table = pa.concat_tables([old, table])
    if keys:
        import pyarrow.compute as pc
        # 중복 제거(마지막 값 우선이 아니라 첫 값 유지)
        seen = set()
        mask = []
        cols = [table[c].to_pylist() for c in keys]
        for i in range(table.num_rows):
            k = tuple(col[i] for col in cols)
            if k in seen:
                mask.append(False)
            else:
                seen.add(k)
                mask.append(True)
        table = table.filter(pa.array(mask, type=pa.bool_()))
    pq.write_table(table, path, compression="zstd")


# ---------------------------------------------------------------- GDELT
def collect_gdelt(args, log):
    bf = load_backfill_module()
    os.makedirs(os.path.join(CACHE, "backfill"), exist_ok=True)
    am_path = os.path.join(CACHE, "backfill", "alias_map.json")
    if not os.path.exists(am_path):
        bf.build_names()
    alias_map = json.load(open(am_path, encoding="utf-8"))
    matcher = bf.Matcher(alias_map)
    by_day = bf.load_master_lists()
    state_p = os.path.join(LIVE, "state", "gdelt_state.json")
    state = json.load(open(state_p)) if os.path.exists(state_p) else {}
    last_ts = state.get("last_ts", "")
    now_utc = dt.datetime.now(UTC).replace(tzinfo=None)
    cutoff = (now_utc - dt.timedelta(minutes=args.gdelt_lag_min)).strftime("%Y%m%d%H%M%S")
    if not last_ts:
        last_ts = (now_utc - dt.timedelta(hours=args.gdelt_hours)).strftime("%Y%m%d%H%M%S")
    files = []
    for day, lst in by_day.items():
        for ts, kind in lst:
            if last_ts < ts <= cutoff:
                files.append((day, ts, kind))
    files.sort()
    log(f"[gdelt] window {last_ts} .. {cutoff} files={len(files)}")
    if not files:
        return {"gdelt_files": 0, "gdelt_mentions": 0}
    krpat = os.path.join(CACHE, "backfill", "kr_alias.txt")
    enpat = os.path.join(CACHE, "backfill", "en_alias.txt")
    tmp = os.path.join(CACHE, "tmp_live")
    os.makedirs(tmp, exist_ok=True)
    by_d: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for day, ts, kind in files:
        by_d[day].append((ts, kind))
    n_files = 0
    n_rows = 0
    max_ts_done = last_ts
    for day, lst in sorted(by_d.items()):
        paths = []
        with ThreadPoolExecutor(max_workers=args.dl_workers) as ex:
            futs = [ex.submit(bf.download_one, ts, kind, tmp) for ts, kind in lst]
            for fu in futs:
                p, size, err = fu.result()
                if err or size == 0:
                    log(f"[gdelt] download error for a file in {day}: {err}")
                else:
                    paths.append((p, "tr" if ".tr." in p else "en"))
        rows = []
        counts = defaultdict(int)
        for p, kind in paths:
            rr, cs, total, ko, err = bf.parse_file(p, kind, matcher, krpat, enpat)
            if err:
                log(f"[gdelt] parse error {os.path.basename(p)}: {err}")
                continue
            rows.extend(rr)
            for c in cs:
                counts[c] += 1
            n_files += 1
            # 성공한 파일만 반영하도록 ts는 여기서 갱신하지 않고, 아래에서 day 단위로 갱신
            try:
                os.remove(p)
            except OSError:
                pass
        if rows:
            tab = pa.table({
                "ts": pa.array([r[0] for r in rows], pa.string()),
                "kind": pa.array([r[1] for r in rows], pa.string()),
                "lang": pa.array([r[2] for r in rows], pa.string()),
                "code": pa.array([r[3] for r in rows], pa.string()),
                "source": pa.array([r[4] for r in rows], pa.string()),
                "url": pa.array([r[5] for r in rows], pa.string()),
                "tone": pa.array([r[6] for r in rows], pa.float64()),
                "themes": pa.array([r[7] for r in rows], pa.string()),
                "title": pa.array([r[8] for r in rows], pa.string()),
            })
            append_parquet(os.path.join(LIVE, "mentions", f"{day}.parquet"), tab, ["ts", "kind", "code", "url"])
            n_rows += len(rows)
        if counts:
            ctab = pa.table({"code": pa.array(list(counts.keys()), pa.string()),
                             "n_articles": pa.array(list(counts.values()), pa.int32())})
            append_parquet(os.path.join(LIVE, "counts", f"{day}.parquet"), ctab, [])
        max_ts_done = max(max_ts_done, max(ts for ts, _ in lst))
        state["last_ts"] = max_ts_done
        state["updated"] = now_kst().isoformat(timespec="seconds")
        json.dump(state, open(state_p, "w"))
    log(f"[gdelt] files={n_files} mention_rows={n_rows} last_ts={max_ts_done}")
    return {"gdelt_files": n_files, "gdelt_mentions": n_rows, "gdelt_last_ts": max_ts_done}


# ---------------------------------------------------------------- Google News RSS
def fetch_rss(query: str, hl: str, gl: str, ceid: str, when: str = "1d"):
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": f"{query} {when}", "hl": hl, "gl": gl, "ceid": ceid}
    )
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=25) as r:
        data = r.read()
    root = ET.fromstring(data)
    out = []
    for item in root.iter("item"):
        out.append({
            "title": (item.findtext("title") or "").strip(),
            "link": (item.findtext("link") or "").strip(),
            "pubDate": (item.findtext("pubDate") or "").strip(),
            "source": (item.findtext("source") or "").strip(),
        })
    return out


def collect_rss(args, log):
    am_path = os.path.join(CACHE, "backfill", "alias_map.json")
    alias_map = json.load(open(am_path, encoding="utf-8")) if os.path.exists(am_path) else {}
    uni = []
    with open(os.path.join(ROOT, "data", "universe_kospi_common.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            uni.append((r["code"], r["name"], float(r["marketValue_100m_krw"] or 0)))
    uni.sort(key=lambda x: -x[2])
    if args.rss_max_stocks > 0:
        uni = uni[: args.rss_max_stocks]
    tasks = []
    for code, name, _ in uni:
        tasks.append((code, name, "ko"))
        en = alias_map.get(code, {}).get("en") or []
        if en:
            tasks.append((code, en[0], "en"))
    log(f"[rss] stocks={len(uni)} queries={len(tasks)}")
    rows = []
    errs = 0
    for code, q, lang in tasks:
        for attempt in range(3):
            try:
                if lang == "ko":
                    items = fetch_rss(f'"{q}"', "ko", "KR", "KR:ko", when="1d")
                else:
                    items = fetch_rss(f'"{q}"', "en-US", "US", "US:en", when="1d")
                for it in items:
                    rows.append((code, q, lang, it["title"], it["link"], it["pubDate"], it["source"]))
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < 2:
                    time.sleep(3.0 * (attempt + 1))
                    continue
                errs += 1
                log(f"[rss] error {code} {q}: {e}")
                break
            except Exception as e:  # noqa: BLE001
                errs += 1
                log(f"[rss] error {code} {q}: {e}")
                break
        time.sleep(args.rss_sleep)
    day = args.date
    if rows:
        tab = pa.table({
            "code": pa.array([r[0] for r in rows], pa.string()),
            "query": pa.array([r[1] for r in rows], pa.string()),
            "lang": pa.array([r[2] for r in rows], pa.string()),
            "title": pa.array([r[3] for r in rows], pa.string()),
            "link": pa.array([r[4] for r in rows], pa.string()),
            "pubDate": pa.array([r[5] for r in rows], pa.string()),
            "source": pa.array([r[6] for r in rows], pa.string()),
        })
        append_parquet(os.path.join(LIVE, "rss", f"{day}.parquet"), tab, ["code", "link"])
    log(f"[rss] rows={len(rows)} errors={errs}")
    return {"rss_rows": len(rows), "rss_errors": errs}


# ---------------------------------------------------------------- Naver
def naver_headers(mode: str):
    cid = os.environ.get("NAVER_CLIENT_ID", "").strip()
    csec = os.environ.get("NAVER_CLIENT_SECRET", "").strip()
    if not cid or not csec:
        return None, None
    if mode == "legacy":
        return {"X-Naver-Client-Id": cid, "X-Naver-Client-Secret": csec}, NAVER_LEGACY_BASE
    return {"X-NCP-APIGW-API-KEY-ID": cid, "X-NCP-APIGW-API-KEY": csec}, NAVER_HUB_BASE


def collect_naver(args, log):
    mode = "legacy" if os.environ.get("NAVER_LEGACY") == "1" else "hub"
    headers, base = naver_headers(mode)
    if headers is None:
        log("[naver] NAVER_CLIENT_ID / NAVER_CLIENT_SECRET 이 없어 건너뜀")
        return {"naver_status": "skipped_no_env", "naver_rows": 0}
    path = "/v1/search/news.json" if mode == "legacy" else "/search/v1/news"
    with open(os.path.join(ROOT, "data", "universe_kospi_common.csv"), encoding="utf-8-sig") as f:
        uni = [(r["code"], r["name"]) for r in csv.DictReader(f)]
    if args.naver_max_stocks > 0:
        uni = uni[: args.naver_max_stocks]
    log(f"[naver] mode={mode} stocks={len(uni)} pages={args.naver_pages}")
    rows = []
    errors = 0
    calls = 0
    for code, name in uni:
        for page in range(args.naver_pages):
            start = 1 + page * 100
            q = urllib.parse.urlencode({"query": name, "display": 100, "start": start,
                                        "sort": "date", "format": "json"})
            url = f"{base}{path}?{q}"
            for attempt in range(2):
                try:
                    req = urllib.request.Request(url, headers={**headers, "User-Agent": UA})
                    with urllib.request.urlopen(req, timeout=20) as r:
                        j = json.loads(r.read().decode("utf-8"))
                    calls += 1
                    break
                except urllib.error.HTTPError as e:
                    calls += 1
                    if e.code == 429 and attempt == 0:
                        time.sleep(5.0)
                        continue
                    errors += 1
                    j = None
                    log(f"[naver] http {e.code} for {code} {name}")
                    break
                except Exception as e:  # noqa: BLE001
                    errors += 1
                    j = None
                    log(f"[naver] error {code} {name}: {e}")
                    break
            if not j:
                break
            items = j.get("items", [])
            for it in items:
                rows.append((code, name, it.get("title", ""), it.get("originallink", ""),
                             it.get("link", ""), it.get("description", ""), it.get("pubDate", "")))
            if len(items) < 100:
                break
            time.sleep(0.05)
        if calls % 200 == 0:
            log(f"[naver] progress calls={calls} rows={len(rows)}")
    day = args.date
    if rows:
        tab = pa.table({
            "code": pa.array([r[0] for r in rows], pa.string()),
            "query": pa.array([r[1] for r in rows], pa.string()),
            "title": pa.array([r[2] for r in rows], pa.string()),
            "originallink": pa.array([r[3] for r in rows], pa.string()),
            "link": pa.array([r[4] for r in rows], pa.string()),
            "description": pa.array([r[5] for r in rows], pa.string()),
            "pubDate": pa.array([r[6] for r in rows], pa.string()),
        })
        append_parquet(os.path.join(LIVE, "naver", f"{day}.parquet"), tab, ["code", "link"])
    log(f"[naver] calls={calls} rows={len(rows)} errors={errors}")
    return {"naver_rows": len(rows), "naver_calls": calls, "naver_errors": errors, "naver_status": "ok"}


def collect_datalab(args, log):
    mode = "legacy" if os.environ.get("NAVER_LEGACY") == "1" else "hub"
    headers, base = naver_headers(mode)
    if headers is None:
        log("[datalab] 키가 없어 건너뜀")
        return {"datalab_status": "skipped_no_env", "datalab_rows": 0}
    with open(os.path.join(ROOT, "data", "universe_kospi_common.csv"), encoding="utf-8-sig") as f:
        uni = [(r["code"], r["name"]) for r in csv.DictReader(f)]
    if args.naver_max_stocks > 0:
        uni = uni[: args.naver_max_stocks]
    url = (base + "/v1/datalab/search") if mode == "legacy" else (base + "/search-trend/v1/search")
    day = dt.datetime.strptime(args.date, "%Y%m%d").strftime("%Y-%m-%d")
    rows = []
    calls = 0
    errs = 0
    CH = 4  # 4종목 + 기준 키워드 1개 = 5 groups (API 최대)
    for i in range(0, len(uni), CH):
        chunk = uni[i:i + CH]
        groups = [{"groupName": "__KOSPI__", "keywords": ["코스피"]}]
        groups += [{"groupName": c, "keywords": [n]} for c, n in chunk]
        body = json.dumps({"startDate": day, "endDate": day, "timeUnit": "date",
                           "keywordGroups": groups}).encode("utf-8")
        try:
            req = urllib.request.Request(url, data=body, headers={**headers, "Content-Type": "application/json", "User-Agent": UA})
            with urllib.request.urlopen(req, timeout=20) as r:
                j = json.loads(r.read().decode("utf-8"))
            calls += 1
            res = {x["title"]: (x.get("data") or [{}])[0].get("ratio") for x in j.get("results", [])}
            bench = res.get("__KOSPI__")
            for c, n in chunk:
                rows.append((c, n, day, res.get(c), bench))
        except Exception as e:  # noqa: BLE001
            errs += 1
            log(f"[datalab] error chunk {i}: {e}")
            time.sleep(2.0)
        time.sleep(0.06)
    if rows:
        tab = pa.table({
            "code": pa.array([r[0] for r in rows], pa.string()),
            "name": pa.array([r[1] for r in rows], pa.string()),
            "date": pa.array([r[2] for r in rows], pa.string()),
            "ratio": pa.array([r[3] for r in rows], pa.float64()),
            "bench_ratio": pa.array([r[4] for r in rows], pa.float64()),
        })
        append_parquet(os.path.join(LIVE, "datalab", f"{args.date}.parquet"), tab, ["code", "date"])
    log(f"[datalab] calls={calls} rows={len(rows)} errors={errs}")
    return {"datalab_rows": len(rows), "datalab_calls": calls, "datalab_errors": errs, "datalab_status": "ok"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=now_kst().strftime("%Y%m%d"))
    ap.add_argument("--gdelt-hours", type=int, default=26)
    ap.add_argument("--gdelt-lag-min", type=int, default=20)
    ap.add_argument("--dl-workers", type=int, default=12)
    ap.add_argument("--rss-max-stocks", type=int, default=200)
    ap.add_argument("--rss-sleep", type=float, default=0.6)
    ap.add_argument("--naver-max-stocks", type=int, default=0)
    ap.add_argument("--naver-pages", type=int, default=1)
    ap.add_argument("--with-datalab", action="store_true")
    ap.add_argument("--no-gdelt", action="store_true")
    ap.add_argument("--no-rss", action="store_true")
    ap.add_argument("--no-naver", action="store_true")
    ap.add_argument("--no-datalab", action="store_true")
    ap.add_argument("--log", default=os.path.join(ROOT, "logs", "news_live.log"))
    args = ap.parse_args()
    ensure_dirs()
    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    lf = open(args.log, "a", encoding="utf-8")

    def log(m):
        s = f"{now_kst().strftime('%Y-%m-%d %H:%M:%S')} {m}"
        print(s, flush=True)
        lf.write(s + "\n")
        lf.flush()

    summary = {"date": args.date, "started": now_kst().isoformat(timespec="seconds")}
    if not args.no_gdelt:
        summary.update(collect_gdelt(args, log))
    if not args.no_rss:
        summary.update(collect_rss(args, log))
    if not args.no_naver:
        summary.update(collect_naver(args, log))
    if args.with_datalab and not args.no_datalab:
        summary.update(collect_datalab(args, log))
    summary["finished"] = now_kst().isoformat(timespec="seconds")
    json.dump(summary, open(os.path.join(LIVE, "state", f"manifest_{args.date}.json"), "w"), ensure_ascii=False, indent=1)
    log(f"[done] {summary}")
    lf.close()


if __name__ == "__main__":
    main()
