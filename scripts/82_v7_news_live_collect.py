#!/usr/bin/env python3
"""v7 뉴스 피처 — 라이브(상시) 뉴스 수집 스크립트 (하루 1회 실행 가정, 멱등·재개 가능).

수집 소스 (전부 무료; GDELT·Google News RSS는 키 없이 동작)
  1) GDELT 2.0 GKG (영문 + 번역판) 증분: 마지막 처리 시각 이후 15분 파일만 받아
     KOSPI 유니버스 824종목 언급 행과 종목×일 카운트를 data/news_live/ 에 누적.
  2) Google News RSS: 유니버스 상위 N종목(기본 200)의 국문·영문 검색 결과(최근 1일,
     쿼리 연산자 `when:1d`).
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
    **당일 ratio는 장중 미완성 값이므로 수집 대상 날짜는 기본 T-1(전일 확정값)으로 한다.**
    bench_ratio가 너무 작으면(< DATALAB_MIN_BENCH_RATIO) ratio_norm을 결측(None)으로 둔다.
  - GDELT GKG: 15분 파일, 파일 공개까지 수 분 지연 → 20분 전까지의 파일만 처리.
  - Google News RSS: 공식 한도 없음(비공식), 쿼리당 최대 100건 → 상한 도달 시 과소집계.

★ 미검증 항목 (TODO): NAVER API HUB의 뉴스 검색 경로(`/search/v1/news`)·DataLab 경로
  (`/search-trend/v1/search`)·파라미터(`format=json` 등)는 키가 없어 실제 호출로 검증하지 못했다.
  키 발급 후 `python3 scripts/85_v7_naver_smoke.py`로 1콜 스모크 테스트를 먼저 통과시킨 뒤에만
  "동작한다"고 간주한다(스크립트는 키가 없으면 skipped로 정상 종료).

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
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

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
# DataLab ratio 정규화 최소 bench ratio(이보다 작으면 나눗셈 불안정 → 결측)
DATALAB_MIN_BENCH_RATIO = 5.0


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


def append_parquet(path: str, table: pa.Table, keys: list[str], keep: str = "first"):
    """같은 날 파일이 있으면 합쳐서(키 기반 중복 제거) 원자적으로 저장.

    keep='first'면 먼저 들어온 행 유지, 'last'면 나중 행으로 대체.
    keys가 비어 있으면 중복 제거 없이 합친다(카운트는 mentions에서 재계산해 덮어쓴다).
    """
    if os.path.exists(path):
        old = pq.read_table(path)
        if old.schema != table.schema:
            # 구버전 스키마(예: alias/day 컬럼 없는 라이브 시험분) 호환: 새 스키마 기준으로 누락 컬럼을 채우고 순서 맞춤
            import pyarrow.compute as pc
            n_old = old.num_rows
            cols = {}
            for f in table.schema:
                if f.name in old.column_names:
                    c = old[f.name]
                    cols[f.name] = c.cast(f.type) if c.type != f.type else c
                else:
                    if pa.types.is_string(f.type):
                        cols[f.name] = pa.array([""] * n_old, pa.string())
                    else:
                        cols[f.name] = pa.nulls(n_old, f.type)
            old = pa.table(cols, schema=table.schema)
        table = pa.concat_tables([old, table])
    if keys and table.num_rows:
        cols = [table[c].to_pylist() for c in keys]
        idx = {}
        mask = [True] * table.num_rows
        for i in range(table.num_rows):
            k = tuple(col[i] for col in cols)
            if k in idx:
                if keep == "last":
                    mask[idx[k]] = False
                    idx[k] = i
                else:
                    mask[i] = False
            else:
                idx[k] = i
        table = table.filter(pa.array(mask, type=pa.bool_()))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def build_rss_query(query: str, when: str = "1d") -> str:
    """Google News RSS 검색어. 최근 기간 필터는 `when:1d` 연산자로 붙여야 한다.

    (기존 `q=f"{query} {when}"`는 '1d'가 일반 검색어로 들어가 최근 1일 필터가 적용되지 않았다.)
    """
    q = (query or "").strip()
    w = (when or "").strip()
    if not w:
        return q
    if not re.match(r"^(?:\d+[hdwmy]|\d+d)$", w):
        raise ValueError(f"invalid Google News when operator: {w!r}")
    if not q.startswith("\"") and " " in q and not q.startswith("when:"):
        q = f'"{q}"'
    return f"{q} when:{w}"


# ---------------------------------------------------------------- GDELT
def compute_last_ts_advance(last_ts: str, ordered_results: list[tuple[str, bool]]) -> tuple[str, str | None]:
    """성공한 파일의 '연속 구간'까지만 last_ts를 전진시킨다.

    ordered_results: ts 오름차순 [(ts, all_files_ok), ...].
    실패 ts를 만나면 그 지점에서 멈추고(last_ts는 직전 성공 ts 유지), 그 이후 성공은 반영하지 않는다
    (다음 실행에서 실패 ts부터 다시 받아 빈 구간을 영구 누락하지 않게).
    """
    cur = last_ts
    failed = None
    for ts, ok in ordered_results:
        if ts <= cur:
            continue
        if ok:
            cur = ts
        else:
            failed = ts
            break
    return cur, failed


def ts_ok_for(ts: str, kinds: list[str], parsed_ok: set, parse_failed_ts: set) -> bool:
    """그 ts의 모든 kind가 다운로드·파싱 성공했을 때만 True.

    파싱 실패는 parsed_ok에 없고 parse_failed_ts에 들어가므로, 한쪽 kind만 성공한 ts가
    성공으로 뒤집히지 않는다(2026-12-24 재리뷰 P0 반영).
    """
    if not kinds or ts in parse_failed_ts:
        return False
    return all((ts, k) in parsed_ok for k in kinds)


def permanent_missing_ts(ts: str, dl_errs: list, now_utc: dt.datetime, grace_hours: float) -> bool:
    """그 ts가 영구 결손(404)으로 확정됐는지: 404가 있고 다른 종류 오류가 없으며 유예시간을 지났을 때.

    최근 ts의 404는 아직 GDELT에 안 올라온 것일 수 있어 유예시간 전에는 대기한다.
    """
    errs = [e for e in dl_errs if e]
    if not errs:
        return False
    if not all(re.search(r"404", str(e)) for e in errs):
        return False
    try:
        t = dt.datetime.strptime(ts, "%Y%m%d%H%M%S")
    except ValueError:
        return False
    age_h = (now_utc - t).total_seconds() / 3600.0
    return age_h > grace_hours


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
    files.sort(key=lambda x: (x[1], x[2]))
    log(f"[gdelt] window {last_ts} .. {cutoff} files={len(files)}")
    if not files:
        return {"gdelt_files": 0, "gdelt_mentions": 0, "gdelt_last_ts": last_ts, "gdelt_failed_ts": None}
    krpat = os.path.join(CACHE, "backfill", "kr_alias.txt")
    enpat = os.path.join(CACHE, "backfill", "en_alias.txt")
    tmp = os.path.join(CACHE, "tmp_live")
    os.makedirs(tmp, exist_ok=True)
    by_d: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for day, ts, kind in files:
        by_d[day].append((ts, kind))
    n_files = 0
    n_rows = 0
    ts_ok: dict[str, bool] = {}
    missing_ts: dict[str, dict] = {}
    for day, lst in sorted(by_d.items()):
        # 1) 다운로드 — 파일별 (ts, kind, path, err)
        dl_results = []
        with ThreadPoolExecutor(max_workers=args.dl_workers) as ex:
            fut_map = {ex.submit(bf.download_one, ts, kind, tmp): (ts, kind) for ts, kind in lst}
            for fu in as_completed(fut_map):
                ts, kind = fut_map[fu]
                try:
                    p, size, err = fu.result()
                except Exception as e:  # noqa: BLE001
                    p, size, err = "", 0, str(e)
                if err or size == 0:
                    log(f"[gdelt] download error {ts} {kind}: {err or 'empty file'}")
                dlerr = err if err else ("empty file" if size == 0 else None)
                dl_results.append((ts, kind, p, dlerr))
        # 2) 파싱 — ts별로 모든 kind가 성공해야 그 ts를 성공으로 간주
        rows = []
        day_mentions = []
        parsed_ok = set()
        parse_failed_ts = set()
        for ts, kind, p, err in dl_results:
            if err:
                ts_ok[ts] = False
                continue
            rr, total, ko, perr = bf.parse_file(p, kind, matcher, krpat, enpat)
            if perr:
                log(f"[gdelt] parse error {os.path.basename(p)}: {perr}")
                ts_ok[ts] = False
                parse_failed_ts.add(ts)
                try:
                    os.remove(p)     # 깨진 파일은 지워 다음 실행에서 다시 받게
                except OSError:
                    pass
                continue
            rows.extend(rr)
            day_mentions.append(ts)
            parsed_ok.add((ts, kind))
            n_files += 1
            try:
                os.remove(p)
            except OSError:
                pass
        # ts별 성공 판정: 다운로드 + 파싱 모두 성공한 kind만 parsed_ok에 있다
        by_ts = defaultdict(list)
        for ts, kind, p, err in dl_results:
            by_ts[ts].append((kind, err))
        for ts, items in by_ts.items():
            kinds = [k for k, _ in items]
            ok = ts_ok_for(ts, kinds, parsed_ok, parse_failed_ts)
            # 404 영구 결손(유예시간 경과): 전진은 하되 결측으로 기록( 라이브 전체가 멈추지 않게)
            if not ok and permanent_missing_ts(ts, [e for _, e in items], now_utc,
                                              getattr(args, "gdelt_404_grace_h", 24.0)):
                missing_kinds = [k for k, e in items if e and re.search(r"404", str(e))]
                missing_ts[ts] = {"day": day, "missing_kinds": missing_kinds}
                ok = True
                log(f"[gdelt] permanent 404 ts={ts} missing={missing_kinds} -> skipped/marked missing")
            ts_ok[ts] = ok
        # 3) 그날 mentions 병합(키 멱등) 후 counts를 mentions에서 재계산해 덮어쓴다(멱등)
        mpath = os.path.join(LIVE, "mentions", f"{day}.parquet")
        cpath = os.path.join(LIVE, "counts", f"{day}.parquet")
        if day_mentions:
            # 언급 0건인 성공일도 빈 parquet을 남겨 '관측된 0건'임을 기록한다
            tab = bf.mentions_table(rows)
            append_parquet(mpath, tab, ["ts", "kind", "code", "url"], keep="first")
            n_rows += len(rows)
        if os.path.exists(mpath):
            bf.rebuild_counts_from_mentions(mpath, cpath)
        # state는 연속 성공 구간까지만 전진(아래에서 일괄 계산)
        state["attempted_day"] = day
    ordered = [(ts, ts_ok.get(ts, False)) for ts in sorted(ts_ok)]
    new_last, failed_ts = compute_last_ts_advance(last_ts, ordered)
    state["last_ts"] = new_last
    state["last_failed_ts"] = failed_ts
    if missing_ts:
        st_missing = state.get("missing_ts", {})
        st_missing.update(missing_ts)
        state["missing_ts"] = st_missing
    state["updated"] = now_kst().isoformat(timespec="seconds")
    bf._atomic_write_json(state_p, state)
    log(f"[gdelt] files={n_files} mention_rows={n_rows} last_ts={new_last} failed_ts={failed_ts} "
        f"missing_ts={len(missing_ts)}")
    return {"gdelt_files": n_files, "gdelt_mentions": n_rows,
            "gdelt_last_ts": new_last, "gdelt_failed_ts": failed_ts,
            "gdelt_missing_ts": len(missing_ts)}


# ---------------------------------------------------------------- Google News RSS
def fetch_rss(query: str, hl: str, gl: str, ceid: str, when: str = "1d"):
    """Google News RSS 검색. query는 인용부호 포함 문자열, when은 '1d' 등."""
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": build_rss_query(query, when), "hl": hl, "gl": gl, "ceid": ceid}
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
    log(f"[rss] stocks={len(uni)} queries={len(tasks)} when=1d")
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
        append_parquet(os.path.join(LIVE, "rss", f"{day}.parquet"), tab, ["code", "link"], keep="last")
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


def load_universe_by_mcap():
    """유니버스 → [(code, name, marketValue_100m_krw)] 시총 내림차순."""
    uni = []
    with open(os.path.join(ROOT, "data", "universe_kospi_common.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                mv = float(r.get("marketValue_100m_krw") or 0)
            except ValueError:
                mv = 0.0
            uni.append((r["code"], r["name"], mv))
    uni.sort(key=lambda x: -x[2])
    return uni


def collect_naver(args, log):
    mode = "legacy" if os.environ.get("NAVER_LEGACY") == "1" else "hub"
    headers, base = naver_headers(mode)
    if headers is None:
        log("[naver] NAVER_CLIENT_ID / NAVER_CLIENT_SECRET 이 없어 건너뜀")
        return {"naver_status": "skipped_no_env", "naver_rows": 0}
    # TODO(unverified): NAVER API HUB 뉴스 검색 엔드포인트(/search/v1/news)와 파라미터(format 등)는
    #   키 발급 전이라 실제 호출로 검증되지 않았다. scripts/85_v7_naver_smoke.py 스모크 테스트 통과 후 사용.
    path = "/v1/search/news.json" if mode == "legacy" else "/search/v1/news"
    uni = [(c, n) for c, n, _ in load_universe_by_mcap()]
    if args.naver_max_stocks > 0:
        uni = uni[: args.naver_max_stocks]     # 시총 상위 N (유니버스 파일 순서가 아니라 시총순)
    log(f"[naver] mode={mode} stocks={len(uni)} pages={args.naver_pages} (endpoint unverified until smoke test)")
    rows = []
    errors = 0
    calls = 0
    for code, name in uni:
        for page in range(args.naver_pages):
            start = 1 + page * 100
            q = urllib.parse.urlencode({"query": name, "display": 100, "start": start,
                                        "sort": "date", "format": "json"})
            url = f"{base}{path}?{q}"
            j = None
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
            if "items" not in j:
                errors += 1
                log(f"[naver] unexpected response keys for {code}: {list(j)[:5]}")
                break
            items = j.get("items", [])
            for it in items:
                rows.append((code, name, it.get("title", ""), it.get("originallink", ""),
                             it.get("link", ""), it.get("description", ""), it.get("pubDate", "")))
            if len(items) < 100:
                break
            time.sleep(0.05)
        if calls and calls % 200 == 0:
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
        append_parquet(os.path.join(LIVE, "naver", f"{day}.parquet"), tab, ["code", "link"], keep="last")
    log(f"[naver] calls={calls} rows={len(rows)} errors={errors}")
    return {"naver_rows": len(rows), "naver_calls": calls, "naver_errors": errors, "naver_status": "ok"}


def norm_ratio(ratio, bench, min_bench: float = DATALAB_MIN_BENCH_RATIO):
    """DataLab ratio 정규화: ratio / bench. bench가 0·미세값이면 결측(None)."""
    if ratio is None or bench is None:
        return None
    try:
        r = float(ratio)
        b = float(bench)
    except (TypeError, ValueError):
        return None
    if b < min_bench:
        return None
    return r / b


def collect_datalab(args, log):
    mode = "legacy" if os.environ.get("NAVER_LEGACY") == "1" else "hub"
    headers, base = naver_headers(mode)
    if headers is None:
        log("[datalab] 키가 없어 건너뜀")
        return {"datalab_status": "skipped_no_env", "datalab_rows": 0}
    # TODO(unverified): API HUB DataLab 경로(/search-trend/v1/search)는 키 발급 후 스모크 테스트로 확인 필요.
    uni = [(c, n) for c, n, _ in load_universe_by_mcap()]
    if args.naver_max_stocks > 0:
        uni = uni[: args.naver_max_stocks]
    url = (base + "/v1/datalab/search") if mode == "legacy" else (base + "/search-trend/v1/search")
    # 당일 ratio는 장중 미완성 → 기본 T-1(전일 확정값) 수집
    ddate = getattr(args, "datalab_date", "") or (now_kst() - dt.timedelta(days=1)).strftime("%Y%m%d")
    day = dt.datetime.strptime(ddate, "%Y%m%d").strftime("%Y-%m-%d")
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
                ratio = res.get(c)
                rows.append((c, n, day, ratio, bench, norm_ratio(ratio, bench)))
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
            "ratio_norm": pa.array([r[5] for r in rows], pa.float64()),
        })
        # 같은 날짜 재수집 시 나중(더 확정된) 값으로 대체
        append_parquet(os.path.join(LIVE, "datalab", f"{ddate}.parquet"), tab, ["code", "date"], keep="last")
    log(f"[datalab] date={day} calls={calls} rows={len(rows)} errors={errs}")
    return {"datalab_rows": len(rows), "datalab_calls": calls, "datalab_errors": errs,
            "datalab_status": "ok", "datalab_date": ddate}


def main():
    yesterday = (now_kst() - dt.timedelta(days=1)).strftime("%Y%m%d")
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=now_kst().strftime("%Y%m%d"))
    ap.add_argument("--datalab-date", default=yesterday,
                    help="DataLab 수집 날짜(YYYYMMDD). 기본 전일(T-1 확정값)")
    ap.add_argument("--gdelt-hours", type=int, default=26)
    ap.add_argument("--gdelt-lag-min", type=int, default=20)
    ap.add_argument("--gdelt-404-grace-h", type=float, default=24.0,
                    help="라이브 GDELT 파일 404를 영구 결손으로 확정하기까지 유예(시간). 그 전에는 last_ts를 멈추고 재시도")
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

    summary = {"date": args.date, "started": now_kst().isoformat(timespec="seconds"),
               "schema_version": 2}
    if not args.no_gdelt:
        summary.update(collect_gdelt(args, log))
    if not args.no_rss:
        summary.update(collect_rss(args, log))
    if not args.no_naver:
        summary.update(collect_naver(args, log))
    if args.with_datalab and not args.no_datalab:
        summary.update(collect_datalab(args, log))
    summary["finished"] = now_kst().isoformat(timespec="seconds")
    json.dump(summary, open(os.path.join(LIVE, "state", f"manifest_{args.date}.json"), "w"),
              ensure_ascii=False, indent=1)
    log(f"[done] {summary}")
    lf.close()


if __name__ == "__main__":
    main()
