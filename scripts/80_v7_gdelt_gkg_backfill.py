#!/usr/bin/env python3
"""v7 뉴스 피처 — GDELT GKG(영문 + 번역판) 전 기간 백필 스크립트 (2015-02-18 ~ 현재).

무엇을 하는가
  GDELT 2.0 GKG 15분 파일을 하루치(96개 file: 48 en + 48 translation) 받아,
  KOSPI 유니버스 824종목(한국어 종목명 + DART 영문명)이 언급된 행만 남겨
  날짜별 파켓으로 저장하고, 종목×일별 카운트를 함께 저장한다.
  원본 zip은 하루 처리 후 삭제한다(전체 원본 7.2TB → 필터본만 보관).

저장 위치(모두 gitignore 대상)
  cache/news/tmp/<day>/          처리 중 원본 zip (하루 끝나면 삭제)
  cache/news/backfill/mentions/<day>.parquet   종목 언급 행
  cache/news/backfill/counts/<day>.parquet     종목×일별 카운트
  cache/news/backfill/done/<day>.ok            완료 표시(재개용)
  cache/news/backfill/progress.json            진행률/통계

언급 행 컬럼
  ts(UTC YYYYMMDDHHMMSS), day, kind(en|tr), lang(번역판 srclc, 영문판 eng),
  code(종목코드 6자리), match(매칭된 별칭), source(SourceCommonName),
  url(DocumentIdentifier), tone(V2Tone 첫 값), themes(V2Themes 앞 200자)

매칭 규칙
  - 한국어 종목명: 부분문자열(공백 제거 변형 포함)
  - 영문 종목명(DART corp_eng_name): 법인 접미사 제거 후 단어경계·대소문자 무시
  - 한 행에서 여러 종목이 걸리면 종목별로 각각 기록(기사 단위 distinct)
  - 3자 이하 영문 약칭(SK, LG, GS 등)과 흔한 단어는 제외(오탐 방지)

사용
  python3 scripts/80_v7_gdelt_gkg_backfill.py --prepare-names
  python3 scripts/80_v7_gdelt_gkg_backfill.py --start 20150218 --end 20261224 \
      --dl-workers 16 --parse-workers 2 --workers-per-day-dl 12
  (--days 20240102,20240103 처럼 특정 일만 처리 가능; --max-days N 으로 제한)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache", "news")
GKGDIR = os.path.join(CACHE, "gkg")
BACKFILL = os.path.join(CACHE, "backfill")
TMP = os.path.join(CACHE, "tmp")
UA = "Mozilla/5.0 (v7-news-backfill; quant-backtest research)"

# 영문 별칭에서 제외할 위험 토큰(3자 이하·흔한 약칭·일반명사)
EN_BLOCK = {
    "GS", "LG", "SK", "LF", "LS", "KT", "DSR", "GKL", "SHD", "LS", "SNT", "KCC", "DB", "HD",
    "CJ", "S-OIL", "BGF", "KTC", "TCC", "SFA", "HDC", "DL", "JW", "PI", "HL", "HK",
    "KOREA", "KOREAN", "ASIA", "GLOBAL", "UNITED", "FIRST", "BEST", "TOP", "NEW", "ONE",
    # 흔한 일반 영단어와 같아 오탐이 큰 별칭
    "UNION", "NICE", "APR", "HANDS", "DUAL", "ORION", "MIRAE", "SILLA", "HYUNDAI",
}
LEGAL = {"CO", "CO.", "LTD", "LTD.", "LIMITED", "INC", "INC.", "CORP", "CORP.", "CORPORATION",
         "COMPANY", "COMPANIES", "PLC", "PTY", "AG", "SA", "NV", "GMBH"}
KOREAN_RE = re.compile(r"[\uac00-\ud7a3]")
TITLE_RE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", re.S)


def load_universe():
    p = os.path.join(ROOT, "data", "universe_kospi_common.csv")
    with open(p, encoding="utf-8-sig") as f:
        return [(r["code"], r["name"]) for r in csv.DictReader(f)]


def en_core(name: str) -> str:
    """DART 영문 회사명 → 매칭용 코어 이름."""
    s = re.sub(r"[®™]", " ", name or "")
    s = s.replace("&amp;", "&")
    s = re.sub(r"[.,()/]", " ", s)
    toks = [t for t in s.split() if t]
    while toks and toks[-1].upper() in LEGAL:
        toks.pop()
    # 꼬리의 'CO LTD' 잔여 제거
    while toks and toks[-1].upper() in LEGAL:
        toks.pop()
    core = " ".join(toks).strip()
    return core


def build_names(path=None):
    """종목코드 → {kr:[], en:[]} 별칭 사전 생성."""
    uni = load_universe()
    corp = {}
    cc = os.path.join(CACHE, "stock_name_map.json")
    if os.path.exists(cc):
        corp = json.load(open(cc, encoding="utf-8"))
    out = {}
    for code, kr in uni:
        c = corp.get(code, {})
        kr_names = {kr}
        kr2 = kr.replace(" ", "")
        if kr2 != kr:
            kr_names.add(kr2)
        en = en_core(c.get("en", "")) if c else ""
        en_names = set()
        if en:
            up = en.upper()
            if len(up.replace(" ", "")) >= 3 and up not in EN_BLOCK and up not in LEGAL:
                en_names.add(en)
            elif c.get("en"):
                # 접미사 제거 후 너무 흔해지면(예: Hyundai Corporation → HYUNDAI) 원래 이름을 유지
                full = re.sub(r"[,\.\(\)]", " ", c["en"])
                full = " ".join(t for t in full.split() if t)
                if len(full.replace(" ", "")) >= 4 and full.upper() not in EN_BLOCK:
                    en_names.add(full)
        out[code] = {"kr": sorted(kr_names), "en": sorted(en_names), "name": kr}
    # 별칭 파일 쓰기 (grep -F용): kr_txt는 한글 별칭만, en_txt는 영문 별칭+라틴 문자 종목명
    kr_pat = sorted({a for v in out.values() for a in v["kr"] if KOREAN_RE.search(a) and len(a) >= 3})
    en_pat = sorted({a for v in out.values() for a in v["en"]}
                    | {a for v in out.values() for a in v["kr"] if not KOREAN_RE.search(a) and len(a) >= 3})
    os.makedirs(BACKFILL, exist_ok=True)
    with open(os.path.join(BACKFILL, "kr_alias.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(kr_pat) + "\n")
    with open(os.path.join(BACKFILL, "en_alias.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(en_pat) + "\n")
    json.dump(out, open(os.path.join(BACKFILL, "alias_map.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(f"aliases: kr={len(kr_pat)} en={len(en_pat)} stocks={len(out)}")
    return out


class Matcher:
    tok_re = re.compile(r"[a-z0-9&]+")

    def __init__(self, alias_map: dict):
        self.am = alias_map
        self.kr2code = defaultdict(list)
        self.en_map = defaultdict(set)
        for code, v in alias_map.items():
            for a in v["kr"]:
                if KOREAN_RE.search(a):
                    if len(a) >= 3:
                        self.kr2code[a].append(code)
                    continue
                key = tuple(self.tok_re.findall(a.lower()))
                if key and len(a.replace(" ", "")) >= 3 and a.upper() not in EN_BLOCK:
                    self.en_map[key].add(code)
            for a in v["en"]:
                key = tuple(self.tok_re.findall(a.lower()))
                if key:
                    self.en_map[key].add(code)
        # 첫 토큰 인덱스: 라인 전체 n-그램을 만들지 않고 첫 토큰이 맞을 때만 나머지 검사
        self.en_first = defaultdict(list)
        for key, cs in self.en_map.items():
            self.en_first[key[0]].append((key, cs))
        self.en_maxlen = max((len(k) for k in self.en_map), default=0)
        # 한국어: 긴 별칭 우선(str.find 루프)
        self.kr_keys = sorted(self.kr2code, key=len, reverse=True)

    def match_line(self, text: str):
        codes = set()
        # 영문: 토큰 스캔. 첫 토큰이 별칭 첫 토큰이면 그때만 길이별로 확인(긴 별칭 우선)
        low = text.lower()
        toks = [(m.group(0), m.start(), m.end()) for m in self.tok_re.finditer(low)]
        n = len(toks)
        cands = []
        for i in range(n):
            fl = self.en_first.get(toks[i][0])
            if not fl:
                continue
            for key, cs in fl:
                L = len(key)
                if i + L <= n and all(toks[i + j][0] == key[j] for j in range(1, L)):
                    cands.append((toks[i][1], toks[i + L - 1][2], cs))
        taken = []
        cands.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
        for s, e, cs in cands:
            if all(e <= s2 or s >= e2 for s2, e2 in taken):
                taken.append((s, e))
                codes.update(cs)
        # 한국어: 부분문자열(공백 제거 변형 포함), 긴 별칭 우선 — 대규모 정규식 대신 str.find 루프(빠름)
        if KOREAN_RE.search(text) and self.kr_keys:
            kt = []
            for a in self.kr_keys:
                start = 0
                while True:
                    i = text.find(a, start)
                    if i < 0:
                        break
                    e = i + len(a)
                    if all(e <= s2 or i >= e2 for s2, e2 in taken) and all(e <= s2 or i >= e2 for s2, e2, _ in kt):
                        kt.append((i, e, a))
                        codes.update(self.kr2code.get(a, []))
                    start = i + 1
        return codes


def load_master_lists():
    en = os.path.join(CACHE, "masterfilelist.txt")
    tr = os.path.join(CACHE, "masterfilelist-translation.txt")
    for p in (en, tr):
        if not os.path.exists(p):
            url = "https://data.gdeltproject.org/gdeltv2/" + os.path.basename(p)
            urllib.request.urlretrieve(url, p)
    by_day = defaultdict(list)  # day -> list[(ts, kind)]
    for p, kind in ((en, "en"), (tr, "tr")):
        with open(p) as f:
            for ln in f:
                parts = ln.split()
                if len(parts) < 3:
                    continue
                u = parts[2]
                if not u.endswith("gkg.csv.zip"):
                    continue
                fn = u.rsplit("/", 1)[-1]
                ts = fn[:14]
                if not ts.isdigit():
                    continue
                day = ts[:8]
                by_day[day].append((ts, kind))
    return by_day


def download_one(ts: str, kind: str, out_dir: str) -> tuple[str, int, str | None]:
    suffix = ".translation.gkg.csv.zip" if kind == "tr" else ".gkg.csv.zip"
    url = f"https://data.gdeltproject.org/gdeltv2/{ts}{suffix}"
    p = os.path.join(out_dir, f"{ts}{'.tr' if kind == 'tr' else ''}.gkg.csv.zip")
    if os.path.exists(p) and os.path.getsize(p) > 1000:
        return p, os.path.getsize(p), None
    err = None
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r, open(p + ".part", "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(p + ".part", p)
            return p, os.path.getsize(p), None
        except Exception as e:  # noqa: BLE001
            err = str(e)
            try:
                os.remove(p + ".part")
            except OSError:
                pass
            time.sleep(1.0)
    return p, 0, err


def parse_file(path: str, kind: str, matcher: Matcher, krpat: str, enpat: str):
    """zip 하나 → (mention rows, counts Counter[(code)], total_rows, ko_rows, err)"""
    try:
        with zipfile.ZipFile(path) as z:
            name = z.namelist()[0]
            with z.open(name) as fh:
                data = fh.read()
    except Exception as e:  # noqa: BLE001
        return [], Counter(), 0, 0, str(e)
    total = data.count(b"\n")
    # grep 1: 한국어 별칭(부분문자열)
    hits = {}
    # 한국어 별칭(부분문자열) — 영문 파일에는 한글 기사가 거의 없지만 비용이 작아 항상 실행
    r = subprocess.run(["grep", "-a", "-F", "-f", krpat], input=data, stdout=subprocess.PIPE)
    for ln in r.stdout.split(b"\n"):
        if ln:
            hits[ln] = 1
    # grep 2: 영문 별칭(부분문자열, 대소문자무시) — 후보만 추리고 토큰 경계로 검증
    r = subprocess.run(["grep", "-a", "-i", "-F", "-f", enpat], input=data, stdout=subprocess.PIPE)
    for ln in r.stdout.split(b"\n"):
        if ln:
            hits[ln] = 1
    rows = []
    codes = set()
    ko = 0
    for ln in hits:
        s = ln.decode("utf-8", "ignore")
        cols = s.split("\t")
        if len(cols) < 27:
            continue
        # 기업 언급이 나오는 컬럼만: 매체·URL·조직·전체개체명·ExtrasXML(제목 포함)
        text = "\t".join((cols[3], cols[4], cols[13], cols[14], cols[23], cols[26]))
        cs = matcher.match_line(text)
        if not cs:
            continue
        ts = cols[1]
        lang = "eng"
        if cols[25]:
            lang = cols[25].split(";")[0].replace("srclc:", "") or "eng"
        if lang == "kor":
            ko += 1
        try:
            tone = float(cols[15].split(",")[0])
        except Exception:  # noqa: BLE001
            tone = float("nan")
        src = cols[3]
        url = cols[4]
        themes = cols[8][:200]
        m = TITLE_RE.search(cols[26])
        title = html.unescape(m.group(1)).strip() if m else ""
        for c in cs:
            codes.add(c)
            rows.append((ts, kind, lang, c, src, url, tone, themes, title))
    return rows, codes, total, ko, None


def done_dir_for(args) -> str:
    return os.path.join(BACKFILL, "done_sample" if getattr(args, "sample_hours", "") else "done")


def process_day(day: str, files: list, matcher: Matcher, args, logf):
    tmp_day = os.path.join(TMP, day)
    os.makedirs(tmp_day, exist_ok=True)
    done_dir = done_dir_for(args)
    os.makedirs(done_dir, exist_ok=True)
    done_marker = os.path.join(done_dir, f"{day}.ok")
    if os.path.exists(done_marker):
        return None
    # 1) 다운로드
    to_get = [(ts, kind) for ts, kind in files]
    paths = []
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers_per_day_dl) as ex:
        futs = {ex.submit(download_one, ts, kind, tmp_day): (ts, kind) for ts, kind in to_get}
        for fu in as_completed(futs):
            try:
                p, size, err = fu.result()
                if err or size == 0:
                    errors.append((futs[fu], err))
                else:
                    paths.append((p, futs[fu][1]))
            except Exception as e:  # noqa: BLE001
                errors.append((futs[fu], str(e)))
    if errors:
        logf(f"[{day}] download errors {len(errors)} (will retry next run): {errors[:2]}")
        # 진행하지 않고 다음 날로
        return False
    # 2) 파싱
    krpat = os.path.join(BACKFILL, "kr_alias.txt")
    enpat = os.path.join(BACKFILL, "en_alias.txt")
    all_rows = []
    count_map = defaultdict(lambda: [0, 0, 0])  # code -> [n_articles, n_korean_src, n_tr]
    tone_acc = defaultdict(list)
    total_rows = 0
    ko_rows = 0
    with ThreadPoolExecutor(max_workers=args.parse_workers) as ex:
        futs = [ex.submit(parse_file, p, kind, matcher, krpat, enpat) for p, kind in paths]
        for fu in as_completed(futs):
            rows, codes, total, ko, err = fu.result()
            total_rows += total
            ko_rows += ko
            all_rows.extend(rows)
            for c in codes:
                count_map[c][0] += 1
                if ko:
                    count_map[c][1] += 1
    # 3) 쓰기 (날짜 단위 파켓) — 표본 스캔은 별도 폴더(mentions_sample/counts_sample)에
    suff = "_sample" if getattr(args, "sample_hours", "") else ""
    os.makedirs(os.path.join(BACKFILL, "mentions" + suff), exist_ok=True)
    os.makedirs(os.path.join(BACKFILL, "counts" + suff), exist_ok=True)
    mtab = pa.table({
        "ts": pa.array([r[0] for r in all_rows], pa.string()),
        "kind": pa.array([r[1] for r in all_rows], pa.string()),
        "lang": pa.array([r[2] for r in all_rows], pa.string()),
        "code": pa.array([r[3] for r in all_rows], pa.string()),
        "source": pa.array([r[4] for r in all_rows], pa.string()),
        "url": pa.array([r[5] for r in all_rows], pa.string()),
        "tone": pa.array([r[6] for r in all_rows], pa.float64()),
        "themes": pa.array([r[7] for r in all_rows], pa.string()),
        "title": pa.array([r[8] for r in all_rows], pa.string()),
    })
    pq.write_table(mtab, os.path.join(BACKFILL, "mentions" + suff, f"{day}.parquet"), compression="zstd")
    ctab = pa.table({
        "code": pa.array(list(count_map.keys()), pa.string()),
        "n_articles": pa.array([v[0] for v in count_map.values()], pa.int32()),
    })
    pq.write_table(ctab, os.path.join(BACKFILL, "counts" + suff, f"{day}.parquet"), compression="zstd")
    # 4) 원본 삭제 + 완료 마커
    shutil.rmtree(tmp_day, ignore_errors=True)
    with open(done_marker, "w") as f:
        json.dump({"day": day, "files": len(paths), "total_gkg_rows": total_rows, "ko_rows": ko_rows,
                   "mention_rows": len(all_rows), "matched_codes": len(count_map),
                   "sample_hours": getattr(args, "sample_hours", "")}, f)
    return {"day": day, "files": len(paths), "total_gkg_rows": total_rows, "ko_rows": ko_rows,
            "mention_rows": len(all_rows), "matched_codes": len(count_map)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-names", action="store_true")
    ap.add_argument("--start", default="20150218")
    ap.add_argument("--end", default="20261224")
    ap.add_argument("--days", default="")
    ap.add_argument("--max-days", type=int, default=0)
    ap.add_argument("--workers-per-day-dl", type=int, default=12)
    ap.add_argument("--parse-workers", type=int, default=2)
    ap.add_argument("--day-workers", type=int, default=1)
    ap.add_argument("--shard", default="0/1", help="i/n: 병렬 프로세스용 날짜 샤딩(index % n == i)")
    ap.add_argument("--sample-hours", default="", help="쉼표 목록(UTC 시 0-23). 주면 그 시각의 15분 파일만 스캔(전 기간 표본 스캔용)")
    ap.add_argument("--max-seconds", type=float, default=0, help="이 시간(초)을 넘기면 새 날짜를 시작하지 않고 종료(호출 제한 대응)")
    ap.add_argument("--log", default=os.path.join(ROOT, "logs", "news_backfill.log"))
    a = ap.parse_args()
    if a.prepare_names:
        build_names()
        return
    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    logf = lambda m: print(f"{dt.datetime.now().strftime('%H:%M:%S')} {m}", flush=True)
    alias_map = json.load(open(os.path.join(BACKFILL, "alias_map.json"), encoding="utf-8"))
    matcher = Matcher(alias_map)
    by_day = load_master_lists()
    if a.sample_hours:
        hrs = {int(x) for x in a.sample_hours.split(",") if x.strip() != ""}
        for d in list(by_day):
            by_day[d] = [(ts, kind) for ts, kind in by_day[d] if int(ts[8:10]) in hrs]
            if not by_day[d]:
                del by_day[d]
    days = sorted(d for d in by_day if a.start <= d <= a.end)
    if a.days:
        want = set(x.strip() for x in a.days.split(",") if x.strip())
        days = [d for d in days if d in want]
    os.makedirs(os.path.join(BACKFILL, "done"), exist_ok=True)
    if a.sample_hours:
        json.dump({"sample_hours": a.sample_hours, "files_per_day": len(by_day.get(days[0], [])) if days else 0,
                   "note": "시간대 표본 스캔: 이 시각(UTC)의 15분 파일만 처리. 일별 카운트는 이 표본의 카운트(스케일은 feature 빌드에서 적용)"},
                  open(os.path.join(BACKFILL, "sample_config.json"), "w"), ensure_ascii=False)
    pending = [d for d in days if not os.path.exists(os.path.join(done_dir_for(a), f"{d}.ok"))]
    si, sn = (int(x) for x in a.shard.split("/"))
    if sn > 1:
        all_days = days
        pending = [d for d in pending if all_days.index(d) % sn == si]
    if a.max_days:
        pending = pending[: a.max_days]
    logf(f"days in range={len(days)} pending={len(pending)} first={pending[:1]} last={pending[-1:]}")
    t0 = time.time()
    done = 0
    for day in pending:
        if a.max_seconds and (time.time() - t0) > a.max_seconds:
            logf(f"time budget reached ({time.time()-t0:.0f}s) - stop before {day}")
            break
        r = process_day(day, by_day[day], matcher, a, logf)
        if isinstance(r, dict):
            done += 1
            logf(f"[{r['day']}] files={r['files']} rows={r['total_gkg_rows']} ko_rows={r['ko_rows']} "
                 f"mentions={r['mention_rows']} codes={r['matched_codes']} "
                 f"elapsed={time.time()-t0:.0f}s done={done}/{len(pending)}")
            # 진행률 갱신
            prog = os.path.join(BACKFILL, "progress.json")
            json.dump({"updated": dt.datetime.now().isoformat(timespec="seconds"),
                       "last_day": day, "done_this_run": done, "pending_total": len(pending),
                       "elapsed_s": round(time.time() - t0, 1)}, open(prog, "w"))
        else:
            logf(f"[{day}] skipped/failed ({r})")
    logf(f"finished run: done={done} elapsed={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
