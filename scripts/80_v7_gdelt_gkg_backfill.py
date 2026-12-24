#!/usr/bin/env python3
"""v7 뉴스 피처 — GDELT GKG(영문 + 번역판) 전 기간 백필 스크립트 (2015-02-18 ~ 현재).

무엇을 하는가
  GDELT 2.0 GKG 15분 파일을 하루치(96개 file: 48 en + 48 translation) 받아,
  KOSPI 유니버스 824종목(한국어 종목명 + DART 영문명)이 언급된 행만 남겨
  날짜별 파켓으로 저장하고, 종목×일별 '기사 수(URL distinct)' 카운트를 함께 저장한다.
  원본 zip은 하루 처리 후 삭제한다(전체 원본 7.2TB → 필터본만 보관).

저장 위치(모두 gitignore 대상)
  cache/news/tmp/precise/<day>/      처리 중 원본 zip (정밀)
  cache/news/tmp/sample/<day>/       처리 중 원본 zip (표본)
  cache/news/backfill/mentions/<day>.parquet   종목 언급 행(정밀)
  cache/news/backfill/counts/<day>.parquet     종목×일별 카운트(URL distinct; 정밀)
  cache/news/backfill/mentions_sample/…        표본(같은 스키마)
  cache/news/backfill/counts_sample/…
  cache/news/backfill/done/<day>.ok            완료 표시(재개용)
  cache/news/backfill/done_sample/<day>.ok
  cache/news/backfill/missing/<day>.json       404 영구 결손일 기록(정밀)
  cache/news/backfill/missing_sample/<day>.json
  cache/news/backfill/progress_s<i>_of_<n>.json  샤드별 진행률/통계
  cache/news/backfill/sample_config.json
  cache/news/backfill/alias_map.json, kr_alias.txt, en_alias.txt, alias_status.json

언급 행 컬럼 (ROW_COLUMNS)
  ts(UTC YYYYMMDDHHMMSS), day, kind(en|tr), lang(번역판 srclc, 영문판 eng),
  code(종목코드 6자리), source(SourceCommonName), url(DocumentIdentifier),
  tone(V2Tone 첫 값), themes(V2Themes 앞 200자), title(PAGE_TITLE),
  alias(매칭된 별칭 — 사후 감사용; 2026-12-24 리뷰 반영 이후 생성분에만 있음)

카운트 컬럼 (COUNT_COLUMNS)
  code, n_en, n_ko, n_other, n_all, n_rows
    - 기사 단위 = 정규화한 기사 URL distinct (프로토콜/호스트 소문자·www 제거·
      추적 파라미터(utm_*·fbclid·gclid·ncid·cmpid) 제거·fragment 제거·후행 '/' 제거)
    - n_en   : 영문 GKG(kind=en) 기사 수
    - n_ko   : 번역판 GKG(kind=tr, lang=kor) 기사 수 — 국내 뉴스 대리 변수
    - n_other: 번역판 GKG(kind=tr, lang≠kor) 기사 수
    - n_all  : 세 범주의 URL 합집합 distinct — 영문판·번역판 양쪽 게재 같은 URL은 1건
    - n_rows : 원시 언급 행 수(진단용; 중복 게재·한 기사 다중 별칭 포함)

매칭 규칙 (2026-12-24 Muse PR #10 리뷰 P0·P1 반영)
  - 매칭 텍스트는 GKG 13/14(조직)·23(AllNames)·26(ExtrasXML/PAGE_TITLE)만 쓴다.
    매체명(3)·URL(4)은 쓰지 않는다(도메인 문자열 오탐 방지: sbs.com.au→SBS, naver.com→NAVER).
  - 한국어 종목명(한글 별칭): 한국어 행(lang=kor)에서만 부분문자열 매칭하되 경계 규칙을 적용한다.
    앞 글자가 한글이면 거부, 뒤에 붙은 한글은 조사/허용 접미사(주식회사·그룹·계열·공사·주가·주식)일
    때만 허용 → '삼성전자서비스'·'삼성전자판매' 같은 계열사·타사명 오탐 차단.
  - 한국어 종목명 중 라틴 문자 별칭(SBS·OCI·NHN 등): 한국어 행에서만 토큰 경계로 매칭.
  - 영문 종목명(DART corp_eng_name): 법인 접미사 제거 후 토큰 경계·대소문자 무시.
    영문/한국어 행에서는 모두, 그 외 언어(번역판 비한국어) 행에서는 다중 토큰(≥8자) 별칭만.
  - 3자 이하·흔한 영단어·일반명사(EN_BLOCK: PARADISE, HANDSOME, VIVIEN, LOTTE, NEXEN 등)는 제외.
  - 005380 현대차 영문 별칭은 'HYUNDAI MOTOR'로 명시 고정(EN_ALIAS_OVERRIDE), 한국어 별칭에
    '현대자동차'를 추가(KR_ALIAS_EXTRA).
  - 2글자 한국어 종목명(72개)은 한국어 별칭에서 제외하되 alias_status.json에
    kr_alias=false로 기록 → 패널 빌드에서 '뉴스 0건'이 아닌 '결측'으로 처리한다.
  - 별칭은 현재 종목명·현재 DART 영문명을 과거(2015~)에 소급 적용한다 → 사명 변경 종목은
    과거 기사를 놓치거나 미래 이름으로 과거를 매칭하는 가벼운 look-ahead가 남는다(문서 §9 명시).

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
import threading
import time
import urllib.error
import urllib.parse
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
SCHEMA_VERSION = 2
MASTERLIST_TTL_H = float(os.environ.get("V7_MASTERLIST_TTL_H", "12"))

ROW_COLUMNS = ["ts", "day", "kind", "lang", "code", "source", "url", "tone", "themes", "title", "alias"]
COUNT_COLUMNS = ["code", "n_en", "n_ko", "n_other", "n_all", "n_rows"]

# 영문 별칭에서 제외할 위험 토큰(3자 이하·흔한 약칭·일반명사)
EN_BLOCK = {
    "GS", "LG", "SK", "LF", "LS", "KT", "DSR", "GKL", "SHD", "LS", "SNT", "KCC", "DB", "HD",
    "CJ", "S-OIL", "BGF", "KTC", "TCC", "SFA", "HDC", "DL", "JW", "PI", "HL", "HK",
    "KOREA", "KOREAN", "ASIA", "GLOBAL", "UNITED", "FIRST", "BEST", "TOP", "NEW", "ONE",
    # 흔한 일반 영단어와 같아 오탐이 큰 별칭
    "UNION", "NICE", "APR", "HANDS", "DUAL", "ORION", "MIRAE", "SILLA", "HYUNDAI",
    # 2026-12-24 표본 감사에서 확인된 영단어·고유명사 오탐
    "PARADISE", "HANDSOME", "VIVIEN", "NEXEN", "LOTTE", "ALUKO", "KISCO", "TMC", "S-1",
}
LEGAL = {"CO", "CO.", "LTD", "LTD.", "LIMITED", "INC", "INC.", "CORP", "CORP.", "CORPORATION",
         "COMPANY", "COMPANIES", "PLC", "PTY", "AG", "SA", "NV", "GMBH"}
KOREAN_RE = re.compile(r"[\uac00-\ud7a3]")
TITLE_RE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", re.S)

# 명시 별칭 보정 (감사 결과 반영)
EN_ALIAS_OVERRIDE = {
    "005380": ["HYUNDAI MOTOR"],   # 실제 영문 기사 표기. 'Hyundai Corporation'(011760 현대코퍼레이션)과 혼동 금지
}
KR_ALIAS_EXTRA = {
    "005380": ["현대자동차"],       # 종목명 '현대차'는 '현대자동차'의 부분문자열이 아님
}

# 한국어 별칭 경계 규칙: 뒤에 붙은 한글 허용 목록
KR_PARTICLES = [
    "에서는", "에서도", "에서", "에게서", "에게", "한테", "으로", "로는", "로도", "로",
    "와의", "과의", "와", "과", "은", "는", "이", "가", "을", "를", "의", "에", "도", "만",
    "까지", "부터", "보다", "처럼", "라도", "이라도", "이나", "나", "이란", "란", "라는", "라고",
    "이며", "이고", "이지만", "입니다", "이다", "였", "였다", "들은", "들이", "들도", "들",
    "측", "등", "및", "쯤", "께", "께서", "에게는",
]
KR_PARTICLES = sorted(KR_PARTICLES, key=len, reverse=True)
KR_SUFFIX_ALLOW = ["주식회사", "그룹", "계열사", "계열", "공사", "주가", "주식"]

# 추적 파라미터(URL 동일성 판단에서 제거)
TRACKING_PARAMS = ("utm_", "fbclid", "gclid", "ncid", "cmpid")
# 그 외 언어(번역판 비한국어) 행에서 허용할 영문 별칭 최소 길이(다중 토큰)
OTHER_LANG_MIN_TOKENS = 2
OTHER_LANG_MIN_CHARS = 8
# DataLab ratio 정규화 최소 기준 ratio(0 나눗셈·미세값 불안정 방지)
DATALAB_MIN_BENCH_RATIO = 5.0


def is_hangul(ch: str) -> bool:
    return bool(ch) and "\uac00" <= ch <= "\ud7a3"


def is_korean_script(s: str) -> bool:
    return bool(KOREAN_RE.search(s or ""))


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


def _en_alias_usable(alias: str) -> bool:
    up = alias.upper().strip()
    if not up or up in EN_BLOCK or up in LEGAL:
        return False
    # 영문자·숫자만 센 길이(구두점 제외) ≥ 3
    if len(re.sub(r"[^A-Za-z0-9]", "", alias)) < 3:
        return False
    return True


def build_names(path=None):
    """종목코드 → {kr:[], en:[]} 별칭 사전 + alias_status.json 생성."""
    uni = load_universe()
    corp = {}
    cc = os.path.join(CACHE, "stock_name_map.json")
    if os.path.exists(cc):
        corp = json.load(open(cc, encoding="utf-8"))
    out = {}
    status = {}
    for code, kr in uni:
        c = corp.get(code, {})
        kr_names = {kr}
        kr2 = kr.replace(" ", "")
        if kr2 != kr:
            kr_names.add(kr2)
        for extra in KR_ALIAS_EXTRA.get(code, []):
            kr_names.add(extra)
        if code in EN_ALIAS_OVERRIDE:
            en_names = set(EN_ALIAS_OVERRIDE[code])
        else:
            en = en_core(c.get("en", "")) if c else ""
            en_names = set()
            if en and _en_alias_usable(en):
                en_names.add(en)
            elif c.get("en"):
                # 접미사 제거 후 흔한 단어가 되면(예: HYUNDAI) 원래 이름을 유지(단, EN_BLOCK이면 제외)
                full = re.sub(r"[,.()]", " ", c["en"])
                full = " ".join(t for t in full.split() if t)
                if _en_alias_usable(full) and " " in full:
                    en_names.add(full)
        out[code] = {"kr": sorted(kr_names), "en": sorted(en_names), "name": kr}
        kr_ok = any(is_korean_script(a) and len(a) >= 3 for a in kr_names)
        en_ok = bool(en_names)
        if kr_ok:
            reason = None
        elif len(kr.replace(" ", "")) <= 2:
            reason = "short_korean_name_excluded"
        else:
            reason = "no_kr_alias"
        status[code] = {"name": kr, "kr_alias": kr_ok, "en_alias": en_ok,
                        "kr_missing_reason": reason,
                        "status": "ok" if (kr_ok and en_ok) else ("kr_missing" if en_ok else ("en_missing" if kr_ok else "no_alias"))}
    # 별칭 파일 쓰기 (grep -F용): kr_txt는 한글 별칭만, en_txt는 영문 별칭+라틴 kr 별칭
    kr_pat = sorted({a for v in out.values() for a in v["kr"] if is_korean_script(a) and len(a) >= 3})
    en_pat = sorted({a for v in out.values() for a in v["en"]}
                    | {a for v in out.values() for a in v["kr"]
                       if not is_korean_script(a) and len(a.replace(" ", "")) >= 3 and a.upper() not in EN_BLOCK})
    os.makedirs(BACKFILL, exist_ok=True)
    with open(os.path.join(BACKFILL, "kr_alias.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(kr_pat) + "\n")
    with open(os.path.join(BACKFILL, "en_alias.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(en_pat) + "\n")
    _atomic_write_json(os.path.join(BACKFILL, "alias_map.json"), out)
    _atomic_write_json(os.path.join(BACKFILL, "alias_status.json"), status)
    n_kr_missing = sum(1 for v in status.values() if not v["kr_alias"])
    print(f"aliases: kr={len(kr_pat)} en={len(en_pat)} stocks={len(out)} kr_missing={n_kr_missing}")
    return out


def _kr_boundary_ok(text: str, start: int, end: int) -> bool:
    """한국어 별칭 부분문자열 매칭의 경계 규칙.

    - 앞 글자가 한글이면 거부(단어 내부 부분문자열)
    - 뒤가 끝/비한글이면 허용
    - 뒤가 한글이면 조사 또는 허용 접미사(주식회사·그룹·계열사·계열·공사·주가·주식)만 허용,
      그 뒤에 다시 한글이 이어지면 거부.
    """
    if start > 0 and is_hangul(text[start - 1]):
        return False
    if end >= len(text):
        return True
    if not is_hangul(text[end]):
        return True
    rest = text[end:]
    for suf in KR_SUFFIX_ALLOW:
        if rest.startswith(suf):
            return _kr_after_suffix_ok(rest[len(suf):])
    for p in KR_PARTICLES:
        if rest.startswith(p):
            return _kr_tail_ok(rest[len(p):])
    return False


def _kr_after_suffix_ok(rest: str) -> bool:
    """허용 접미사(공사·그룹 등) 뒤: 끝/비한글이거나 조사가 이어지면 허용."""
    if not rest:
        return True
    if not is_hangul(rest[0]):
        return True
    for p in KR_PARTICLES:
        if rest.startswith(p):
            return _kr_tail_ok(rest[len(p):])
    return False


def _kr_tail_ok(rest: str) -> bool:
    if not rest:
        return True
    return not is_hangul(rest[0])


def _span_conflict(s: int, e: int, spans: list) -> bool:
    """새 span(s,e)가 이미 채택된 span들과 '다른 구간끼리' 겹치면 True.

    같은 span(같은 별칭을 공유하는 복수 종목, 예: OCI홀딩스/OCI)은 충돌로 보지 않아
    모든 해당 코드가 기록되게 한다(2026-12-24 재리뷰 P0 반영).
    """
    for s2, e2 in spans:
        if s == s2 and e == e2:
            continue
        if s < e2 and e > s2:
            return True
    return False


class Matcher:
    tok_re = re.compile(r"[a-z0-9&]+")

    def __init__(self, alias_map: dict):
        self.am = alias_map
        self.kr_hangul = defaultdict(list)       # alias -> [codes]
        self.kr_latin = defaultdict(set)         # token key -> codes (한국어 행 전용)
        self.kr_latin_alias = {}                 # (key, code) -> alias
        self.en_map = defaultdict(set)           # token key -> codes
        self.en_alias = {}                       # (key, code) -> alias
        self.other_ok = {}                       # (key, code) -> bool (비한국어 번역판 허용)
        for code, v in alias_map.items():
            for a in v.get("kr", []):
                if is_korean_script(a):
                    if len(a) >= 3:
                        if code not in self.kr_hangul[a]:
                            self.kr_hangul[a].append(code)
                    continue
                if len(a.replace(" ", "")) < 3 or a.upper() in EN_BLOCK:
                    continue
                key = tuple(self.tok_re.findall(a.lower()))
                if key:
                    self.kr_latin[key].add(code)
                    self.kr_latin_alias[(key, code)] = a
            for a in v.get("en", []):
                if not _en_alias_usable(a):
                    continue
                key = tuple(self.tok_re.findall(a.lower()))
                if not key:
                    continue
                self.en_map[key].add(code)
                self.en_alias[(key, code)] = a
                self.other_ok[(key, code)] = (len(key) >= OTHER_LANG_MIN_TOKENS
                                              and len("".join(key)) >= OTHER_LANG_MIN_CHARS)
        # 첫 토큰 인덱스
        self.en_first = defaultdict(list)
        for key, cs in self.en_map.items():
            self.en_first[key[0]].append((key, cs))
        self.kr_latin_first = defaultdict(list)
        for key, cs in self.kr_latin.items():
            self.kr_latin_first[key[0]].append((key, cs))
        self.en_maxlen = max((len(k) for k in self.en_map), default=0)
        self.kr_latin_maxlen = max((len(k) for k in self.kr_latin), default=0)
        self.kr_keys = sorted(self.kr_hangul, key=len, reverse=True)

    def match_line(self, text: str, lang: str = "eng") -> dict:
        """한 GKG 행의 텍스트 → {code: 매칭된 별칭}. 겹치는 별칭은 긴 것 우선.

        lang: 번역판 srclc(예: kor, eng, cat...) 또는 영문판 'eng'.
        """
        kor_row = (lang == "kor")   # srclc만 신뢰(재리뷰 P1: 본문 한글 포함으로 비한국어 행에 한국어 별칭이 열리지 않게)
        matches: dict[str, str] = {}
        low = text.lower()
        toks = [(m.group(0), m.start(), m.end()) for m in self.tok_re.finditer(low)]
        n = len(toks)
        cands = []
        for i in range(n):
            fl = self.en_first.get(toks[i][0])
            if fl:
                for key, cs in fl:
                    L = len(key)
                    if i + L <= n and all(toks[i + j][0] == key[j] for j in range(1, L)):
                        for c in cs:
                            if kor_row or lang == "eng" or self.other_ok.get((key, c), False):
                                cands.append((toks[i][1], toks[i + L - 1][2],
                                              self.en_alias.get((key, c), " ".join(key)), c))
            if kor_row:
                fl2 = self.kr_latin_first.get(toks[i][0])
                if fl2:
                    for key, cs in fl2:
                        L = len(key)
                        if i + L <= n and all(toks[i + j][0] == key[j] for j in range(1, L)):
                            for c in cs:
                                cands.append((toks[i][1], toks[i + L - 1][2],
                                              self.kr_latin_alias.get((key, c), " ".join(key)), c))
        # 한국어 별칭: 부분문자열(공백 제거 변형 포함), 긴 별칭 우선 — 대규모 정규식 대신 str.find 루프
        if kor_row and self.kr_keys:
            for a in self.kr_keys:
                start = 0
                while True:
                    i = text.find(a, start)
                    if i < 0:
                        break
                    e = i + len(a)
                    if _kr_boundary_ok(text, i, e):
                        for c in self.kr_hangul[a]:
                            cands.append((i, e, a, c))
                    start = i + 1
        cands.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
        taken = []
        for s, e, alias, c in cands:
            if not _span_conflict(s, e, taken):
                taken.append((s, e))
                if c not in matches:
                    matches[c] = alias
        return matches


# ------------------------------------------------------------------ URL 정규화·카운트
def canon_url(u: str) -> str:
    """기사 URL 정규화(URL distinct 카운트용): http/https 통일·호스트 소문자·www 제거·추적 파라미터/fragment/후행 '/' 제거."""
    if not u:
        return ""
    try:
        parts = urllib.parse.urlsplit(u.strip())
        host = (parts.hostname or "").lower()
        if host.startswith("www."):
            host = host[4:]
        if parts.port and ((parts.scheme == "http" and parts.port == 80) or (parts.scheme == "https" and parts.port == 443)):
            netloc = host
        else:
            netloc = host + (f":{parts.port}" if parts.port else "")
        path = parts.path.rstrip("/") or "/"
        q = [(k, v) for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
             if not k.lower().startswith(TRACKING_PARAMS)]
        q.sort()
        scheme = "https" if parts.scheme.lower() in ("", "http", "https") else parts.scheme.lower()
        return urllib.parse.urlunsplit((scheme, netloc, path,
                                        urllib.parse.urlencode(q), ""))
    except Exception:  # noqa: BLE001
        return u.strip()


def lang_category(kind: str, lang: str) -> str:
    if kind == "en":
        return "en"
    if lang == "kor":
        return "ko"
    return "other"


def aggregate_counts(rows) -> dict:
    """언급 행들 → {code: (n_en, n_ko, n_other, n_all, n_rows)}.

    rows: 리스트(RowColumns 11-튜플; 구형 9/10-튜플도 허용) 또는 dict.
    기사 수 = 정규화 URL distinct. n_all은 세 범주 합집합 distinct(이중 게재 1건 처리).
    """
    urls = defaultdict(lambda: {"en": set(), "ko": set(), "other": set()})
    nrows = Counter()
    for r in rows:
        if isinstance(r, dict):
            code = r["code"]
            cat = lang_category(r["kind"], r["lang"])
            url = canon_url(r.get("url", "") or "")
            if not url:
                url = f"__nourl__{r.get('ts', '')}:{r.get('source', '')}:{(r.get('title', '') or '')[:40]}:{r.get('alias', '')}"
        elif len(r) >= 11:
            # ROW_COLUMNS: (ts, day, kind, lang, code, source, url, tone, themes, title, alias)
            code = r[4]
            cat = lang_category(r[2], r[3])
            url = canon_url(r[6] or "")
            if not url:
                url = f"__nourl__{r[0]}:{r[5]}:{(r[9] or '')[:40]}:{r[10]}"
        else:
            # 구형: (ts, kind, lang, code, source, url, tone, themes, title[, alias])
            code = r[3]
            cat = lang_category(r[1], r[2])
            url = canon_url(r[5] or "")
            if not url:
                url = f"__nourl__{r[0]}:{r[4]}:{(r[8] or '')[:40]}"
        urls[code][cat].add(url)
        nrows[code] += 1
    out = {}
    for code, d in urls.items():
        allu = d["en"] | d["ko"] | d["other"]
        out[code] = (len(d["en"]), len(d["ko"]), len(d["other"]), len(allu), int(nrows[code]))
    return out


def _atomic_write_json(path: str, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def _write_table_atomic(table: pa.Table, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def mentions_table(rows) -> pa.Table:
    def col(i):
        return [r[i] for r in rows]
    return pa.table({
        "ts": pa.array(col(0), pa.string()),
        "day": pa.array(col(1), pa.string()),
        "kind": pa.array(col(2), pa.string()),
        "lang": pa.array(col(3), pa.string()),
        "code": pa.array(col(4), pa.string()),
        "source": pa.array(col(5), pa.string()),
        "url": pa.array(col(6), pa.string()),
        "tone": pa.array(col(7), pa.float64()),
        "themes": pa.array(col(8), pa.string()),
        "title": pa.array(col(9), pa.string()),
        "alias": pa.array(col(10), pa.string()),
    })


def counts_table(counts: dict) -> pa.Table:
    codes = sorted(counts)
    return pa.table({
        "code": pa.array(codes, pa.string()),
        "n_en": pa.array([counts[c][0] for c in codes], pa.int32()),
        "n_ko": pa.array([counts[c][1] for c in codes], pa.int32()),
        "n_other": pa.array([counts[c][2] for c in codes], pa.int32()),
        "n_all": pa.array([counts[c][3] for c in codes], pa.int32()),
        "n_rows": pa.array([counts[c][4] for c in codes], pa.int32()),
    })


def rebuild_counts_from_mentions(mentions_path: str, counts_path: str) -> dict:
    """저장된 mentions parquet에서 URL distinct 카운트를 다시 계산해 counts parquet로 저장."""
    if not os.path.exists(mentions_path):
        return {"rows": 0, "codes": 0}
    t = pq.read_table(mentions_path)
    d = t.to_pydict()
    n = t.num_rows
    rows = [{
        "ts": d["ts"][i], "kind": d["kind"][i], "lang": d["lang"][i], "code": d["code"][i],
        "source": d.get("source", [""] * n)[i] if "source" in d else "",
        "url": d["url"][i], "tone": d.get("tone", [None] * n)[i] if "tone" in d else None,
        "themes": "", "title": d.get("title", [""] * n)[i] if "title" in d else "",
        "alias": d.get("alias", [""] * n)[i] if "alias" in d else "",
    } for i in range(n)]
    counts = aggregate_counts(rows)
    _write_table_atomic(counts_table(counts), counts_path)
    return {"rows": n, "codes": len(counts)}


# ------------------------------------------------------------------ 마스터 리스트·다운로드
def _download_atomic(url: str, p: str):
    tmp = p + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, p)


def load_master_lists(ttl_hours: float = MASTERLIST_TTL_H, force: bool = False):
    """masterfilelist(영문·번역판) → day -> [(ts, kind)]. TTL 지나면 갱신(원자적 다운로드)."""
    en = os.path.join(CACHE, "masterfilelist.txt")
    tr = os.path.join(CACHE, "masterfilelist-translation.txt")
    for p in (en, tr):
        age_h = (time.time() - os.path.getmtime(p)) / 3600.0 if os.path.exists(p) else 1e9
        if force or age_h > ttl_hours:
            url = "https://data.gdeltproject.org/gdeltv2/" + os.path.basename(p)
            try:
                _download_atomic(url, p)
            except Exception:  # noqa: BLE001
                if not os.path.exists(p):
                    raise
                # 갱신 실패 시 기존 파일로 계속(다음 실행에서 재시도)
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


def is_http_404(err) -> bool:
    return bool(err) and ("HTTP Error 404" in str(err) or "404:" in str(err))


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
        except urllib.error.HTTPError as e:  # noqa: PERF203
            err = str(e)
            try:
                os.remove(p + ".part")
            except OSError:
                pass
            if e.code == 404:
                return p, 0, err   # 영구 결손 — 재시도 무의미
            time.sleep(1.0)
        except Exception as e:  # noqa: BLE001
            err = str(e)
            try:
                os.remove(p + ".part")
            except OSError:
                pass
            time.sleep(1.0)
    return p, 0, err


def parse_file(path: str, kind: str, matcher: Matcher, krpat: str, enpat: str):
    """zip 하나 → (mention rows, total_rows, ko_rows, err).

    반환하는 rows는 ROW_COLUMNS 순서 튜플:
      (ts, day, kind, lang, code, source, url, tone, themes, title, alias)
    카운트는 호출자가 rows에서 aggregate_counts로 계산한다(파일 단위 codes 집합 반환 금지).
    매칭 텍스트는 GKG 13/14(조직)·23(AllNames)·26(ExtrasXML)만 사용한다(매체·URL 제외).
    """
    try:
        with zipfile.ZipFile(path) as z:
            name = z.namelist()[0]
            with z.open(name) as fh:
                data = fh.read()
    except Exception as e:  # noqa: BLE001
        return [], 0, 0, str(e)
    total = data.count(b"\n")
    # 후보 추림: 한국어 별칭(부분문자열) + 영문·라틴 별칭(대소문자 무시)
    hits = {}
    r = subprocess.run(["grep", "-a", "-F", "-f", krpat], input=data, stdout=subprocess.PIPE)
    for ln in r.stdout.split(b"\n"):
        if ln:
            hits[ln] = 1
    r = subprocess.run(["grep", "-a", "-i", "-F", "-f", enpat], input=data, stdout=subprocess.PIPE)
    for ln in r.stdout.split(b"\n"):
        if ln:
            hits[ln] = 1
    rows = []
    ko = 0
    for ln in hits:
        s = ln.decode("utf-8", "ignore")
        cols = s.split("\t")
        if len(cols) < 27:
            continue
        ts = cols[1]
        lang = "eng"
        if cols[25]:
            lang = cols[25].split(";")[0].replace("srclc:", "") or "eng"
        # 매칭 텍스트: 조직(13·14)·전체개체명(23)·ExtrasXML/PAGE_TITLE(26)만 (매체 3·URL 4 제외)
        text = "\t".join((cols[13], cols[14], cols[23], cols[26]))
        matches = matcher.match_line(text, lang=lang)
        if not matches:
            continue
        if lang == "kor":
            ko += 1
        date = cols[1][:8] if len(cols[1]) >= 8 else ""
        try:
            tone = float(cols[15].split(",")[0])
        except Exception:  # noqa: BLE001
            tone = float("nan")
        src = cols[3]
        url = cols[4]
        themes = cols[8][:200]
        m = TITLE_RE.search(cols[26])
        title = html.unescape(m.group(1)).strip() if m else ""
        for c, alias in matches.items():
            rows.append((ts, date, kind, lang, c, src, url, tone, themes, title, alias))
    return rows, total, ko, None


def done_dir_for(args) -> str:
    return os.path.join(BACKFILL, "done_sample" if getattr(args, "sample_hours", "") else "done")


def missing_dir_for(args) -> str:
    return os.path.join(BACKFILL, "missing_sample" if getattr(args, "sample_hours", "") else "missing")


def tmp_root_for(args) -> str:
    # 표본·정밀 tmp 폴더 분리(서로 지우는 충돌 방지)
    return os.path.join(TMP, "sample" if getattr(args, "sample_hours", "") else "precise")


def process_day(day: str, files: list, matcher: Matcher, args, logf):
    """하루 처리. 반환: 완료 dict / 결손 dict / False(다음 실행 재시도) / None(이미 완료)."""
    tmp_day = os.path.join(tmp_root_for(args), day)
    os.makedirs(tmp_day, exist_ok=True)
    done_dir = done_dir_for(args)
    miss_dir = missing_dir_for(args)
    os.makedirs(done_dir, exist_ok=True)
    os.makedirs(miss_dir, exist_ok=True)
    done_marker = os.path.join(done_dir, f"{day}.ok")
    missing_marker = os.path.join(miss_dir, f"{day}.json")
    if os.path.exists(done_marker) or os.path.exists(missing_marker):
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
                    errors.append((futs[fu][0], futs[fu][1], err))
                else:
                    paths.append((p, futs[fu][1]))
            except Exception as e:  # noqa: BLE001
                errors.append((futs[fu][0], futs[fu][1], str(e)))
    if errors:
        permanent = [e for e in errors if is_http_404(e[2])]
        transient = [e for e in errors if not is_http_404(e[2])]
        if permanent and not transient:
            # 404 영구 결손: 결측일로 기록하고 재시도하지 않는다(패널 빌드에서 결측 처리)
            miss_list = sorted(f"{ts}{'.tr' if kind == 'tr' else ''}" for ts, kind, _ in permanent)
            _atomic_write_json(missing_marker, {
                "day": day, "reason": "gdelt_404", "n_expected": len(files),
                "n_present": len(files) - len(permanent), "n_missing": len(permanent),
                "missing_files": miss_list[:200],
                "sample_hours": getattr(args, "sample_hours", ""),
                "recorded_at": dt.datetime.now().isoformat(timespec="seconds"),
            })
            shutil.rmtree(tmp_day, ignore_errors=True)
            logf(f"[{day}] 404 missing files {len(permanent)}/{len(files)} → missing marker recorded")
            return {"day": day, "status": "missing", "missing_files": len(permanent),
                    "n_expected": len(files)}
        # 일시적 오류(또는 404+일시 오류 혼재): 완료 마커 없이 다음 실행 재시도
        logf(f"[{day}] download errors {len(errors)} (will retry next run): "
             f"{[(f'{ts}{kind}', e) for ts, kind, e in errors[:2]]}")
        return False
    # 2) 파싱 — 오류가 하나라도 있으면 이 날은 쓰지 않고 완료 마커도 찍지 않는다
    krpat = os.path.join(BACKFILL, "kr_alias.txt")
    enpat = os.path.join(BACKFILL, "en_alias.txt")
    all_rows = []
    total_rows = 0
    ko_rows = 0
    parse_errors = []
    with ThreadPoolExecutor(max_workers=args.parse_workers) as ex:
        futs = [ex.submit(parse_file, p, kind, matcher, krpat, enpat) for p, kind in paths]
        for fu in as_completed(futs):
            try:
                rows, total, ko, err = fu.result()
            except Exception as e:  # noqa: BLE001
                parse_errors.append(str(e))
                continue
            if err:
                parse_errors.append(err)
                continue
            total_rows += total
            ko_rows += ko
            all_rows.extend(rows)
    if parse_errors:
        # 깨진 파일은 지워 다음 실행에서 다시 받게 한다(정상 파일은 tmp에 남겨 재사용)
        for p, _ in paths:
            try:
                with zipfile.ZipFile(p) as z:
                    z.namelist()
            except Exception:  # noqa: BLE001
                try:
                    os.remove(p)
                except OSError:
                    pass
        logf(f"[{day}] parse errors {len(parse_errors)} (no done marker, will retry): {parse_errors[:2]}")
        return False
    counts = aggregate_counts(all_rows)
    # 3) 쓰기 (원자적) — 표본 스캔은 별도 폴더(mentions_sample/counts_sample)에
    suff = "_sample" if getattr(args, "sample_hours", "") else ""
    mdir = os.path.join(BACKFILL, "mentions" + suff)
    cdir = os.path.join(BACKFILL, "counts" + suff)
    _write_table_atomic(mentions_table(all_rows), os.path.join(mdir, f"{day}.parquet"))
    _write_table_atomic(counts_table(counts), os.path.join(cdir, f"{day}.parquet"))
    # 4) 원본 삭제 + 완료 마커(원자적)
    shutil.rmtree(tmp_day, ignore_errors=True)
    _atomic_write_json(done_marker, {
        "day": day, "files": len(paths), "n_expected": len(files),
        "coverage": round(len(paths) / len(files), 4) if files else 1.0,
        "total_gkg_rows": total_rows, "ko_rows": ko_rows,
        "mention_rows": len(all_rows), "matched_codes": len(counts),
        "sample_hours": getattr(args, "sample_hours", ""), "schema_version": SCHEMA_VERSION,
    })
    return {"day": day, "status": "done", "files": len(paths), "total_gkg_rows": total_rows,
            "ko_rows": ko_rows, "mention_rows": len(all_rows), "matched_codes": len(counts)}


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
    ap.add_argument("--masterlist-ttl-h", type=float, default=MASTERLIST_TTL_H,
                    help="masterfilelist 캐시 TTL(시간). 지나면 자동 갱신")
    ap.add_argument("--refresh-masterlists", action="store_true", help="masterfilelist 강제 갱신")
    ap.add_argument("--log", default=os.path.join(ROOT, "logs", "news_backfill.log"))
    a = ap.parse_args()
    if a.prepare_names:
        build_names()
        return
    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    logf = lambda m: print(f"{dt.datetime.now().strftime('%H:%M:%S')} {m}", flush=True)
    alias_map = json.load(open(os.path.join(BACKFILL, "alias_map.json"), encoding="utf-8"))
    matcher = Matcher(alias_map)
    by_day = load_master_lists(ttl_hours=a.masterlist_ttl_h, force=a.refresh_masterlists)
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
        _atomic_write_json(os.path.join(BACKFILL, "sample_config.json"), {
            "sample_hours": a.sample_hours,
            "files_per_day": len(by_day.get(days[0], [])) if days else 0,
            "note": "시간대 표본 스캔: 이 시각(UTC)의 15분 파일만 처리. "
                    "일별 카운트를 ×24로 확대하지 않는다(스케일 비선형·분산 폭발). 표본과 정밀을 섞지 않는다.",
            "schema_version": SCHEMA_VERSION,
        })
    si, sn = (int(x) for x in a.shard.split("/"))
    done_dir = done_dir_for(a)
    miss_dir = missing_dir_for(a)
    pending = [d for d in days
               if not os.path.exists(os.path.join(done_dir, f"{d}.ok"))
               and not os.path.exists(os.path.join(miss_dir, f"{d}.json"))]
    if sn > 1:
        all_days = days
        pending = [d for d in pending if all_days.index(d) % sn == si]
    if a.max_days:
        pending = pending[: a.max_days]
    logf(f"days in range={len(days)} pending={len(pending)} first={pending[:1]} last={pending[-1:]}")
    t0 = time.time()
    done = 0
    missing = 0
    for day in pending:
        if a.max_seconds and (time.time() - t0) > a.max_seconds:
            logf(f"time budget reached ({time.time()-t0:.0f}s) - stop before {day}")
            break
        r = process_day(day, by_day[day], matcher, a, logf)
        if isinstance(r, dict) and r.get("status") == "done":
            done += 1
            logf(f"[{r['day']}] files={r['files']} rows={r['total_gkg_rows']} ko_rows={r['ko_rows']} "
                 f"mentions={r['mention_rows']} codes={r['matched_codes']} "
                 f"elapsed={time.time()-t0:.0f}s done={done}/{len(pending)}")
            _atomic_write_json(os.path.join(BACKFILL, f"progress_s{si}_of_{sn}.json"), {
                "updated": dt.datetime.now().isoformat(timespec="seconds"),
                "shard": f"{si}/{sn}", "last_day": day, "done_this_run": done,
                "missing_this_run": missing, "pending_total": len(pending),
                "elapsed_s": round(time.time() - t0, 1),
                "sample_hours": a.sample_hours, "schema_version": SCHEMA_VERSION,
            })
        elif isinstance(r, dict) and r.get("status") == "missing":
            missing += 1
            logf(f"[{day}] missing recorded (404 {r['missing_files']}/{r['n_expected']} files) "
                 f"missing={missing} elapsed={time.time()-t0:.0f}s")
        elif r is False:
            logf(f"[{day}] failed - will retry next run")
        else:
            logf(f"[{day}] skipped ({r})")
    logf(f"finished run: done={done} missing={missing} elapsed={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
