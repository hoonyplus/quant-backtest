"""단위 테스트: v7 뉴스 파이프라인 Muse PR #10 리뷰(P0·P1) 반영 검증.

검증 항목:
  (1) URL 정규화(canon_url) — www·후행 '/'·추적 파라미터·fragment 제거, 기사 ID 쿼리는 유지
  (2) 기사 수 카운트(aggregate_counts) — URL distinct, en/ko/other 분리, 영문판·번역판 같은 URL 이중 게재 1건
  (3) 별칭 매칭 — 한국어 경계 규칙(삼성전자서비스 오탐 차단), 언어 제한(SBS 영문 오탐 차단, OCI 카탈루냐어 차단),
      현대차 영문 HYUNDAI MOTOR, PARADISE 차단, 비한국어 번역판 다중 토큰만 허용
  (4) RSS 검색어 — `when:1d` 연산자
  (5) 라이브 last_ts — 실패 파일을 만나면 그 직전 성공 ts까지만 연속 전진
  (6) DataLab ratio 정규화 — bench_ratio 미세값 결측
  (7) process_day — 파싱 오류 시 완료 마커 없음·재시도, 404 영구 결손일 missing 마커, 정상일 카운트 URL distinct
  (8) (캐시가 있으면) build_names 결과 — 005380 HYUNDAI MOTOR, 2글자 한국어 종목 kr_alias=false 표시
실행: python3 tests/test_v7_news_pipeline.py
"""
import importlib.util
import json
import os
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import pyarrow.parquet as pq  # noqa: E402


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


BF = _load("v7_backfill_80", "80_v7_gdelt_gkg_backfill.py")
LIVE = _load("v7_live_82", "82_v7_news_live_collect.py")


def _row(ts, kind, lang, code, url, alias="", src="src", title=""):
    return (ts, ts[:8], kind, lang, code, src, url, 0.0, "", title, alias)


# ---------------------------------------------------------------- (1) URL
def test_canon_url():
    a = BF.canon_url("http://www.Example.com/news/1/?utm_source=x&id=7#frag")
    b = BF.canon_url("https://example.com/news/1?id=7")
    assert a == b == "https://example.com/news/1?id=7", (a, b)
    # 기사 ID 쿼리는 유지(다른 기사와 합치지 않는다)
    assert BF.canon_url("http://x.com/a?ud=1") != BF.canon_url("http://x.com/a?ud=2")
    # 추적 파라미터만 다르면 같은 기사
    assert BF.canon_url("http://x.com/a?id=1&fbclid=abc") == BF.canon_url("http://x.com/a?id=1")
    assert BF.canon_url("") == ""


# ---------------------------------------------------------------- (2) 카운트
def test_aggregate_counts_url_distinct():
    rows = [
        _row("20150219001500", "en", "eng", "005930", "http://www.reuters.com/a?utm_source=x"),
        _row("20150219001500", "en", "eng", "005930", "http://reuters.com/a/"),            # 같은 URL 변형
        _row("20150219004500", "en", "eng", "005930", "http://reuters.com/b"),
        _row("20150219001500", "tr", "kor", "005930", "http://reuters.com/a"),             # 영문판·번역판 이중 게재 → n_all 1건
        _row("20150219001500", "tr", "kor", "005930", "http://www.hani.co.kr/1"),
        _row("20150219001500", "tr", "fra", "005930", "http://lemonde.fr/1"),              # other
        _row("20150219001500", "tr", "jpn", "000270", "http://nikkei.com/1"),
    ]
    c = BF.aggregate_counts(rows)
    n_en, n_ko, n_other, n_all, n_rows = c["005930"]
    assert n_en == 2, c["005930"]            # reuters a, b (변형 합침)
    assert n_ko == 2, c["005930"]            # reuters a(중복), hani 1
    assert n_other == 1, c["005930"]
    assert n_all == 4, c["005930"]           # a, b, hani, lemonde (reuters a 이중 게재 1건)
    assert n_rows == 6, c["005930"]
    assert c["000270"] == (0, 0, 1, 1, 1), c["000270"]


# ---------------------------------------------------------------- (3) 별칭
def _test_alias_map():
    return {
        "005930": {"kr": ["삼성전자"], "en": ["SAMSUNG ELECTRONICS"], "name": "삼성전자"},
        "005380": {"kr": ["현대차", "현대자동차"], "en": ["HYUNDAI MOTOR"], "name": "현대차"},
        "034120": {"kr": ["SBS"], "en": ["SEOUL BROADCASTING SYSTEM"], "name": "SBS"},
        "456040": {"kr": ["OCI"], "en": ["OCI"], "name": "OCI"},
        "034230": {"kr": ["파라다이스"], "en": [], "name": "파라다이스"},
        "015760": {"kr": ["한국전력"], "en": ["KOREA ELECTRIC POWER"], "name": "한국전력"},
        "066570": {"kr": ["LG전자"], "en": ["LG ELECTRONICS"], "name": "LG전자"},
    }


def test_korean_boundary():
    m = BF.Matcher(_test_alias_map())
    assert "005930" in m.match_line("삼성전자는 4분기 실적을 발표했다", "kor")
    assert "005930" in m.match_line("삼성전자의 주가", "kor")
    assert "005930" in m.match_line("삼성전자 주가 급등", "kor")
    assert "005930" in m.match_line("삼성전자(주)", "kor")
    # 오탐 차단: 계열사·타사명(부분문자열)
    assert "005930" not in m.match_line("삼성전자서비스가 수리비를 받았다", "kor")
    assert "005930" not in m.match_line("삼성전자판매 매장", "kor")
    assert "005930" not in m.match_line("미삼성전자", "kor")
    assert "005930" not in m.match_line("삼성전자가전", "kor")
    # 정상 허용: 조사·공사·그룹·주가 접미사
    assert "015760" in m.match_line("한국전력공사는 요금을 올렸다", "kor")
    assert "015760" in m.match_line("한국전력의 실적", "kor")
    assert "005380" in m.match_line("현대자동차그룹 발표", "kor")
    assert "066570" not in m.match_line("LG전자서비스 센터", "kor")
    assert "066570" in m.match_line("LG전자 실적", "kor")


def test_language_rules():
    m = BF.Matcher(_test_alias_map())
    # SBS: 한국어 행에서는 kr 별칭으로 매칭, 영문 행에서는 호주 SBS 오탐 차단
    assert "034120" in m.match_line("SBS 뉴스 보도", "kor")
    assert "034120" not in m.match_line("SBS News Australia", "eng")
    # OCI: 카탈루냐어 'oci'(여가) 오탐 차단, 한국어 행에서는 매칭
    assert "456040" in m.match_line("OCI 실적 발표", "kor")
    assert "456040" not in m.match_line("oci i cultura", "cat")
    # 영문 다중 토큰은 비한국어 번역판에서도 허용
    assert "005930" in m.match_line("Samsung Electronics a annoncé", "fra")
    # 영문 단일 토큰 OCI는 eng 행에서만
    assert "456040" in m.match_line("OCI announced results", "eng")
    # 현대차 영문은 HYUNDAI MOTOR — Hyundai Corporation(011760 현대코퍼레이션)과 혼동 금지
    assert "005380" in m.match_line("Hyundai Motor rose 2%", "eng")
    assert "005380" not in m.match_line("Hyundai Corporation signed a deal", "eng")
    # 한국어 행에서 영문 별칭 매칭
    assert "005930" in m.match_line("Samsung Electronics Korea", "kor")


def test_blocked_words():
    # build_names의 _en_alias_usable: PARADISE 등 흔한 영단어·일반명사 차단
    for w in ("PARADISE", "HANDSOME", "VIVIEN", "NEXEN", "LOTTE", "S-1", "HYUNDAI"):
        assert not BF._en_alias_usable(w), w
    assert BF._en_alias_usable("HYUNDAI MOTOR")
    assert BF._en_alias_usable("SAMSUNG ELECTRONICS")


def test_shared_alias_multi_code():
    # 같은 별칭을 공유하는 복수 종목(예: OCI홀딩스/OCI)은 같은 span에서 둘 다 기록돼야 한다(재리뷰 P0-2)
    am = {
        "456040": {"kr": ["OCI홀딩스", "OCI"], "en": ["OCI"], "name": "OCI홀딩스"},
        "010060": {"kr": ["OCI홀딩스", "OCI"], "en": ["OCI"], "name": "OCI"},
    }
    m = BF.Matcher(am)
    res = m.match_line("OCI announced a merger", "eng")
    assert set(res) == {"456040", "010060"}, res
    res2 = m.match_line("OCI홀딩스 실적 발표", "kor")
    assert set(res2) == {"456040", "010060"}, res2
    res3 = m.match_line("OCI 실적 발표", "kor")
    assert set(res3) == {"456040", "010060"}, res3
    # 겹치는 다른 span은 여전히 긴 별칭 우선
    m2 = BF.Matcher({
        "A": {"kr": [], "en": ["SAMSUNG ELECTRONICS"], "name": "A"},
        "B": {"kr": [], "en": ["SAMSUNG"], "name": "B"},
    })
    r3 = m2.match_line("Samsung Electronics rose", "eng")
    assert "A" in r3 and "B" not in r3, r3


def test_korean_alias_only_in_kor_lang():
    m = BF.Matcher(_test_alias_map())
    assert "005930" in m.match_line("삼성전자 실적", "kor")
    # srclc가 한국어가 아니면 본문에 한글이 섞여도 한국어 별칭을 매칭하지 않는다(재리뷰 P1)
    assert "005930" not in m.match_line("삼성전자 실적", "fra")
    assert "005930" not in m.match_line("삼성전자 실적", "eng")


def test_live_ts_parse_failure_not_overwritten():
    # 한쪽 kind(en) 파싱 실패, 다른 쪽(tr) 성공 → ts는 실패여야 한다(재리뷰 P0-1)
    ts = "20261224041500"
    parsed_ok = {(ts, "tr")}
    assert LIVE.ts_ok_for(ts, ["en", "tr"], parsed_ok, {ts}) is False
    # 파싱 실패 집합이 비어 있어도 en이 parsed_ok에 없으면 실패
    assert LIVE.ts_ok_for(ts, ["en", "tr"], parsed_ok, set()) is False
    # 둘 다 성공 → True
    parsed_ok.update({(ts, "en")})
    assert LIVE.ts_ok_for(ts, ["en", "tr"], parsed_ok, set()) is True


def test_live_404_grace():
    import datetime as _dt
    ts = "20261224040000"
    now = _dt.datetime(2026, 12, 25, 5, 0)
    assert LIVE.permanent_missing_ts(ts, ["HTTP Error 404: Not Found"], now, 24.0) is True
    assert LIVE.permanent_missing_ts(ts, ["HTTP Error 404: Not Found"], _dt.datetime(2026, 12, 24, 5, 0), 24.0) is False
    assert LIVE.permanent_missing_ts(ts, ["HTTP Error 500"], now, 24.0) is False
    assert LIVE.permanent_missing_ts(ts, [None], now, 24.0) is False
    # 한쪽 kind만 404, 다른 쪽은 성공 다운로드여도 그 ts는 결국 불완전 → 유예 후 결손 처리
    assert LIVE.permanent_missing_ts(ts, ["HTTP Error 404: Not Found", None], now, 24.0) is True


# ---------------------------------------------------------------- (4) RSS
def test_rss_query():
    q = LIVE.build_rss_query('"삼성전자"', "1d")
    assert q == '"삼성전자" when:1d', q
    assert LIVE.build_rss_query("Hyundai Motor", "7d") == '"Hyundai Motor" when:7d'
    try:
        LIVE.build_rss_query("x", "1d 바보")
        raise AssertionError("invalid when must raise")
    except ValueError:
        pass


# ---------------------------------------------------------------- (5) last_ts 연속 전진
def test_last_ts_contiguous():
    last = "20261224040000"
    new, failed = LIVE.compute_last_ts_advance(last, [
        ("20261224041500", True), ("20261224043000", False),
        ("20261224044500", True), ("20261224050000", True)])
    assert new == "20261224041500" and failed == "20261224043000", (new, failed)
    # 첫 파일부터 실패 → 전진 없음
    new, failed = LIVE.compute_last_ts_advance(last, [("20261224041500", False)])
    assert new == last and failed == "20261224041500"
    # 모두 성공 → 끝까지
    new, failed = LIVE.compute_last_ts_advance(last, [("20261224041500", True), ("20261224043000", True)])
    assert new == "20261224043000" and failed is None
    # 이미 지난 ts는 무시
    new, failed = LIVE.compute_last_ts_advance("20261224043000", [("20261224041500", False), ("20261224044500", True)])
    assert new == "20261224044500" and failed is None


# ---------------------------------------------------------------- (6) DataLab
def test_datalab_norm_ratio():
    assert LIVE.norm_ratio(10, 20) == 0.5
    assert LIVE.norm_ratio(10, 4.9) is None
    assert LIVE.norm_ratio(10, 0) is None
    assert LIVE.norm_ratio(None, 20) is None
    assert LIVE.norm_ratio(0, 20) == 0.0


# ---------------------------------------------------------------- (7) process_day
def _make_patches(tmp: Path):
    bf = BF
    old = {k: getattr(bf, k) for k in ("BACKFILL", "TMP", "download_one", "parse_file")}
    bf.BACKFILL = str(tmp / "backfill")
    bf.TMP = str(tmp / "tmp")
    os.makedirs(bf.BACKFILL, exist_ok=True)
    for fn in ("kr_alias.txt", "en_alias.txt"):
        with open(os.path.join(bf.BACKFILL, fn), "w", encoding="utf-8") as f:
            f.write("")
    return old


def _restore(old):
    for k, v in old.items():
        setattr(BF, k, v)


def test_process_day_parse_error_and_404():
    args = types.SimpleNamespace(sample_hours="", workers_per_day_dl=1, parse_workers=1)
    log = lambda m: None
    files = [("20150219000000", "en"), ("20150219000000", "tr")]

    # (a) 파싱 오류 → 완료 마커 없음, 재시도
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        old = _make_patches(tmp)
        try:
            def dl_ok(ts, kind, out_dir):
                p = os.path.join(out_dir, f"{ts}.{kind}.zip")
                os.makedirs(out_dir, exist_ok=True)
                with open(p, "wb") as f:
                    f.write(b"x" * 2000)
                return p, 2000, None
            BF.download_one = dl_ok
            BF.parse_file = lambda p, kind, m, kp, ep: ([], 0, 0, "BadZipFile: broken")
            r = BF.process_day("20150219", files, None, args, log)
            assert r is False
            assert not os.path.exists(os.path.join(BF.BACKFILL, "done", "20150219.ok"))
            assert not os.path.exists(os.path.join(BF.BACKFILL, "counts", "20150219.parquet"))
            # (b) 정상 파싱 → 마커·카운트(URL distinct)
            rows = [
                (("20150219000000", "20150219", "en", "eng", "005930", "s", "http://a.com/1?utm_source=x",
                  0.1, "", "t", "SAMSUNG ELECTRONICS")),
                (("20150219000000", "20150219", "tr", "kor", "005930", "s", "http://a.com/1",
                  0.2, "", "t", "삼성전자")),
                (("20150219000000", "20150219", "tr", "kor", "005930", "s", "http://b.com/2",
                  0.3, "", "t", "삼성전자")),
            ]
            BF.parse_file = lambda p, kind, m, kp, ep: ([rows[0]] if kind == "en" else rows[1:], 10, 1, None)
            r = BF.process_day("20150219", files, None, args, log)
            assert isinstance(r, dict) and r["status"] == "done", r
            assert os.path.exists(os.path.join(BF.BACKFILL, "done", "20150219.ok"))
            ct = pq.read_table(os.path.join(BF.BACKFILL, "counts", "20150219.parquet")).to_pylist()
            assert len(ct) == 1 and ct[0]["code"] == "005930", ct
            assert ct[0]["n_en"] == 1 and ct[0]["n_ko"] == 2 and ct[0]["n_all"] == 2, ct  # a.com/1 이중 게재 1건
            mt = pq.read_table(os.path.join(BF.BACKFILL, "mentions", "20150219.parquet"))
            assert "alias" in mt.column_names and mt.num_rows == 3

            # (c) 404 영구 결손 → missing 마커(재시도 안 함), done 마커 없음
            BF.download_one = lambda ts, kind, out_dir: (os.path.join(out_dir, "x"), 0, "HTTP Error 404: Not Found")
            r2 = BF.process_day("20150220", files, None, args, log)
            assert isinstance(r2, dict) and r2["status"] == "missing", r2
            assert os.path.exists(os.path.join(BF.BACKFILL, "missing", "20150220.json"))
            assert not os.path.exists(os.path.join(BF.BACKFILL, "done", "20150220.ok"))
            # 다시 부르면 이미 missing이라 None
            assert BF.process_day("20150220", files, None, args, log) is None
        finally:
            _restore(old)


# ---------------------------------------------------------------- (8) 캐시 산출물
def test_alias_cache_if_present():
    am_p = ROOT / "cache" / "news" / "backfill" / "alias_map.json"
    st_p = ROOT / "cache" / "news" / "backfill" / "alias_status.json"
    if not am_p.exists():
        print("  (skip: alias_map.json 캐시 없음)")
        return
    am = json.load(open(am_p, encoding="utf-8"))
    assert am["005380"]["en"] == ["HYUNDAI MOTOR"], am["005380"]
    assert "현대자동차" in am["005380"]["kr"]
    if st_p.exists():
        st = json.load(open(st_p, encoding="utf-8"))
        assert st["000270"]["kr_alias"] is False and st["000270"]["kr_missing_reason"]
        assert st["005930"]["kr_alias"] is True and st["005930"]["en_alias"] is True


def main():
    tests = [
        test_canon_url, test_aggregate_counts_url_distinct, test_korean_boundary, test_language_rules,
        test_blocked_words, test_shared_alias_multi_code, test_korean_alias_only_in_kor_lang,
        test_live_ts_parse_failure_not_overwritten, test_live_404_grace,
        test_rss_query, test_last_ts_contiguous, test_datalab_norm_ratio,
        test_process_day_parse_error_and_404, test_alias_cache_if_present,
    ]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"ALL PASS ({len(tests)} tests)")


if __name__ == "__main__":
    main()
