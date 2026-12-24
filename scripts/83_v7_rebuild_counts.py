#!/usr/bin/env python3
"""v7 뉴스 피처 — 저장된 mentions parquet에서 counts(URL distinct)를 재구축한다.

왜 필요한가 (Muse PR #10 리뷰 P0-1·P0-2)
  기존 counts는 parse_file이 파일 단위 codes 집합을 반환해 "그 종목이 언급된 15분 파일 수"를
  기사 수로 셌고, 영문/한국어/기타 분리도 없었으며, 같은 기사를 영문판·번역판에 중복 게재하면 2건으로 셌다.
  mentions에는 ts·kind·lang·code·url·tone이 남아 있으므로, counts를 mentions에서
  정규화 URL distinct 기준으로 다시 계산한다.
  - 컬럼: code, n_en, n_ko, n_other, n_all(=세 범주 URL 합집합 distinct), n_rows(원시 행 수)
  - 같은 날짜 파일은 덮어쓴다(원자적 쓰기).

사용:
  python3 scripts/83_v7_rebuild_counts.py --mode all      # 표본 + 정밀 + 라이브
  python3 scripts/83_v7_rebuild_counts.py --mode sample   # counts_sample만
  python3 scripts/83_v7_rebuild_counts.py --mode live     # data/news_live/{mentions→counts}
  (--dry-run: 쓰지 않고 요약만 출력)
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import sys
from collections import Counter

import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKFILL = os.path.join(ROOT, "cache", "news", "backfill")
LIVE = os.path.join(ROOT, "data", "news_live")


def load_bf():
    p = os.path.join(ROOT, "scripts", "80_v7_gdelt_gkg_backfill.py")
    spec = importlib.util.spec_from_file_location("v7_backfill_83", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def summarize_dir(mentions_dir: str, counts_dir: str, bf, dry_run: bool = False, label: str = ""):
    files = sorted(glob.glob(os.path.join(mentions_dir, "*.parquet")))
    alias_map = {}
    am_path = os.path.join(BACKFILL, "alias_map.json")
    if os.path.exists(am_path):
        alias_map = json.load(open(am_path, encoding="utf-8"))
    tot_rows = 0
    tot_urls = 0
    tok = Counter()
    days = 0
    for f in files:
        day = os.path.basename(f).replace(".parquet", "")
        t = pq.read_table(f)
        d = t.to_pydict()
        n = t.num_rows
        rows = [{
            "ts": d["ts"][i], "kind": d["kind"][i], "lang": d["lang"][i], "code": d["code"][i],
            "source": d.get("source", [""] * n)[i] if "source" in d else "",
            "url": d["url"][i], "tone": None, "themes": "", "title": "",
            "alias": d.get("alias", [""] * n)[i] if "alias" in d else "",
        } for i in range(n)]
        counts = bf.aggregate_counts(rows)
        tot_rows += n
        days += 1
        for c, v in counts.items():
            tok[c] += v[3]
            tot_urls += v[3]
        if not dry_run:
            bf._write_table_atomic(bf.counts_table(counts),
                                   os.path.join(counts_dir, f"{day}.parquet"))
    top = [(c, alias_map.get(c, {}).get("name", "?"), n) for c, n in tok.most_common(10)]
    print(f"[{label}] days={days} mention_rows={tot_rows} total_n_all={tot_urls} codes={len(tok)}")
    print(f"  top10(n_all): {top}")
    return {"days": days, "mention_rows": tot_rows, "total_n_all": tot_urls, "codes": len(tok),
            "top10": top}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["all", "sample", "precise", "live"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    bf = load_bf()
    out = {}
    if a.mode in ("all", "precise"):
        out["precise"] = summarize_dir(os.path.join(BACKFILL, "mentions"),
                                       os.path.join(BACKFILL, "counts"), bf, a.dry_run, "precise")
    if a.mode in ("all", "sample"):
        out["sample"] = summarize_dir(os.path.join(BACKFILL, "mentions_sample"),
                                      os.path.join(BACKFILL, "counts_sample"), bf, a.dry_run, "sample")
    if a.mode in ("all", "live"):
        out["live"] = summarize_dir(os.path.join(LIVE, "mentions"),
                                    os.path.join(LIVE, "counts"), bf, a.dry_run, "live")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "top10"} for k, v in out.items()},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
