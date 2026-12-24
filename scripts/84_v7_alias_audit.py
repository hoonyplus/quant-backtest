#!/usr/bin/env python3
"""v7 뉴스 피처 — 별칭 매칭 감사 리포트(종목별 매칭 건수 상위/하위 + 별칭 상태).

Muse PR #10 리뷰 P1: "별칭별 매칭 건수 상위/하위를 뽑아 눈으로 감사하는 단계가 없습니다.
mentions에 매칭된 별칭 컬럼도 없어 사후 감사가 불가능합니다."
  - 종목별 n_rows / n_all(URL distinct) / n_en / n_ko / n_other, 사용된 별칭(새 mentions의 alias 컬럼이 있으면 최빈값)
  - alias_status.json 기준 kr_alias/en_alias 가능 여부 → 2글자 한국어 종목은 '결측 대상' 플래그
  - 상위/하위 종목을 CSV로 저장(results/v7_news_alias_audit_*.csv)하고 콘솔에 요약 출력

사용:
  python3 scripts/84_v7_alias_audit.py --mode sample
  python3 scripts/84_v7_alias_audit.py --mode precise
"""
from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import json
import os
from collections import Counter, defaultdict

import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKFILL = os.path.join(ROOT, "cache", "news", "backfill")
LIVE = os.path.join(ROOT, "data", "news_live")
RESULTS = os.path.join(ROOT, "results")


def load_bf():
    p = os.path.join(ROOT, "scripts", "80_v7_gdelt_gkg_backfill.py")
    spec = importlib.util.spec_from_file_location("v7_backfill_84", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="sample", choices=["sample", "precise", "live"])
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    bf = load_bf()
    if a.mode == "sample":
        mdir = os.path.join(BACKFILL, "mentions_sample")
        default_out = os.path.join(RESULTS, "v7_news_alias_audit_sample.csv")
    elif a.mode == "precise":
        mdir = os.path.join(BACKFILL, "mentions")
        default_out = os.path.join(RESULTS, "v7_news_alias_audit_precise.csv")
    else:
        mdir = os.path.join(LIVE, "mentions")
        default_out = os.path.join(RESULTS, "v7_news_alias_audit_live.csv")
    out_path = a.out or default_out
    alias_map = json.load(open(os.path.join(BACKFILL, "alias_map.json"), encoding="utf-8"))
    st_path = os.path.join(BACKFILL, "alias_status.json")
    status = json.load(open(st_path, encoding="utf-8")) if os.path.exists(st_path) else {}

    agg = defaultdict(lambda: {"en": set(), "ko": set(), "other": set(), "rows": 0, "aliases": Counter()})
    files = sorted(glob.glob(os.path.join(mdir, "*.parquet")))
    days_with_alias = 0
    for f in files:
        t = pq.read_table(f)
        d = t.to_pydict()
        n = t.num_rows
        has_alias = "alias" in d
        if has_alias and n:
            days_with_alias += 1
        for i in range(n):
            code = d["code"][i]
            cat = bf.lang_category(d["kind"][i], d["lang"][i])
            url = bf.canon_url(d["url"][i] or "") or f"__nourl__{d['ts'][i]}:{key_url(i, d)}"
            e = agg[code]
            e[cat].add(url)
            e["rows"] += 1
            if has_alias:
                al = d["alias"][i]
                if al:
                    e["aliases"][al] += 1

    rows_out = []
    for code, v in agg.items():
        st = status.get(code, {})
        al = alias_map.get(code, {})
        top_alias = v["aliases"].most_common(1)[0][0] if v["aliases"] else ""
        n_all = len(v["en"] | v["ko"] | v["other"])
        flags = []
        if st and not st.get("kr_alias", True):
            flags.append(st.get("kr_missing_reason") or "kr_alias_missing")
        if not st:
            flags.append("not_in_alias_status")
        rows_out.append({
            "code": code, "name": al.get("name", st.get("name", "")),
            "n_rows": v["rows"], "n_all": n_all, "n_en": len(v["en"]), "n_ko": len(v["ko"]),
            "n_other": len(v["other"]),
            "kr_alias_ok": st.get("kr_alias", ""), "en_alias_ok": st.get("en_alias", ""),
            "matched_alias_top": top_alias,
            "kr_aliases": ";".join(al.get("kr", [])), "en_aliases": ";".join(al.get("en", [])),
            "flags": ";".join(flags),
        })
    rows_out.sort(key=lambda r: (-r["n_all"], -r["n_rows"], r["code"]))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()) if rows_out else ["code"])
        w.writeheader()
        w.writerows(rows_out)
    all_codes = [c for c in alias_map if not any(r["code"] == c for r in rows_out)]
    n_kr_missing = sum(1 for v in status.values() if not v.get("kr_alias", True))
    print(f"[alias-audit:{a.mode}] days={len(files)} days_with_alias_col={days_with_alias} "
          f"mentioned_codes={len(rows_out)} zero_mention_codes={len(all_codes)} "
          f"alias_status_kr_missing={n_kr_missing}")
    print("  TOP15 n_all:", [(r["code"], r["name"], r["n_all"], r["n_en"], r["n_ko"], r["n_other"])
                             for r in rows_out[:15]])
    print("  BOTTOM10(>0):", [(r["code"], r["name"], r["n_all"], r["flags"])
                              for r in rows_out[-10:]])
    print(f"  saved: {out_path}")


def key_url(i, d):
    return f"{d.get('source', [''] * (i + 1))[i] if 'source' in d else ''}:{d.get('title', [''] * (i + 1))[i][:30] if 'title' in d else ''}"


if __name__ == "__main__":
    main()
