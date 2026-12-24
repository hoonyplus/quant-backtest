#!/usr/bin/env bash
# GDELT GKG 전 기간 백필(2015-02-18~2026-12-24) 4개 샤드 병렬 실행
# 사용: bash scripts/81_v7_backfill_launch.sh [n_shards]
set -u
N=${1:-4}
cd "$(dirname "$0")/.."
mkdir -p logs
for i in $(seq 0 $((N-1))); do
  nohup python3 -u scripts/80_v7_gdelt_gkg_backfill.py \
    --start 20150218 --end 20261224 --shard "${i}/${N}" \
    --workers-per-day-dl 8 --parse-workers 2 \
    > "logs/news_backfill_shard${i}.log" 2>&1 &
  echo $! > "logs/news_backfill_shard${i}.pid"
  echo "started shard ${i}/${N} pid $(cat logs/news_backfill_shard${i}.pid)"
done
