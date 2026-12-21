# v4 R11 사전등록 — 동결 후보 강건성: 유니버스 150/250·밴드 0.1/0.3·partial 0.8 (2026-12-22 00:25 KST)

- **교체 후보 아님(기록 전용)** — FINAL_cap30_fix(strict30)의 강건성 확인. 더 좋은 수치가 나와도 교체하지 않는다. 새 변형 5개는 DSR N에 누적.
1. **Univ150**: 유니버스 rank_mcap ≤ 150 (기준 200), CAPclean_top100·스크린·틸트 동일.
2. **Univ250**: rank_mcap ≤ 250.
3. **Band01**: 밴드 relative 0.1 (기준 0.2), band_abs 0.0005.
4. **Band03**: 밴드 relative 0.3.
5. **Partial08**: 리밸런스 부분조정 partial 0.8 (기준 1.0).
- 전부 strict cap30, 비용·세금·REG_G 동일. `scripts/55_v4_r11.py`, `results/v4_r11_table.csv`, `v4_r11_preregistration.md`
