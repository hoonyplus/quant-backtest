# v4 R5 사전등록 — 상한 구현 감사(버그 수정 후 재검증) 및 최종 후보 결정 (2026-12-22 00:00 KST, Muse 합의)

## 배경 (버그)
- v4 R4에서 `scripts/engine_v2._cap_weights`(단일종목 상한)의 루프가 무력화된 것을 발견.
  `capped`가 전부 False로 시작 → 첫 반복의 `w[capped]`가 빈 Series → `excess.sum()==0` → 즉시 break →
  `clip(upper=cap)` 후 `w/w.sum()` 재정규화만 수행. 결과: v3의 "cap30"은 실제 상한이 아니라 **soft cap**(실효 최대 39.9%, 사전 최대 비중 54.5%, 68회 중 37회 발동)이었다.
- 수정: `_cap_weights`를 상한 초과 종목 고정 + 초과분 비례 재분배 반복(수렴까지, 합=1, 모든 비중 ≤ cap 보장)으로 재작성.
  단위 테스트 `tests/test_cap_weights.py` 추가(재발 방지). cap이 수학적으로 불가한 경우(종목수 × cap < 1)만 균등배분.

## 감사 재검증 (새 변형 아님 → Deflated Sharpe 시행 횟수 N에 미가산, N=82 유지)
- cap이 쓰인 모든 변형 재계산: FINAL_cap30/25/20/35(strict), T_ON cap30/25/20/35(strict), S_ON strict30, FastDD(strict30), CapRelax40(strict 상한).
- FINAL_fix·T_ON_fix: 전체/OOS/2016~2024/2025~2026, Sortino·Calmar·상승/하락 포착률, 스트레스(delay1+slip0.3, slip0.3, slip2x), 부트스트랩(12개월 블록 2,000회), Deflated Sharpe(N=82).
- cap 검증표: 각 변형의 사전 최대비중 vs 수정 후 최대비중(≤ cap).

## 최종 후보 결정 규칙 (사전)
- v4 교체 규칙(현재 기준선 대비 OOS Sharpe +0.02 이상 + 스트레스 유지 + 2016~2024 벤치 대비 열위 아님)을 **수정된 기준선(FINAL_cap30 strict30)**에 적용.
- R4 보고 기준: T_ON(strict) vs FINAL(strict) OOS Sharpe +0.009 < +0.02 → **교체 불가**.
- 따라서 **주 후보 = 수정된 FINAL_cap30(strict30)** (버그 수정 자체가 v3 발표 수치 대비 OOS Sharpe +0.022 개선).
  **T_ON(strict30)은 IC 근거(선택 구간 통과·잔차 IC 유의)가 유효하므로 페이퍼 트레이딩 병행 대안**으로 기록.
  S_ON · FastDD · CapRelax40은 스트레스/교체 기준 미달로 기록만.
- v3 보고서(FINAL_REPORT_V3)의 cap30 수치는 soft cap 기준이었음을 명시하고 strict 재계산 표로 정정한다.
