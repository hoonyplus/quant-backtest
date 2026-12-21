# v4 R4 사전등록 — T_ON 강건성 + 비대칭 레짐 변형 2개 (2026-12-22 00:05 KST, Muse 합의)

## 전제
- v4 R3에서 ON_126(야간수익률 126일 반전) 통과 → **T_ON** (z4 = mean(z3, −z_ON_126), w ∝ mcap×exp(0.5·z4), 나머지 FINAL_cap30 동일)이
  교체 규칙 3개 충족: full 9.14%/0.541/-38.4, OOS 14.40%/0.651/-28.2, 스트레스 유지, 2016~2024 4.0%/0.353 ≥ 벤치 3.15%/0.265.
- 사용자 지시: 비대칭(Positive Skew/Convexity) 구조 — 하방은 빠르게 막고 상승은 열어 둔다. 평가에 Sortino·Calmar·상승/하락 포착률 병기.
- 교체 판정 1차 기준은 기존 규칙(OOS Sharpe +0.02 · 스트레스 · 2016~2024 열위 아님), Sortino/Calmar는 보조 지표.

## 1) T_ON 강건성 (동결 판단)
- 이웃(단일 변경): ON 창 63 / 189 / 252일(기준 126), λ 0.4 / 0.6(기준 0.5), 상한 20% / 25% / 35%(기준 30%).
- **절벽 판정(사전)**: 모든 이웃에서 전체·OOS 판정선(CAGR ≥ KOSPI200−1%p, Sharpe ≥ KOSPI200, MDD > KOSPI200)을 충족하고 OOS Sharpe ≥ 0.55이면 절벽 없음 → T_ON을 새 기준선으로 동결.
- 부트스트랩(12개월 블록, 2,000회, 시드 12345): full/OOS 월 초과수익 알파 CI·P(alpha>0), Sharpe 차 CI.
- 유동성/용량: 포트폴리오 10억/100억/1,000억 원 가정에서 최대 포지션의 일 거래대금(20일 평균) 대비 비율.
- Deflated Sharpe(OOS): 시도 변형 수 N = v3 고유 변형 + v4 신규 백테스트 변형.

## 2) 비대칭 레짐 변형 2개 (T_ON 기반, REG_G 동결 유지)
- **FastDD** (REG_G 대체): 신호일 KOSPI200 종가 / 252일 최고 종가 − 1 ≤ −10% → 다음 달 실행부터 상태=방어(e=0.5); dd ≥ −5%로 회복하면 해제(e=1.0). 월간, 히스테리시스 상태기계.
  - 진단 필수: 발동 월 수, 상태 전환 횟수(whipsaw).
- **CapRelax** (상한 비대칭): T_ON 목표비중을 리밸런스일별로 미리 상한 적용 — REG_G 게이트 미발동(강세)이면 **max_weight 40%**, 게이트 발동(약세)이면 30% 유지. 엔진에는 max_weight=None으로 전달.
  - 진단 필수: 40% 상한 binding 리밸런스 비율, 최대 단일비중, 평균 유효N, 삼성전자 최대 비중.
- **교체 조건 (T_ON 대비, 사전)**: ① OOS Sharpe ≥ 0.651 + 0.02 = **0.671** ② 스트레스 2종(delay1+slip0.3, slip2x)에서 전체·OOS 판정선 유지 ③ 2016~2024 CAGR·Sharpe ≥ KOSPI200 ④ 최대 단일비중 ≤ 40% ⑤ 평균 유효N ≥ 8.
- 모든 표에 Sortino·Calmar·상승/하락 포착률(전체·OOS) 병기.

## 산출물
- `scripts/47_v4_r4.py`, `results/v4_r4_robust_table.csv`, `v4_r4_asym_table.csv`, `v4_r4_bootstrap.csv`, `v4_r4_liquidity_summary.csv`, `v4_r4_concentration.csv`, `v4_r4_preregistration.md`
