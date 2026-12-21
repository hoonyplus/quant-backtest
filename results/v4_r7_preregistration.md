# v4 R7 사전등록 — 비대칭/Convexity 변형 + 단기반전 진단 (2026-12-22 00:05 KST)

## 전제
- 주 후보 **FINAL_cap30_fix**(strict30): full 8.88/0.526/-38.2, OOS 14.03/0.642/-28.7, SortinoO 1.365, down capture 0.715.
- 대안 T_ON_cap30_fix: OOS 14.17/0.651/-28.7, SortinoO 1.405.
- 교체 기준: OOS Sharpe ≥ 0.642+0.02 = **0.662** + 스트레스 2종 유지 + 2016~2024 벤치 대비 열위 아님. 새 변형은 DSR N에 누적.

## 행렬 (4개 변형 + 진단 1)
1. **BullTilt**: FINAL_fix 위. 리밸런스 실행일의 REG_G 게이트 미발동(강세, e=1.0)이면 λ=0.7, 게이트 발동(e=0.5)이면 λ=0.5 유지. w ∝ mcap×exp(λ·z3). — "상승 추세에는 주도주 비중 확대".
2. **ConvexTilt**: T_ON 위. z4 = mean(z3, −z_ON_126). z4 > 0 종목에 틸트를 추가: w ∝ mcap×exp(0.5·z4 + 0.5·max(z4,0)). — 양의 꼬리(리더) 강조로 Positive Skew 지향.
3. **T_ON_GateDepth04**: T_ON 위. REG_G 게이트 발동 시 노출 e_gate=0.4 (기준 0.5). (R6에서 e=0.4가 FINAL 위에서 0.648로 소폭 개선된 것을 T_ON에 결합.)
4. **T_ON_CleanTop120**: T_ON 위. clean_mcap 상위 topn=120 (기준 100). (R6에서 120이 FINAL 위 0.645로 소폭 개선.)
5. **진단(비적용)**: 단기반전 STREV = −r21(최근 21거래일 수익률)의 선택 구간(2010~2015) 분기 IC·잔차 IC. 사전 방향 + (21일 수익률이 높을수록 다음 분기 수익 낮음 → −r21은 +).
- 전부 strict cap30, 비용·세금·밴드·partial·min_trade 동일. Sortino/Calmar/capture 병기.

## 산출물
- `scripts/51_v4_r7.py`, `results/v4_r7_table.csv`, `v4_r7_verdict.csv`, `v4_r7_strev_ic.csv`, `v4_r7_nav_*.csv`, `v4_r7_preregistration.md`
