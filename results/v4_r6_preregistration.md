# v4 R6 사전등록 — ON_126 후속 탐색 + 레짐/유니버스 이웃 (2026-12-22 00:10 KST)

## 전제
- 주 후보: **FINAL_cap30_fix(strict30)** (full 8.88/0.526/-38.2, OOS 14.03/0.642/-28.7, SortinoO 1.365).
- 대안: T_ON_cap30_fix (OOS 14.17/0.651/-28.7, SortinoO 1.405).
- 교체 기준: OOS Sharpe ≥ 0.642 + 0.02 = **0.662** + 스트레스 2종 유지 + 2016~2024 벤치 대비 열위 아님.
- 새 변형은 모두 DSR 시행 횟수 N에 누적.

## 행렬 (8개)
1. **S_RidgeON**: Ridge 피처 18개 + z_ON_126(단면 순위 z)으로 expanding·연 1회 재학습·1개월 embargo → 예측 하위 30 제외. 나머지 FINAL_cap30_fix 동일. (v3 ML 프로토콜 그대로.)
2. **ONweight0.5 / ONweight2.0**: T_ON의 ON 가중 이웃 — z = (mean(z3) + w_on·(−z_ON_126)) / (1 + w_on), w_on ∈ {0.5, 2.0} (기준 1.0 = T_ON). w ∝ mcap×exp(0.5·z).
3. **GateDepth e=0.4 / 0.6 / 0.7**: FINAL_cap30_fix에서 REG_G 게이트 발동 시 노출 e_gate ∈ {0.4, 0.6, 0.7} (기준 0.5).
4. **CleanTop80 / CleanTop120**: FINAL_cap30_fix에서 clean_mcap 상위 topn ∈ {80, 120} (기준 100).
- 전부 strict cap30(engine 수정 후 max_weight=0.30), 비용·세금·밴드·partial·min_trade 동일.
- 판정: 교체 기준 + Sortino/Calmar/capture 병기. 통과 변형은 추가 강건성 검증 후 보고서에 반영.
