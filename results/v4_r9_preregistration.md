# v4 R9 사전등록 — 동결 후보 강건성 기록 (리밸런스 시점 이동·팩터 lookback 이웃) (2026-12-22 00:08 KST, Muse 합의)

## 목적
- 동결 주 후보 **FINAL_cap30_fix(strict30)** 의 **강건성 기록용** 검증. **교체 후보가 아니다** — 더 좋은 숫자가 나와도 교체하지 않는다(Muse 합의).
- DSR 시행 횟수 N에는 누적(새 변형 5개).

## 행렬 (5개)
1. **RebalanceShift1M**: 분기 신호를 1개월 이동 — 신호월 2·5·8·11월 말(대신 3·6·9·12월). 선정·스크린·틸트·상한·REG_G·비용 모두 동일. (리밸런스 날짜 운 확인)
2. **Mom9_1**: 12-1 모멘텀 대신 9-1 모멘텀 (close.shift(21)/close.shift(189) − 1), 나머지 동일.
3. **Mom15_1**: 15-1 모멘텀 (close.shift(21)/close.shift(315) − 1).
4. **VolWin40**: 저변동성 팩터와 vol60 상위 20 제외 스크린의 창을 모두 40일(vol40)로 교체.
5. **VolWin90**: 같은 창을 90일(vol90)로 교체.
- 전부 strict cap30, 비용·세금·밴드·partial·min_trade 동일. 판정: 참고용(성과 방향·MDD·capture), 교체 없음.

## 산출물
- `scripts/53_v4_r9.py`, `results/v4_r9_table.csv`, `v4_r9_preregistration.md`
