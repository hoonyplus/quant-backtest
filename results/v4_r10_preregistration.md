# v4 R10 사전등록 — 정적 팩터 가중·변동성 스케일 가중·게이트 조건 분해 (2026-12-22 00:20 KST, Muse 합의)

## 전제
- 기준선 **FINAL_cap30_fix** (strict30): OOS 14.03/0.642/-28.7. 교체 기준 OOS Sharpe ≥ **0.662** + 스트레스 유지 + 2016~2024 벤치 대비 열위 아님. 새 변형은 DSR N에 누적.
- Muse 합의: ③ 게이트 조건 분해는 "이해용 진단" 성격 — 결과가 좋아도 단독 조건으로 교체하지 않는다(교체 기준 미달로 처리).

## 행렬 (6개)
1. **FW_MOM**: z_w = 0.5·z_mom + 0.25·z_lv + 0.25·z_tr (기준 1/3씩 동일가중).
2. **FW_LV**: z_w = 0.25·z_mom + 0.5·z_lv + 0.25·z_tr.
3. **FW_TR**: z_w = 0.25·z_mom + 0.25·z_lv + 0.5·z_tr.
4. **VolScaledW**: w ∝ mcap × exp(0.5·z3) × (median(vol60_i)/vol60_i)^0.5, median은 선택 종목 내 중앙값, vol60 결측은 중앙값 대체(계수 1). 이어서 strict cap30.
5. **GateSMA**: REG_G 게이트를 KOSPI200 < SMA200 단독으로 교체 (월간, e=0.5). (진단)
6. **GateMOM**: REG_G 게이트를 KOSPI200 12개월 수익률 < 0 단독으로 교체 (월간, e=0.5). (진단)
- 전부 strict cap30, 비용·세금·밴드·partial·min_trade 동일. Sortino/Calmar/capture 병기. 통과 변형은 스트레스(delay1+slip0.3, slip2x) 추가 실행.

## 산출물
- `scripts/54_v4_r10.py`, `results/v4_r10_table.csv`, `v4_r10_preregistration.md`
