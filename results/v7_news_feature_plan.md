# v7 뉴스 피처 — 소스 조사·데이터 확보·설계 사전 문서 (2026-12-24)

> 상태: **사전 조사 + 수집 착수 단계(표본 스캔 부분 완료)**. 백테스트·IC 결과는 아직 없다(뉴스 피처는 v5·v6에 없는 신규 축).
> 기준선: v4 R5 `FINAL_cap30_fix`(strict 30% 상한), v5.1·v6 사전등록과 동일한 평가·승격 규칙을 이어받는다.
> 작업 브랜치: `feat/v7-news-features`(작업 트리 `work/quant-backtest-v7`). v6 브랜치·워크트리는 건드리지 않았다.

---

## 0. 결론 요약

1. **국내 뉴스(빅카인즈)는 무료 API가 사라졌다.** bigkinds.or.kr 첫 화면 팝업으로 확인: *"빅카인즈 OPEN API 운영 정책이 유료로 전환됨에 따라 현재 API 신청 기능이 중단… 뉴스토어를 통해 구매"*. 뉴스토어 공개 가격표는 분석용 뉴스데이터(본문 200자) **12,397원/매체·월**(101매체 이상 비영리 기준, 104매체면 약 **129만 원/월**), Full text **53,900원/매체·월**(약 560만 원/월)이며 견적 문의 방식이다. **무료가 아니므로 백테스트에는 쓰지 않는다.**(사용자가 결제를 원하면 별도 결정 사항)
2. 빅카인즈 **웹사이트는 여전히 무료**다(1990~, 104개 언론사, 회원가입 시 엑셀 다운로드 1회 최대 20,000건·본문 200자, 키워드 트렌드 일간은 회원 전용). 그러나 자동 대량 수집은 약관상 금지(전재·복제·배포 금지)라 자동 백필에 쓸 수 없다.
3. **무료로 2015~2026 전 기간을 커버하는 소스는 GDELT 2.0 GKG 원본(영문+번역판 15분 파일)뿐**이다. 2015-02-18~2026-12-24, 4,311일, **810,802파일, 7.20TB**(영문 2.91TB + 번역판 4.29TB). 키·가입 불필요.
   - GDELT DOC 2.0 검색 API는 2017-01~ 이력을 주지만 **지금은 과부하 상태**(2026-06-30 GDELT 공지: Spanner 이전 중 당분간 API 대신 ngram 파일 사용 권고)로 실측 20여 회 중 1회만 HTTP 200을 받았다 → 대량 호출 불가.
   - GDELT 번역판 GKG에 **한국어 매체 기사가 포함**된다(15분 파일당 약 50건 → 하루 약 4,800건, 빅카인즈 일 8,169건과 비슷한 규모).
4. **라이브(상시) 수집**은 무료 3종으로 구성한다: ① GDELT 15분 GKG 증분, ② Google News RSS, ③ **NAVER 뉴스 검색 API**(NAVER API HUB) + (선택) **NAVER DataLab 검색어 트렌드 API**. 네이버 키는 사용자가 아직 발급 전이면 스크립트가 자동으로 건너뛴다(키 없이도 ①②는 동작).
   - 네이버 뉴스 검색 API는 **날짜 필터가 없어 과거 백필 불가**(오늘 이후만), 하루 25,000회·display 100·start 1000 상한.
5. **데이터 확보 현황(2026-12-24 13:40 KST)**: 정밀 1일(2024-01-02, 192파일 → GKG 353,504행·종목 언급 2,004행·113종목), 표본 389일(2015-02-19~2016-03-27, 하루 8파일=전체의 1/24 → 3,132파일·GKG 832만 행·언급 37,494행·234종목, GDELT 원본 404 결손 14일) + 시험 2일(2024-01-03·04) + 라이브 1회 시험(2026-12-24 1시간: GDELT 3파일 23행, RSS 203행).
   - **⚠ 2026-12-24 14:10 Muse PR #10 리뷰 반영 후 주의:** 이 확보분의 mentions는 **구 별칭 규칙(매체·URL 매칭 포함)**으로 스캔된 것이다. 별칭 사전·매칭 규칙이 바뀌었으므로(P0·P1 수정, §3.3) **기존 표본 391일 mentions는 피처 빌드에 그대로 쓸 수 없고 391일 전부 재스캔이 필요**하다(원본 zip은 삭제되므로 재다운로드 포함, 4샤드 기준 약 15~20분). counts는 mentions에서 URL distinct로 재계산하는 스크립트(`scripts/83`)로 형식은 바꿀 수 있으나, mentions 자체가 구 규칙 결과라 내용은 오염돼 있다. 자세한 재활용 범위는 §4.2-1.
   - 이 실행 환경은 **셸 호출이 끝나면 백그라운드 프로세스가 정리된다**(nohup·setsid 실측 실패) → 300초 단위 호출로 끊어서 실행해야 한다. 표본 전 기간(4,268일)은 약 2시간, 전량 정밀(하루 192파일)은 다운로드 8.7시간+파싱 3~5시간(4코어)이라 이번 세션에서 완료 불가. **재개 가능한 스크립트와 완료 마커**를 남겼다(§7).

---

## 1. 기준선 정합성 — 무엇에 붙이는 피처인가

v5.1·v6 사전등록에서 그대로 가져온다(변경 없음).

| 항목 | 기준선 `FINAL_cap30_fix` |
|---|---|
| 리밸런스 | **분기**: 신호일(sd)=3·6·9·12월 마지막 거래일 종가까지의 데이터, 실행일(ed)=다음 거래일 시가 |
| 유니버스 퍼널 | clean top100(`in_universe` + `mcap/(to20×252)≤5`) → vol60 상위 20 제외 → Ridge 하위 30 제외(2016~) → 50종목 |
| 가중 | `w ∝ mcap·exp(0.5·z3)` (z3=모멘텀 12-1·저변동·200일선 이격 순위 z 평균), strict 단일종목 상한 30% |
| 비용 | 위탁 0.015% + 슬리피지 0.1% + 연도별 매도 거래세(2026 코스피 0.20%), 면제 없음 |
| 노출 게이트 | REG_G(월간, KOSPI200<200일선 & 12m<0이면 e=0.5) |
| 기준선 수치 | 전체 8.88%/Sharpe 0.526/MDD −38.17% · OOS(2016~2026) 14.03%/0.642/−28.75% · 2016~2024 4.19%/0.361 · 2020~2026 홀드아웃 21.27%/0.780/−28.57% · 회전 1.158 · 비용 0.557%p/년 · KOSPI200 대비 부트스트랩 OOS 알파 P 0.509 |

**PIT 규칙(뉴스 전용, v5의 `eff_dt < sd`와 같은 보수적 관례):**
- 기사 게재 시각(`published_at`, GDELT는 UTC `DATE` 15분 타임스탬프)을 **KST로 바꾼 뒤 게재일 ≤ sd−1(전일)까지만** 사용한다. 신호일 sd 당일 기사는 쓰지 않는다(보수적; 장중 기사로 sd 종가 신호를 만들지 않는다).
- 라이브 수집에서도 같은 규칙: `fetched_at`이 아니라 `pubDate`(게재 시각) 기준으로 자른다. 수집·저장 시각은 별도 기록한다.
- 신호일 sd 이후에 도착한 정정·추가 기사는 과거 신호에 소급 반영하지 않는다(일별 패널은 append-only; 재실행 시 같은 날짜 파일은 중복 제거).
- 공식 신호는 분기 1회이지만 **매일 수집**해 두면 ① 그 시점까지의 데이터만으로 롤링 7일/30일 Z를 계산할 수 있어 룩어헤드가 원천 차단되고 ② 리밸런스 사이 중간 점검과 결측 조기 발견이 가능하다.

---

## 2. 소스 조사 결과 (모두 2026-12-24 실제 문서·호출로 확인)

전체 비교표는 `results/v7_news_source_comparison.csv` (18열, 출처 링크·확인일 포함). 요약:

| 소스 | 기간·커버리지 | 계정/키 | 무료 한도 | 유료 | 백테스트 판정 |
|---|---|---|---|---|---|
| 빅카인즈 Open API | 1990~, 104 언론사 | 신청 중단(유료 전환) | 없음 | 200자 12,397원/매체·월(104매체 ≈ 129만 원/월) | 무료 아님 → 미사용 |
| 빅카인즈 웹(무료) | 1990~ | 회원가입(본인인증) | 엑셀 1회 20,000건·본문 200자, 키워드 트렌드 일간 회원 | — | 자동수집 약관 금지 → 수동만 |
| NAVER 뉴스 검색 API | **최신만(날짜 필터 없음)** | NCP NAVER API HUB | 하루 25,000회, display 100, start 1000 | 한시 무료 | **라이브 전용** |
| NAVER DataLab 검색어 트렌드 | 2016-01~ (일/주/월) | 같은 API HUB 앱 | 월 50,000회, 요청당 5그룹×20키워드 | 한시 무료 | 라이브 보강(ratio 상댓값) |
| GDELT DOC 2.0 API | 2017-01~ | 키 없음 | 무료 | — | 현재 429 과부하 → 대량 불가 |
| **GDELT GKG 원본** | **2015-02-18~2026-12-24** | **키 없음** | **무료** | — | **백테스트용 채택** |
| Google News RSS | 최근만 | 키 없음 | 비공식(쿼리당 100건) | — | 라이브 보조 |
| Finnhub 무료 | 미국 기업 1년 | 키 | 60회/분 | 글로벌 유료 | 미사용 |
| Alpha Vantage NEWS_SENTIMENT | 문서상 Premium | 키 | 무료 25회/일 | $49.99/월~ | 미사용 |
| Marketaux | 아카이브 미공표 | 키 | 100회/일·3기사 | $29/월~ | 미사용 |
| newsdata.io | 무료 48h/30일 | 키 | 200크레딧/일 | $199.99/월(6개월)~ | 미사용 |
| NewsAPI.org | 무료 1개월 | 키 | 100회/일 | $449/월(5년) | 미사용 |
| GNews | 무료 30일 | 키 | 100회/일·10건 | $49/월(2020~) | 미사용 |
| Currents API | 무료 30일 | 키 | 250회/일 | $69/월(6개월) | 미사용 |
| Reddit API(참고) | 최근 | OAuth 앱 | 100회/분 | — | 사용자 요청 아님 → 제외 |

근거 링크(요약): 
- 빅카인즈 팝업(직접 확인): `bigkinds.or.kr` 첫 화면, "OPEN API 서비스 기능 중단 안내". 가격: `newstore.or.kr/store/prodct/newsdata/list.do`.
- 빅카인즈 회원정책: `bigkinds.or.kr/v2/intro/policy.do`.
- NAVER API HUB 뉴스: `api.ncloud-docs.com/docs/naver-api-hub-search-news` (하루 25,000회·display 1~100·start 1~1000·sort=sim|date).
- NAVER DataLab 트렌드: `api.ncloud-docs.com/docs/naver-api-hub-search-trend` (2016-01-01~, timeUnit date|week|month, keywordGroups 최대 5쌍×20검색어, ratio=요청 내 최댓값 100).
- GDELT DOC 2.0: `blog.gdeltproject.org/gdelt-doc-2-0-api-debuts` (2017-01-01~), 과부하·ngram 권고: `blog.gdeltproject.org/using-the-new-web-ngrams-dataset-to-find-relevant-coverage/` (2026-06-30).
- GDELT 파일 목록: `data.gdeltproject.org/gdeltv2/masterfilelist.txt` + `masterfilelist-translation.txt` (파일 수·크기 합산).
- 자체 호출 기록: `results/v7_news_probe.csv`.

---

## 3. GDELT 실측 — 커버리지와 한계

### 3.1 접근성 (실측, 2026-12-24 12:10~13:20 KST)
- DOC API: `timelinevol`/`timelinevolraw`/`artlist` 시도 총 20여 회 → **HTTP 200 1회**(`timelinevol`, 2017-01-01~01-10, "Samsung Electronics", 622바이트 응답), 나머지 **HTTP 429**("Please limit requests to one every 5 seconds…"). 브라우저(원격 Chrome, KR 출구)에서도 429.
- 원본 GKG 파일: **HTTP 200 정상**. 대표 날짜 존재·크기 확인(HEAD):

| 파일 | 존재 | 크기 |
|---|---|---|
| 2015-02-19 00:00 영문 | 200 | 9.7MB |
| 2015-02-19 00:00 번역판 | 200 | 8.6MB |
| 2016-01-02 00:00 영문 | 200 | 5.8MB |
| 2024-01-02 00:00 영문 / 12:00 번역판 | 200 | 3.1MB / 11.4MB |
| 2026-12-23 12:00 영문 | 200 | 4.2MB |
| (참고) GDELT 1.0 일별 GKG 2015/2016 | 200 | 17MB / 27MB (1.0은 2017년 전후 종료, 2.0으로 대체) |

- 다운로드 속도 실측: 96개 영문 파일 520.6MB를 2.3초 = **226MB/s**(24스레드).

### 3.2 커버리지 표본 (2024-01-02 하루, 영문 GKG 96파일 130,223행 기준)
`results/v7_news_gdelt_gkg_day_sample_2024-01-02.csv` (영문 GKG 하루 전체 스캔; 번역판은 1개 15분 파일 검사로 한국어 원문 행 약 50건 확인):

| 키워드 | 영문 파일 언급 | 대조 |
|---|---:|---:|
| Samsung Electronics | 39 | |
| Hyundai Motor | 39 | |
| Kia | 125 | |
| Samsung (전체, 계열 포함) | 309 | |
| Hyundai (전체) | 347 | |
| Naver | 18 | |
| Kia / SK Hynix / LG Energy Solution | 125 / 2 / 7 | |
| Kakao / POSCO / Celltrion / Samsung Biologics | 2 / 4 / 4 / 2 | |
| Apple (대조) | 1,732 | |
| Nvidia (대조) | 385 | |

- 번역판 15분 파일에는 한국어 원문(`srclc:kor`) 행이 약 50건 → **하루 약 4,800건**(빅카인즈 하루 수집 8,169건과 비슷한 규모). 2015년 파일에도 한국어·Samsung/Hyundai 언급이 확인됨.
- 해석: **대형주(삼성전자·현대차·기아)는 해외 영문 보도가 하루 수십 건** 잡히지만, 중소형주는 하루 0~4건 수준 → **일별 Z-score는 노이즈가 크고 30일 창 중심**으로 써야 한다.
- Google News RSS 최근 7일 표본(영문/국문): 삼성전자 100/60, SK하이닉스 100/70, 현대차 100/61, 기아 100/100, LG에너지솔루션 51/48, 네이버 75/100, 카카오 100/80, POSCO홀딩스 46/8, 셀트리온 28/12, 삼성바이오로직스 67/50 (각 쿼리 상한 100). `results/v7_news_probe.csv`.

### 3.3 매칭 방식(별칭) — 오탐 통제 (2026-12-24 PR #10 리뷰 P0·P1 반영)
- 유니버스 824종목의 **한국어 종목명**은 `data/universe_kospi_common.csv`, **영문명**은 OpenDART `corpCode.xml`의 `corp_eng_name`에서 받아 만든다(`cache/news/stock_name_map.json`; `scripts/80_... --prepare-names`).
- **매칭 텍스트는 GKG 13/14(조직)·23(AllNames)·26(ExtrasXML/PAGE_TITLE)만** 쓴다. 매체명(3)·URL(4)은 **제외**한다(도메인 문자열 오탐: `sbs.com.au`→SBS, `naver.com`→NAVER, 사이트 전체 기사가 매칭됨).
- 영문 별칭: 법인 접미사(CO/LTD/INC/CORP/CORPORATION/COMPANY/PLC 등) 제거, **HOLDINGS는 유지**. 제거 후 흔한 단어가 되면(예: HYUNDAI) 원래 이름을 유지하되 EN_BLOCK이면 제외. **005380 현대차 영문 별칭은 `HYUNDAI MOTOR`로 명시 고정**(`EN_ALIAS_OVERRIDE`; `HYUNDAI CORPORATION`은 011760 현대코퍼레이션의 것). 한국어 별칭에 `현대자동차`를 추가(`KR_ALIAS_EXTRA`; 종목명 '현대차'는 '현대자동차'의 부분문자열이 아님).
- **언어별 매칭 제한**: ① 한글 별칭은 한국어 행(`lang=kor`)에서만, **경계 규칙** 적용 — 앞 글자가 한글이면 거부, 뒤 한글은 조사(은/는/이/가/을/를/의/에/와/과/도/에서/…·측/등/및) 또는 허용 접미사(주식회사·그룹·계열사·계열·공사·주가·주식)일 때만 허용 → `삼성전자서비스`·`삼성전자판매`·`LG전자서비스` 같은 계열사·타사명 오탐 차단(단, `한국전력공사`, `현대자동차그룹`은 허용). ② 한국어 종목명 중 라틴 별칭(SBS·OCI·NHN 등)은 한국어 행에서만 토큰 매칭(영문 행의 호주 SBS, 카탈루냐어 `oci`(여가) 오탐 차단). ③ 영문 별칭은 영문·한국어 행에서 모두, 그 외 언어(번역판 비한국어) 행에서는 **다중 토큰(≥8자) 별칭만** 매칭(단일 토큰의 외국어 동음이의 오탐 차단). ④ `kor_row`는 `srclc=lang`만으로 판정(본문에 한글이 섞인 비한국어 행에 한국어 별칭이 열리지 않게). ⑤ 같은 별칭을 공유하는 복수 종목(예: OCI홀딩스/OCI)은 **같은 span에서 모든 해당 코드를 기록**한다(2차 재리뷰 P0 반영).
- **제외 규칙(오탐 방지)**: ① 2글자 이하 한국어 이름(72종목: 기아·두산·한화·농심 등 일반 명사와 충돌)을 한국어 별칭에서 제외. 이 종목들은 **'뉴스 0건'이 아니라 결측**이다 → `alias_status.json`에 `kr_alias=false, kr_missing_reason=short_korean_name_excluded`로 기록하고, 패널 빌드에서 `n_ko`를 0이 아닌 결측으로 취급한다(영문 별칭이 있는 종목은 `n_en`만 유효). ② 3글자 이하·그룹 약칭·흔한 영단어·일반명사(EN_BLOCK: UNION, NICE, APR, HANDS, DUAL, ORION, MIRAE, SILLA, HYUNDAI, **PARADISE, HANDSOME, VIVIEN, NEXEN, LOTTE, ALUKO, KISCO, TMC, S-1**) 제외. ③ 한 행에서 겹치는 별칭은 **긴 별칭 우선**(예: "SK Hynix"가 있으면 "SK"로 SK Inc에 카운트하지 않음).
- **매칭 별칭 컬럼**: mentions에 `alias`(매칭된 별칭)를 추가해 사후 감사가 가능하다. 2026-12-24 이전 스캔분에는 이 컬럼이 없다.
- **사명 변경 시점(한계, 명시)**: 별칭은 현재 종목명·현재 DART 영문명을 2015년까지 소급 적용한다. 사명 변경 종목은 과거 기사를 놓치고(예: 옛 사명), 미래 이름으로 과거를 매칭하는 가벼운 look-ahead가 생긴다. 무료 PIT 사명 이력이 없어 이번 범위에서는 완화하지 못하고, 피처 해석 시 한계로 기록한다.
- **별칭 감사(2026-12-24)**: `scripts/84_v7_alias_audit.py`로 종목별 매칭 건수 상위/하위를 CSV로 저장(`results/v7_news_alias_audit_sample.csv`, `..._precise.csv`). 구 규칙 표본 감사에서 상위가 `파라다이스 7,753`(영단어 PARADISE), `SBS 4,493`(호주 sbs.com.au), `롯데지주 4,366`(영문 Lotte), `OCI 773`(카탈루냐어 oci), `한섬 647`(HANDSOME), `비비안 628`(VIVIEN) 등 **영문 단어·매체 도메인 오탐이 지배적**임을 확인 → 위 규칙으로 차단했다. **이 때문에 기존 표본 mentions는 재스캔 전까지 피처 빌드에 쓸 수 없다.**
- 남는 한계: 동일 브랜드가 두 종목인 경우(OCI홀딩스/OCI, KEC/한국전자홀딩스 등) 둘 다 카운트된다. 신디케이션 중복은 URL distinct로는 못 거르므로(같은 본문이 다른 URL에 실린 경우) 잔여 한계로 기록한다.

---

## 4. 확보 데이터·저장 스키마

### 4.1 저장 구조 (`work/quant-backtest-v7/cache/news/backfill/`, gitignore)

| 경로 | 내용 |
|---|---|
| `mentions/<YYYYMMDD>.parquet` | 정밀(전 시간대) 종목 언급 행: `ts`(UTC), `day`, `kind`(en/tr), `lang`(srclc; 영문판은 eng), `code`, `source`, `url`, `tone`(GDELT V2Tone 첫 값), `themes`(V2Themes 앞 200자), `title`(PAGE_TITLE), `alias`(매칭된 별칭) |
| `counts/<YYYYMMDD>.parquet` | 정밀 일별 종목 카운트(URL distinct): `code`, `n_en`, `n_ko`, `n_other`, `n_all`, `n_rows` — 2026-12-24 리뷰 후 새 스키마 |
| `mentions_sample/<YYYYMMDD>.parquet`, `counts_sample/<YYYYMMDD>.parquet` | 표본 스캔(UTC 00시 15분 파일 4개×2종 = 하루 8파일 = 1/24) 결과, 같은 스키마(단, 2026-12-24 이전 스캔분은 구 별칭 규칙·alias 컬럼 없음) |
| `done/`, `done_sample/` | 날짜별 완료 마커(JSON: 파일 수·GKG 행 수·언어 ko 행 수·언급 행 수·종목 수·schema_version) — 원자적 쓰기 |
| `missing/`, `missing_sample/` | **404 영구 결손일 마커**: `{day, reason:"gdelt_404", missing_files, n_expected, n_present}`. 완료 마커 대신 이 파일이 있으면 재시도하지 않고 패널 빌드에서 결측일로 처리 |
| `sample_config.json` | 표본 설정(시각·하루 파일 수·스케일 안내 — ×24 확대 금지 명시) |
| `alias_map.json`, `kr_alias.txt`, `en_alias.txt`, `alias_status.json` | 종목 별칭 사전·grep 패턴·별칭 상태(2글자 한국어 종목 등 `kr_alias=false` 표시) |
| `progress_s<i>_of_<n>.json` | 샤드별 진행률/통계(샤드 간 경합 방지) |
| 원본 zip | 처리 후 삭제(전량 7.2TB를 보관하지 않음. 원본이 필요하면 `cache/news/tmp/{precise,sample}/<day>/`에 하루 단위로 잠시 존재) |

라이브 수집 산출물(§8): `data/news_live/{mentions,counts,rss,naver,datalab,state}/`. 라이브 counts도 mentions에서 URL distinct로 재계산해 덮어쓴다(멱등).

### 4.2 지금까지 확보된 양 (2026-12-24 13:55 KST)

| 구분 | 기간 | 일수 | 파일 | GKG 행 | 종목 언급 행 | 커버 종목 |
|---|---|---:|---:|---:|---:|---:|
| 정밀(전 시간대) | 2024-01-02 | 1 | 192 | 353,504 | 2,004 | 113 |
| 표본(UTC 00시, 1/24) | 2015-02-19 ~ 2016-03-27 (GDELT 404 결손 14일) + 2024-01-03·04 | 391 | 3,132 | 8,311,840 | 37,494 | 234 |
| 라이브 1회 시험 | 2026-12-24 03:35~04:15 UTC | — | GDELT 3 | — | 23 | — (RSS 203행 별도 — 구 `when` 버그로 오염, 무효) |

- 표본 스캔 완료율: 4,268일 중 389일(약 9.1%). 잔여 약 3,879일.
- 표본 스캔 속도 실측: 4프로세스 병렬·255초 호출당 100~150일(0.4~0.6일/초) → 전 기간 표본 완료까지 약 **2~2.5시간**. 전량 정밀(하루 192파일)은 다운로드 8.7시간 + 파싱 3~5시간.
- GDELT 원본이 404인 날(예: 2015-05-29, 2016-03 상순 일부)은 이제 `missing/`(표본은 `missing_sample/`) 마커를 남기고 넘어간다(이전 스캔 14일은 구 코드라 마커 없음 → 재스캔 때 기록됨).
- **시간대 표본 스케일 (2026-12-24 리뷰 반영): ×24로 확대하지 않는다.** 표본 1건은 24배 확대 시 `log1p(24)=3.2`가 되어 정밀 1건(`log1p(1)=0.69`)과 비교 불가능하고, 0이 많은 카운트에서 분산을 폭발시킨다. 표본 모드에서는 **원시 표본 카운트 그대로**(하루 관측 파일 수 8로 동일) 롤링 Z를 만든다. 표본과 정밀을 섞어야 하면 노출량(관측 파일 수)을 오프셋/비율로 다룬다(§5).
- **표본 시각 편향 (정정):** UTC 00시 = KST 09시(한국 오전) = 미 동부 전날 19시(미국 저녁) = 유럽 01시(유럽 야간) → **한국 오전·미국 저녁 보도가 과대, 유럽 야간이 과소** 방향이다(구 문서의 "미국·유럽 저녁 비중이 낮다"는 서술은 반대라 정정). 매일 같은 시각을 쓰더라도 뉴스 발생이 요일·이벤트와 상호작용하면 일별 Z가 중립이라는 보장은 없다.

### 4.2-1 기존 표본 데이터 재활용 가능 범위 (2026-12-24 리뷰 후 점검)
- `counts_sample`은 `scripts/83_v7_rebuild_counts.py`로 **mentions에서 URL distinct 기준 재계산이 기계적으로 가능**하다(391일 실행 확인: 37,494행→37,384 URL distinct). `precise`(1일)·`live`도 재계산 완료.
- **그러나 별칭 사전·매칭 규칙을 바꿨으므로(P0/P1 수정, §3.3) 기존 mentions는 구 규칙 결과**다. 감사 결과 구 표본의 37,494행 중 상당수가 영문 단어·매체 도메인 오탐(PARADISE 7,753, SBS 4,493, LOTTE 4,366, OCI 773, HANDSOME 647, VIVIEN 628 등)이었다. 원본 GKG 텍스트는 보관하지 않으므로(처리 후 삭제) **기존 mentions로는 새 규칙을 적용할 수 없다.**
- **결론: 피처 빌드용으로는 기존 391일 표본+2024-01-02 정밀분을 재사용할 수 없다. 391일(그리고 시험 2일) 전부 재스캔 필요** — 원본 zip 재다운로드 포함, 4샤드 기준 약 15~20분(§7 명령). 표본은 아직 9%라 손실이 작고, 지금 다시 잡는 게 맞다.

### 4.3 GDELT 표본에서 바로 보이는 누락
- 2015년 GKG의 `ExtrasXML`에는 `<PAGE_TITLE>`이 없다(2015 표본 title 공란) → 제목은 2016년 이후 파일에서만 채워진다.
- UTC 00시 표본 편향은 §4.2에 정정한 대로 한국 오전·미국 저녁 과대, 유럽 야간 과소 방향이다. **정밀 백필로 대체하는 것이 최종 목표.**

---

## 5. 뉴스 피처 정의 (사전 방향 고정, 계수 피팅 없음)

일별·종목별 원시 신호는 `counts` parquet의 **정규화 URL distinct 기사 수**를 그대로 쓴다(표본 모드에서도 ×24 확대 금지; §4.2):

- `n_en(d)`: 그날 게재된 영문 GKG(kind=en) 기사 중 해당 종목 별칭이 언급된 기사 수(정규화 URL distinct)
- `n_ko(d)`: 번역판 GKG 중 언어 `srclc:kor`(한국어 매체)에서 언급된 기사 수 — **국내 뉴스 대리 변수**
- `n_other(d)`: 번역판 GKG 비한국어 기사 수(비한국어 행은 영문 다중 토큰 별칭만 매칭하므로 보조·진단용)
- `n_all(d)`: 세 범주 URL의 **합집합 distinct 수**(= count parquet의 `n_all`; `n_en+n_ko+n_other`의 단순 합이 아니다 — 영문판·번역판에 같은 URL로 이중 게재된 기사는 1건)
- `tone_en(d)`, `tone_all(d)`: 언급 기사 GDELT V2Tone 평균(감성 대리; -100~+100). counts에는 없고 mentions의 `tone`에서 계산
- 라이브 수집분: `naver_n(d)`(네이버 뉴스 검색 결과 중 게재일 d), `rss_en_n(d)`·`rss_ko_n(d)`, `datalab_ratio_norm(d)`(=`ratio/bench_ratio`, bench<5면 결측; 전일 확정값만 사용)
- **별칭 결측 처리**: `kr_alias=false`인 종목(2글자 한국어 종목 72개 등)은 `n_ko`·`n_all`을 0이 아니라 **결측**으로 둔다(영문 별칭이 있으면 `n_en`만 유효). `alias_status.json` 참조.

신호일 sd(분기 말 마지막 거래일) 기준, **sd−1일까지의 일별 시계열**로 계산:

| 피처 | 정의(방향 사전 고정 없음 — IC로만 판단) |
|---|---|
| `nz7_all` | `log1p(Σ_{d=sd-7}^{sd-1} n_all(d))`를 유니버스 횡단면 순위 z(|z|≤2.5), 직전 60거래일(또는 60일)의 같은 7일 합의 평균·표준편차로 표준화한 Z(값이 클수록 최근 7일 보도 급증) |
| `nz30_all` | 같은 방식으로 30일 합(직전 120일 기준) — **주 피처** |
| `nz7_en`, `nz30_en` | 영문(해외)만 |
| `nz7_ko`, `nz30_ko` | 한국어 매체만 |
| `surge7` | 더미: 7일 합 > 직전 120일 7일 합의 평균 + 2σ (급증) |
| `surge30` | 더미: 30일 합 > 직전 180일 30일 합 평균 + 1.5σ |
| `tone7`, `tone30`, `dtone30` | 언급 기사 V2Tone 평균(7일/30일)과 30일 평균의 30일 전 대비 변화 |
| `nz_mix` | 국내+해외 결합: `mean(z(nz30_en), z(nz30_ko))` — 둘 중 하나만 있으면 그 값, 둘 다 없으면 결측 |
| `nz_surprise` (진단) | `z(nz30_all)` − `z(기준: 전체 시장 기사량 대비)` — 시장 전체 뉴스량 급증과 구분하기 위한 상대 강도(전체 GKG 행 수 일별 시계열로 정규화) |

- **결측 처리**: ① 그날 뉴스가 0건이면 진짜 0(카운트는 0으로 채움). ② GDELT 파일이 없는 날(404 결손은 `missing*` 마커로 기록; 수집 실패·파일 누락)이나 별칭 제외 종목(`alias_status.json`의 `kr_alias=false` → n_ko/n_all)은 시계열 결측으로 표시하고 **임의 보간하지 않는다**. ③ 피처가 전혀 없는 종목은 합성 z=0(중립) 취급 → 기준선과 동일(v5의 재무 피처 결측 처리와 같은 관례). ④ 표본 모드에서 "표본 8파일이 모두 있는 날"만 일별 관측으로 인정(하나라도 빠지면 결측, `missing_sample` 마커). ⑤ 표본과 정밀을 한 시계열에 섞지 않는다.
- **시점 누수 방지**: 게재 타임스탬프(KST 환산) ≤ sd−1일. 수집 시각(`fetched_at`)이 아니라 게재 시각 사용. sd 당일·이후 기사는 어떤 피처에도 반영하지 않는다(리밸런스 후 재계산 금지). counts의 `day`는 UTC 파일 날짜이므로 패널 빌드에서 `ts`(UTC) → KST 변환을 반드시 거쳐 일별로 귀속시킨다.
- **정규화**: 카운트는 **원시 카운트 그대로**(표본은 ×24 없이, 관측 파일 수 동일하에) `log1p` 후 종목별 롤링 Z(최소 60일 이력 필요), 유니버스 횡단면 순위 z(|z|≤2.5)로 마무리. 표본과 정밀을 굳이 합칠 때는 노출량(관측 파일 수: 표본 8, 정밀 192)을 Poisson 오프셋 `log(exposure)` 또는 rate(=count/exposure)로 다룬다(×24 후 log1p 금지: `log1p(24)=3.2` vs `log1p(1)=0.69` 비비교·분산 폭발).

---

## 6. IC 선행 진단 → 백테스트 → 승격 기준

### 6.1 IC 진단 (백테스트 전에 먼저 보고; v5·v6와 동일 프로토콜)
- 표본: 분기 신호일 2016-06-30 ~ 2026-09-30(겹치지 않는 다음 분기 말 종가 수익률), 유니버스 `in_universe`, n≥30.
- 지표: Spearman IC 평균, 단순 t, Newey-West lag3 t, 상·하위 30% 스프레드, 기존 z3·log mcap에 대한 **잔차 IC**.
- 구간 분리: 선택 2016-06~2019-12 / 검증 2020-03~2026-09. (뉴스 데이터가 2015-02부터라 v4식 2010~2015 선택 구간은 없다 — v5와 같은 한계.)
- 커버리지 보고: 유니버스·선정 50종목 내 뉴스 피처 유효 비율, 종목별 일평균 언급 수 분포.

### 6.2 백테스트 변형 (IC에서 유의한 피처가 있을 때만, 사전등록 후 최대 3개)
예시(사전등록 문서에서 확정):
- `N_tilt`: `z4 = mean(z3, zN)` (zN=`nz30_all` 또는 IC 우세 신호), `w ∝ mcap·exp(0.5·z4)`
- `N_screen20`: 선정 50종목 중 zN 하위 20%(뉴스 최저) 제외
- `N_surge_excl`: `surge30`=1 종목 가중 ×0.5 (급증 감점)
- 결합 변형은 단일 변형 중 승격 기준 충족이 있을 때만 1개 허용(v5 규칙).

### 6.3 승격 기준 (v5.1·v6과 동일, 변경 없음)
다음을 **모두** 충족할 때만 기준선 교체:
1. OOS(2016~2026) Sharpe ≥ 0.642 + 0.02 = **0.662**
2. OOS CAGR ≥ 14.03% 및 OOS MDD ≥ −28.75%
3. 2016~2024 CAGR·Sharpe ≥ 4.19% / 0.361
4. 스트레스(신호·노출 1거래일 지연 + 슬리피지 0.3%): OOS Sharpe ≥ 기준선 스트레스+0.02, CAGR ≥ 기준선 스트레스−0.5%p, MDD ≥ 기준선 스트레스−2%p
5. KOSPI200 대비 부트스트랩 OOS 알파 P(α>0) ≥ 기준선 0.509 (월간 block=12, 2,000회, seed=12345)
6. 2020~2026 홀드아웃 Sharpe ≥ 0.780 + 0.02 = **0.800**
7. **기준선 대비 짝지은 부트스트랩 OOS P(Δ>0) ≥ 0.90**
- DSR 탐색량 N: v6까지 120 → v7의 IC 탐색·변형 수를 가산해 기록(예: N=120+피처 신호 수+변형 수).
- 하나라도 미달이면 기각·기록만. 수치를 좋게 보이게 하는 사후 변형 금지.

---

## 7. 백필(과거 데이터) 실행·재개 방법

```bash
cd work/quant-backtest-v7
# 1) 별칭 사전(최초 1회 / 바꾼 뒤) — alias_map.json·alias_status.json 생성
#    (별칭 규칙을 바꿨으면 기존 mentions는 재스캔 필요)
python3 scripts/80_v7_gdelt_gkg_backfill.py --prepare-names

# 2) 표본 스캔(UTC 00시, 하루 8파일=1/24) — 4샤드 병렬, 호출당 260초 예산으로 끊어 실행
#    ※ 2026-12-24 별칭 규칙 변경으로 기존 391일은 전부 재스캔해야 한다.
#    ※ 기존 done_sample/missing_sample·mentions_sample·counts_sample을 비운 뒤 돌린다.
for i in 0 1 2 3; do
  python3 -u scripts/80_v7_gdelt_gkg_backfill.py --start 20150218 --end 20261224 \
    --shard $i/4 --sample-hours 0 --workers-per-day-dl 4 --parse-workers 1 --max-seconds 260 \
    > logs/s$i.log 2>&1 &
done; wait
# (완료 마커가 있으면 이어서 계속됨. 잔여 확인:)
ls cache/news/backfill/done_sample | wc -l
ls cache/news/backfill/missing_sample | wc -l   # 404 영구 결손일

# 3) 전량 정밀(전 시간대 192파일/일) — 백그라운드가 유지되는 환경에서 실행
bash scripts/81_v7_backfill_launch.sh 4     # 4샤드, 날짜별 완료 마커로 재개 가능
```
- 완료 마커(`done/`, `done_sample/`)·결손 마커(`missing/`, `missing_sample/`)가 있어 여러 번 나눠 실행해도 중복 처리하지 않는다. 표본과 정밀은 서로 다른 완료 마커·폴더·tmp(`cache/news/tmp/{sample,precise}/<day>`)를 쓴다.
- **파싱 오류 시**: 그날은 아무것도 쓰지 않고 완료 마커도 찍지 않는다(다음 실행에서 재시도, 깨진 zip은 지워 재다운로드).
- **masterfilelist 캐시**: 기본 12시간 TTL(`--masterlist-ttl-h`, `--refresh-masterlists`)로 갱신하며 원자적으로 내려받는다(구 코드는 한 번 받으면 영원히 재사용).
- **counts 재구축**: 기존 mentions가 있으면 `python3 scripts/83_v7_rebuild_counts.py --mode all`로 URL distinct 카운트를 다시 만들 수 있다(기존 counts 덮어씀). 단, 별칭 규칙 변경 이전 mentions는 오탐이 남아 있으므로 §4.2-1 결론(재스캔)을 따른다.
- **별칭 감사**: `python3 scripts/84_v7_alias_audit.py --mode sample` → `results/v7_news_alias_audit_sample.csv`(종목별 상위/하위·사용 별칭·결측 플래그). 재스캔 후 이 감사표를 눈으로 확인한다.
- 주의: 이 실행 환경은 셸 호출이 끝나면 자식 프로세스가 정리된다(nohup·setsid 모두 실패) → **호출을 300초 이내로 끊어 반복**해야 한다. 전량 정밀 백필은 백그라운드가 유지되는 환경(로컬 PC·서버)에서 돌리는 것을 권장.

---

## 8. 라이브(상시) 수집 설계 — 매일 쌓는 뉴스

### 8.1 스크립트·명령
`scripts/82_v7_news_live_collect.py` (1회 실행 = 최근 구간 증분 수집, 멱등·재개 가능)

```bash
cd work/quant-backtest-v7
# 최소 구성: GDELT 증분 + Google News RSS (키 불필요)
python3 scripts/82_v7_news_live_collect.py

# 네이버 키가 금고에 준비되면(환경변수로 주입) — 먼저 스모크 테스트(키 없으면 skip)
python3 scripts/85_v7_naver_smoke.py --with-datalab
export NAVER_CLIENT_ID=...      # API HUB Client ID  → X-NCP-APIGW-API-KEY-ID
export NAVER_CLIENT_SECRET=...  # API HUB Client Secret → X-NCP-APIGW-API-KEY
python3 scripts/82_v7_news_live_collect.py --with-datalab
```
- **권장 주기**: 매일 **08:10 KST**(전날 08:00~당일 08:00분 수집) 1회. 필요하면 20:10 KST 추가(같은 스크립트; 중복은 링크·타임스탬프로 제거).
- `--with-datalab`은 선택(DataLab 검색량 지수; 네이버 키 필요).
- ⚠ 2026-12-24 첫 시험 수집분(`data/news_live/`, gitignore)은 구 버그(RSS `when` 미적용, 구 별칭·counts 스키마)로 오염됐다 → 새 코드로 다시 받는다.

### 8.2 각 소스 동작·한도
| 단계 | 동작 | 한도·주의 |
|---|---|---|
| GDELT 증분 | state(`data/news_live/state/gdelt_state.json`)의 `last_ts` 이후 15분 파일(영문·번역판)만 받아 종목 언급 행 누적, counts는 mentions에서 URL distinct로 재계산해 덮어씀(멱등). 20분 지연분은 제외 | 1일 192파일 약 520MB~1GB 다운로드(실측 226MB/s면 수 초~수십초), 파싱 ~40초. **`last_ts`는 그 ts의 모든 kind가 다운로드·파싱 성공한 연속 구간까지만 전진**(한쪽 kind 파싱 실패도 ts 실패로 유지; 실패 ts 앞에서 멈춰 다음 실행 재시도). **라이브 404 영구 결손**은 유예 `--gdelt-404-grace-h`(기본 24h) 경과 후 state `missing_ts`에 기록하고 전진(최근 404는 대기). 언급 0건인 성공일도 빈 parquet을 남겨 '관측된 0건' 기록 |
| Google News RSS | 유니버스 상위 200종목(시총순)의 국문·영문 이름으로 `"종목명" when:1d` 검색(최대 400요청, 0.6초 간격) | 공식 한도 없음(비공식), 쿼리당 최대 100건 → 상한 도달 시 과소집계, 429 간헐(재시도 내장). 구 코드의 `q="종목명 1d"`(검색어 1d) 버그 수정 → `when:1d` 연산자 |
| NAVER 뉴스 검색 | 종목명으로 `sort=date`, display 100, start 1..1000 (기본 1페이지) | 하루 25,000회(전체 검색 API 합산), 날짜 필터 없음 → 오늘 이후만. 키 없으면 자동 건너뜀. `naver_max_stocks`는 **시총순** 상위 N. **엔드포인트·`format=json` 파라미터 미검증(TODO)** → 키 발급 후 `scripts/85_v7_naver_smoke.py` 1콜 스모크 테스트 통과 전에는 "동작한다"고 쓰지 않는다 |
| NAVER DataLab 트렌드 | 4종목 + 기준 '코스피' 5그룹으로 일간 ratio 조회(206콜/일). **수집 날짜 기본 T-1(전일 확정값)**=`--datalab-date`; 당일 장중 미완성 ratio는 쓰지 않는다. `ratio_norm=ratio/bench_ratio`, `bench_ratio<5`면 결측(None) | 월 50,000회, ratio는 요청 내 최댓값 100 상댓값(기준 키워드 병기로 비교). 같은 날짜 재수집은 마지막 값으로 대체(`keep=last`). 경로 미검증(TODO, 스모크 테스트 대상) |

### 8.3 왜 매일 쌓나 (분기 리밸런스와의 관계)
- 공식 신호는 분기 말 sd 기준이지만, **sd 시점의 대상일까지 매일 누적해 두면** 피처 계산 시점을 sd−1일로 자를 수 있어 룩어헤드가 구조적으로 차단된다.
- 중간 점검(월간 노출 게이트·보유 종목 뉴스 급증)과 결측(수집 실패일) 조기 발견, 그리고 리밸런스 직전 데이터 완비에 쓴다. 수집이 며칠 비어도 아래처럼 이어받는다: GDELT는 `last_ts`부터 자동 재개, RSS·Naver는 실행 시점 최근 1일(백필 불가 — 빠진 날은 결측으로 표시).

### 8.4 네이버 API HUB 발급 절차 (사용자가 직접; 아직 신청 안 함)
1. `https://console.ncloud.com` 로그인(네이버 아이디 가입 가능, 최초 가입 시 본인확인).
2. 좌측 상단 Menu → **All Services → Application Services → NAVER API HUB** (안 보이면 우측 상단 리전&플랫폼 한국 선택).
3. **Subscription → 서비스 이용 신청** → 약관·개인정보 제3자 제공 동의 체크 → 확인.
4. **Application → Application 등록** → API 선택: **NAVER 검색 > 뉴스** + **Data Lab > 검색어 트렌드** → 다음 → Application 이름(영문·숫자·`-`, 20자 이내) → 완료.
5. Application Management → **[인증 정보]** → **Client ID**(= `X-NCP-APIGW-API-KEY-ID`)와 **Client Secret**(= `X-NCP-APIGW-API-KEY`) 복사.
6. 금고에 named secret으로 저장(예: `NAVER_API_HUB_CLIENT_ID`, `NAVER_API_HUB_CLIENT_SECRET`) → 라이브 스크립트 실행 시 env `NAVER_CLIENT_ID`/`NAVER_CLIENT_SECRET`로 주입.
- 요금: 현재 한시적 무료(유료 전환 시 사전 공지). 월 최대 호출: 뉴스 775,000건, 검색어 트렌드 50,000건.
- 과거 developers.naver.com 키는 2026-07-31 전 발급분만 2027-06-30까지 사용 가능하며, 신규 신청은 위 API HUB만 가능.

---

## 9. 리스크와 한계 (명시)
1. **무료 전 기간 소스는 GDELT 하나**: 커버리지·매칭 오탐·번역 언어 품질이 피처 품질을 좌우한다. 빅카인즈 수준의 국내 뉴스 전량은 유료(약 129만 원/월~) 또는 수동(약관상 자동수집 금지)뿐이다.
2. **커버리지 편중**: 해외 영문 보도는 대형주에 몰려 있다(Apple 1,732/일 vs Samsung Electronics 39/일 vs 중소형 0~4/일). 일별 Z는 노이즈가 크므로 30일 Z·급증 더미를 주로 보고, 소형주는 결측(중립) 처리된다.
3. **표본 스캔 편향**: UTC 00시(1/24) 표본은 한국 오전·미국 저녁 보도가 과대, 유럽 야간이 과소(§4.2). 매일 같은 시각이라도 요일·이벤트 상호작용으로 일별 Z가 중립이라는 보장은 없다. 표본 카운트는 ×24로 확대하지 않는다(§5). 7일 Z는 정밀 백필 전에는 신뢰하지 않는다.
4. **수집 규모**: 전량 정밀 7.20TB·810,802파일(다운로드 8.7h + 파싱 3~5h), 표본 전 기간 약 2시간. 이 환경에서는 백그라운드가 안 돼 끊어 실행 필요.
5. **별칭 한계**: 2글자 한국어 이름 제외(72종목, `kr_alias=false` → n_ko/n_all 결측), 동일 브랜드 복수 종목 중복 카운트, 매체·URL 제외로 본문 엔티티가 추출되지 않은 기사는 놓칠 수 있음, 신디케이션 중복(다른 URL 같은 본문)은 URL distinct로 못 거름.
6. **사명 변경 시점(look-ahead)**: 현재 종목명·현재 DART 영문명을 2015년까지 소급 적용 → 사명 변경 종목은 과거 기사를 놓치고, 미래 이름으로 과거를 매칭하는 가벼운 룩어헤드가 남는다(무료 PIT 사명 이력 부재).
7. **별칭 규칙 변경으로 기존 표본 무효**: 2026-12-24 P0/P1 수정 전 스캔한 391일 mentions는 구 규칙(매체·URL 포함, 구 별칭 사전) 결과라 재스캔 전까지 피처 빌드에 쓸 수 없다(§4.2-1).
8. **GDELT DOC API 불안정(429)** → DOC API 기반 대량 쿼리는 채택하지 않음.
9. **NAVER API HUB·DataLab 경로·파라미터 미검증** → `scripts/85_v7_naver_smoke.py` 스모크 테스트 전에는 동작 보장 없음(키 없으면 skip).
10. **탐색량(DSR)**: 뉴스 신호 수·변형 수를 N에 가산해 기록. IC에서 본 피처 전부를 N에 넣는다.
11. **남은 P1/P2(이번 미반영)**: 정밀 모드에서 파일 1개 404면 하루 전체 결측 처리(191/192 파일이 있어도 버림 — 부분 관측·커버리지 기록은 다음 개선; done 마커에 `n_expected`·`coverage`는 기록하도록 함), masterlist에 한쪽 kind만 있는 ts 구분, 하루치 zip 통째 메모리 적재(스트리밍 미적용), 패널 빌드의 KST 변환 구현(스크립트 미작성), DSR N 세분화는 IC 단계 문서화.

---

## 10. 다음 단계 (순서)
1. **별칭 규칙 확정·표본 재스캔**: 새 별칭 사전으로 391일(+시험 2일) 표본 재스캔(약 15~20분, §7 명령) → `scripts/84_v7_alias_audit.py --mode sample`로 상위/하위 오탐 눈으로 확인.
2. **표본 스캔 완료**(약 2시간; 4샤드, `--max-seconds 260` 반복) 또는 정밀 백필(백그라운드 유지 환경에서 `scripts/81`).
3. **일별 패널 빌드** 스크립트: `mentions*`/`counts*` → 종목×일 기사 수(`n_en`,`n_ko`,`n_all`, tone 평균; ts→KST 귀속; `kr_alias=false` 결측 처리; 표본은 원시 카운트 그대로) → SD 시점 7/30일 Z·급증·감성·결합 피처(`results/v7_news_features_*.parquet`).
4. **IC 선행 진단**(§6.1) → `results/v7_news_ic_*.csv` 보고. 유의한 피처가 없으면 여기서 중단(사전등록 취지).
5. IC 유의 시 **사전등록 문서 커밋 → 백테스트 3변형 → 승격 판정(§6.3)**.
6. **라이브 수집 예약 등록**(main): 매일 08:10 KST `scripts/82_v7_news_live_collect.py`; 네이버 키 발급 후 `scripts/85_v7_naver_smoke.py` 1콜 검증 → `--with-datalab` + env 주입.
7. 뉴스 피처의 v6 병합 후 재검증(기준선·규칙 동일).

---

## 11. 파일 목록 (이번 작업)
- `results/v7_news_feature_plan.md` — 이 문서
- `results/v7_news_source_comparison.csv` — 소스 비교표(18행, 출처·확인일)
- `results/v7_news_probe.csv` — 소스 접근성 프로브 실측 로그(GDELT DOC 429/200, 원본 파일 HEAD, Google RSS, Alpha Vantage, Naver 401)
- `results/v7_news_gdelt_gkg_day_sample_2024-01-02.csv` — 하루 전 시간대 표본(영문+번역) 언급 수
- `results/v7_news_alias_audit_sample.csv`, `results/v7_news_alias_audit_precise.csv` — 별칭 매칭 감사(종목별 상위/하위·별칭 상태; 구 규칙 스캔분)
- `scripts/78_v7_news_source_probe.py` — 프로브 스크립트
- `scripts/79_v7_gdelt_gkg_day_scan.py` — GKG 하루치 키워드 스캔(간단 버전)
- `scripts/80_v7_gdelt_gkg_backfill.py` — 824종목 별칭 매칭·백필(정밀/표본, 재개 가능; 리뷰 P0·P1 반영)
- `scripts/81_v7_backfill_launch.sh` — 정밀 백필 4샤드 런처
- `scripts/82_v7_news_live_collect.py` — 라이브 수집(GDELT 증분 + Google RSS + NAVER 뉴스/DataLab; 리뷰 P0·P1 반영)
- `scripts/83_v7_rebuild_counts.py` — mentions에서 counts(URL distinct) 재구축
- `scripts/84_v7_alias_audit.py` — 별칭 매칭 감사 리포트
- `scripts/85_v7_naver_smoke.py` — NAVER API HUB 1콜 스모크 테스트(키 없으면 skip)
- `tests/test_v7_news_pipeline.py` — 리뷰 반영 단위 테스트 10종
- 캐시(커밋 안 함): `work/quant-backtest-v7/cache/news/…`, `data/news_live/…`
