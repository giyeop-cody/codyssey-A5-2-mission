# A5-2 미션 학습 맵 — 고객 군집화 + SHAP 해석

> 자동 생성(`hub/tools/gen_mission_repos.py`) · 원본: [studylog `docs/04-plan.md`](https://github.com/giyeop-cody/codyssey-A5-2-studylog/blob/main/docs/04-plan.md) ·
> 과정 전체 맵·태스크 보드는 [hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub) `docs/02·03`. **이 파일은 발췌본이며 손으로 갱신하지 않는다.**

## 1. 단계 (시간·산출물·Done)

| 단계 | 시간 | 산출물 | Done |
|---|---|---|---|
| P0 데이터·정책 준수 확인 | 4h | 원본 csv 그대로 사용 검증(csv 해시), 타깃 제외 리스트 | 컬럼 추가/병합/증강 0건 |
| P1 스캐폴드·스케일링 | 6h | `prep.py`(StandardScaler, Robust 비교) | 스케일링 전후 군집이 어떻게 바뀌는지 1표 |
| P2 K 스윕 | 10h | `elbow_silhouette.png` + 표(k, WCSS, 실루엣, 크기) | k=2~8 전부, 무스케일 비교 포함 |
| P3 PCA·시각화 | 8h | `pca_clusters.png`(EVR 각인) + pairplot | EVR 문구 포함 여부로 요구 충족 |
| P4 페르소나 | 8h | `personas.md` (군집당 3줄, 근거 열) | 표가 지지 않는 형용사 제거 |
| P5 SHAP 검증·Global | 10h | `xai.py`, `shap_summary.png`, efficiency 오차 | \|base+Σφ−p̂\| ≤1e-6 확인 |
| P6 SHAP Local·Dependence | 10h | waterfall(승인/거절), dependence | 클래스 축 선택 처리, 변수 3개(상위2+의미1) |
| P7 비즈니스 리포트 | 10h | README 7섹션, 제언(대상/메시지/액션) | 그래프마다 해석 문장 |
| P8 재현·자가채점 | 4h | `run_all.py`, 체크 | ALL PASS |
| 보너스 | 10h | Streamlit app.py / 알고리즘 비교표 | DBSCAN·Agglo 표는 이미 확보 |

## 2. 통과 게이트 — 이 숫자가 나오면 끝

| 미션 | 게이트 | 통과 조건(측정) | 근거 실측값 |
|---|---|---|---|
| A5-2 | G1 K 결정 | k=2~8 WCSS+실루엣+크기 표, 선택 근거 | 실루엣 최대 **k=2 (0.1375)** → R1 제외(overdue 단일 분할 ARI 1.000) · 선택 **k=4 (0.1291)** = R2 안정성 통과 유일(시드 ARI 최저 0.959) · 963명 군집 = overdue≥2 전원 PASS — `mission:reports/gates.json` (종전 0.1380/0.1284 는 셔플 누락 데이터 값) |
| | G2 차원 축소 | PCA 산점도에 설명분산 각인 | PC1 17.5% + PC2 17.1% → 2D **34.6%** 축 라벨·제목 각인 PASS — `mission:reports/gates.json` |
| | G3 해석 정확성 | SHAP 재현 오차 ≤1e-6 | \|base+Σφ−p̂\| 최대 **2.89e-15**(test n=2,000 · A5-1 RF 재현 · base 0.1201) PASS — `mission:reports/gates.json` (종전 6.88e-15 는 probe 모델) |

## 3. 태스크 보드 (이 미션분)

| ID | 태스크 | 산출물 | 완료 기준 | h | 선행 | 상태 |
|---|---|---|---|---|---|---|
| A5-2-T1 | 정책 준수 확인 | 검증 로그 | csv 해시 = A5-1과 동일, 컬럼 추가/병합/증강 **0건**, 타깃 열 제외 목록 → **실측**: `data_gen.py` = 원문 코드블록·A5-1 원본과 바이트 일치(sha256 `12a54b54…`), csv sha256 `4ddf83dd…` = A5-1 기록 · run 전후 csv 무변경 · 군집 입력 6열·타깃 0(섞으면 실패하는 테스트) — mission `tests/test_mission.py` | 2 | G3 | ☑ |
| A5-2-T2 | 스케일링 | `prep.py` | Standard vs Robust 비교 1표 + 무스케일 변화 서술 → **실측**: `src/cluster.py`(파일명 `prep.py` 아님) · 4,000행 표본 k=4: 무스케일 → 소득 지배(ARI 0.953·실루엣 0.5292) / Standard 0.1278 / Robust 카드 지배 0.1425 — `reports/clusters.json` scaling_compare | 4 | T1 | ☑ |
| A5-2-T3 | k 스윕 | `elbow_silhouette.png` + 표 | k=2~8 전부(기대 실루엣 최대 **k=2 0.1380**, k=4 0.1284, 꼬리군집 ~950이 k=4,5,6,8 반복) → **실측**: k=2~8 전체 10,000 실루엣(n_init 50) k2 **0.1375** · k4 0.1291 · k6 0.1330 + 부트스트랩 sd·크기·시드 ARI — `reports/k_sweep.csv` (기대 0.1380/0.1284 는 셔플 누락 데이터 값 · '꼬리군 ~950' = overdue≥2 전원 963명, 이상치 아님) | 8 | T2 | ☑ |
| A5-2-T4 | K 선택 근거 | 결정 문단 | elbow·실루엣·해석가능성 3축 비교, "해석 위해 k=4"처럼 **의사결정**을 명시 → **실측**: 사전 고정 규칙 R1~R5 — k=2 R1 제외(overdue 단일 분할 ARI 1.000) · R2 통과 k=4 뿐(시드 ARI 최저 0.959, 차순위 k7 0.678) · knee k5(0.2426)≈k4(0.2410) — `reports/k_selection.json` trace | 3 | T3 | ☑ |
| A5-2-T5 | PCA 시각화 | `pca_clusters.png` | EVR 각인(1성분 ≈0.17, 2D **34.6%**) → "산점도 혼선은 알고리즘 실패 아님" 서술 → **실측**: `figures/02_pca_clusters.png` 축·제목에 EVR 각인 PC1 17.5% + PC2 17.1% = **34.6%** · 2D 가 담는 overdue 분산 5.6% → C3(다회 연체형)은 산점도에서 안 보임을 README 에 명시 | 6 | T3 | ☑ |
| A5-2-T6 | 대안 군집 2종 | DBSCAN/Agglo 표 | 기대: DBSCAN 노이즈 **97.5%**, Agglo 실루엣 0.1367 → **실측**: Ward 실루엣 0.0747(ARI vs K-Means 0.158) · DBSCAN eps=k-거리 분위 4종 노이즈 22.8/11.4/3.6/1.9% · ARI vs overdue 수준 0.771~0.993 — `reports/algo_compare.json` (기대 '노이즈 97.5%'·'Agglo 0.1367' 은 임의 eps·셔플 누락 데이터 산물로 정정) | 5 | T3 | ☑ |
| A5-2-T7 | 페르소나 | `personas.md` | 군집당 3줄 + 근거 열. 기저: k=2 소득 5054 vs 5020(차이 0.7%)인데 연체 1.287 vs 0, 리스크 22.8% vs 5.0% → **표가 지지 않는 형용사 금지** → **실측**: 군집당 3줄 + z 프로파일 근거 · C0 저부채 안정형 3,349명(연체율 3.1%) / C1 청년 고부채 10.9% / C2 장년 고부채 14.6% / C3 다회 연체 963명 38.9% · 소득 \|z\|<0.13 → 소득 형용사 금지를 테스트로 고정 | 7 | T4 | ☑ |
| A5-2-T8 | SHAP 검증 | `xai.py` | efficiency \|base+Σφ−p̂\| = **6.88e-15** ≤ 1e-6 → **실측**: efficiency \|base+Σφ−p̂\| 최대 **2.89e-15**(test n=2,000) · base 0.1201 = train 양성률(클래스 1 축) — `reports/gates.json` G3 | 6 | G2,T7 | ☑ |
| A5-2-T9 | Global 해석 | `shap_summary.png` | mean\|SHAP\| 소득 0.0945 > 연체 0.0639 > 부채 0.0589, RF importance와 순위 뒤바뀜(age/spending) 서술 → **실측**: mean\|SHAP\| 소득 0.0893 > 연체 0.0662 > 부채 0.0514(상위3 = 96.7%) · 순위 = RF importance 순위(기대 '순위 뒤바뀜'은 probe 모델 산물) — `figures/04_shap_summary.png` | 6 | T8 | ☑ |
| A5-2-T10 | Local·dependence | waterfall/force + dependence 3변수 | corr(SHAP,소득)=−0.800, 거절 p=0.8593/승인 p=0.0004. 함정: (n,feat,**2**) → 클래스 축 선택, `shap.plots.dependence` 없음 → **실측**: Waterfall 승인(row 6163, p 0.0089)·거절(row 5778, p 0.6202) + Force HTML + 군집 대표 4명 · dependence 3장(소득 전환 3,883 · 연체 0↔1 · 부채 0.576) · corr(SHAP,소득) −0.805 · 클래스 축 `[:, :, 1]` | 8 | T8 | ☑ |
| A5-2-T11 | 비즈니스 리포트 | README 7섹션 | 제언마다 대상/메시지/액션 3요소 + 그래프마다 해석 1문장 → **실측**: README 0~11절(문제·K·군집표·페르소나·Global·Local·Dependence·제언 대상/메시지/액션·한계·알고리즘 비교) · `cross_check_readme.py` 숫자 329개 전수 대조 0 불일치 | 8 | T10 | ☑ |
| A5-2-T12 | 재현·채점 | `run_all.py` | ALL PASS, "Mission 23" 표기 오류를 문서에 명시(레포 이름과 무관) → **실측**: run_all 2회 reports 바이트 동일 · 원격 신규 클론 재실행 동일(Force HTML 2개 무작위 id 제외) · `check_mission.py` 원문 33/33·보너스 2/2 · STRICT pytest 28 passed · 'Mission 23'=A5-1 README §1·§2 명시 · 추가: 라벨잡음 상한(오라클 AUC 0.9502 vs RF 0.9418) `reports/label_ceiling.json` | 3 | T11 | ☑ |

## 4. 위험 · Plan B (studylog 04-plan 의 원본 표를 그대로 옮긴 것)

| 위험 | 대응 |
|---|---|
| shap 버전 API(실측: (n,feat,2), `plots.dependence` 없음) | 버전을 requirements에 고정(`shap==0.52`) + 대체 함수명을 가이드에 명시 |
| 실데이터 군집이 약함(실루엣 0.138) | **그걸 결론으로 쓴다.** 대신 ' 꼬리군 963'과 '연체 이력 군집'을 발견으로 보고 |
| PCA 산점도가 지저분 | 원본축 pairplot + 3D로 보완, EVR %를 캡션에 |
| K-Means 불안정(초기화) | `n_init=10`, 시드 고정, 5회 재실행해 군집 크기 변동 계수 보고 |
| 시간 초과 | 보너스 Streamlit 삭제, P5/P6(SHAP)·P4(페르소나) 유지 |

## 5. 진행 규칙 (세 개만)

1. 검증 파일(테스트·표)을 **먼저** 만든다. `tests/` 가 이 레포의 1번 산출물이다.
2. 리포트에 적는 모든 숫자는 이 레포가 실행해서 만든 파일(`reports/*`)에서 복사한다. 예상치는 '예상'으로 적는다.
3. 명세 최소치에 못 미치면 숨기지 않고 갭 표를 README에 둔다.

