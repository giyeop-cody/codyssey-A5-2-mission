# A5-2 미션 학습 맵 — 고객 군집화 + SHAP 해석

> 자동 생성(`hub/tools/gen_mission_repos.py`) · 원본: [studylog `docs/04-plan.md`](https://github.com/giyeop-cody/codyssey-A5-2-studylog/blob/main/docs/04-plan.md) ·
> 과정 전체 맵·태스크 보드는 [hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub) `docs/02·03`. **이 파일은 발췌본이다.** 2026-12-08: 미션 원문 갱신(6·7·8절)과 K=4 재결정에 맞춰 게이트·태스크의 실측값만 손으로 갱신했다([docs/16](16-mission-update-2026-12-08.md)).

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
| A5-2 | G1 K 결정 | k=2~8 WCSS+실루엣+크기 표, 선택 근거 | RobustScaler · 실루엣 최대 **k=2 (0.1689)** = 연체횟수 단일 분할(ARI 1.000) → S3 해석 가능성 탈락 · 실루엣 2위 **k=4 (0.1422)** = 엘보 knee 4 일치 · 시드 ARI 최저 0.987 → 선택 PASS — `reports/gates.json` |
| | G2 차원 축소 | PCA 산점도에 설명분산 각인 | PC1 21.3% + PC2 21.1% → 2D **42.3%** 축 라벨·제목 각인 PASS — `reports/gates.json` |
| | G3 해석 정확성 | SHAP 재현 오차 ≤1e-6 | \|base+Σφ−p̂\| 최대 **2.89e-15**(test n=2,000 · A5-1 RF 재현 · base 0.1201) PASS — `mission:reports/gates.json` (종전 6.88e-15 는 probe 모델) |

## 3. 태스크 보드 (이 미션분)

| ID | 태스크 | 산출물 | 완료 기준 | h | 선행 | 상태 |
|---|---|---|---|---|---|---|
| A5-2-T1 | 정책 준수 확인 | 검증 로그 | csv 해시 = A5-1과 동일, 컬럼 추가/병합/증강 **0건**, 타깃 열 제외 목록 → **실측**: `data_gen.py` = 원문 코드블록·A5-1 원본과 바이트 일치(sha256 `12a54b54…`), csv sha256 `4ddf83dd…` = A5-1 기록 · run 전후 csv 무변경 · 군집 입력 6열·타깃 0(섞으면 실패하는 테스트) — mission `tests/test_mission.py` | 2 | G3 | ☑ |
| A5-2-T2 | 스케일링 | `src/cluster.py` | Standard vs Robust 비교 1표 + 무스케일 변화 서술 → **실측**: RobustScaler 채택(소득 꼬리·이산 연체횟수) · 비교표 `reports/k_selection.json` scaling_compare | 4 | T1 | ☑ |
| A5-2-T3 | k 스윕 | `figures/01_k_selection.png` + 표 | k=2~8 전부 → **실측**: 실루엣 k2 0.1689 · k3 0.1381 · k4 0.1422 · k5 0.1317 + 부트스트랩 sd·크기·시드 ARI — `reports/k_sweep.csv` | 8 | T2 | ☑ |
| A5-2-T4 | K 선택 근거 | 결정 문단 | 원문 가이드 3단계(S1 실루엣 상위 2 → S2 엘보 ±1 → S3 해석 가능성·안정성) → **실측**: k=4 선택, k=2 는 S2·S3 탈락 — `reports/k_selection.json` trace · README §3 | 3 | T3 | ☑ |
| A5-2-T5 | PCA 시각화 | `figures/02_pca_clusters.png` | EVR 각인 → **실측**: 2D 42.3% · C0(소득)·C3(연체 2회+)는 분리, C1·C2(카드 수 축, 2D 에 0.3%)는 겹침을 README 에 명시 · 3D 보조 59.3% | 6 | T3 | ☑ |
| A5-2-T6 | 대안 군집 2종 | DBSCAN/Ward 표 | **실측**: Ward 실루엣 0.0717(ARI vs K-Means 0.193) · DBSCAN 노이즈 23.6/11.4/3.6/2.0% · 연체 단계와 ARI 최대 0.992 — `reports/algo_compare.json` | 5 | T3 | ☑ |
| A5-2-T7 | 페르소나 | README §5 | 군집당 3줄 + z 근거 → **실측**: C0 고소득 안정형 2,854명(0.2%) / C1 카드 소수 보유형 2,850명(12.6%) / C2 저소득 다카드형 3,336명(13.8%) / C3 다회 연체 위험형 960명(39.1%) · \|z\|≥0.5 만 이름에 쓰는 규칙을 테스트로 고정 | 7 | T4 | ☑ |
| A5-2-T8 | SHAP 검증 | `xai.py` | efficiency \|base+Σφ−p̂\| = **6.88e-15** ≤ 1e-6 → **실측**: efficiency \|base+Σφ−p̂\| 최대 **2.89e-15**(test n=2,000) · base 0.1201 = train 양성률(클래스 1 축) — `reports/gates.json` G3 | 6 | G2,T7 | ☑ |
| A5-2-T9 | Global 해석 | `shap_summary.png` | mean\|SHAP\| 소득 0.0945 > 연체 0.0639 > 부채 0.0589, RF importance와 순위 뒤바뀜(age/spending) 서술 → **실측**: mean\|SHAP\| 소득 0.0893 > 연체 0.0662 > 부채 0.0514(상위3 = 96.7%) · 순위 = RF importance 순위(기대 '순위 뒤바뀜'은 probe 모델 산물) — `figures/04_shap_summary.png` | 6 | T8 | ☑ |
| A5-2-T10 | Local·dependence | waterfall/force + dependence 3변수 | **실측**: 거절 row 5778(C3, p 0.6202) · 승인 row 9095(C2, p 0.0175) + Force HTML + 군집 대표 4명 · dependence 3장(소득 전환 3,883 · 연체 계단 · 부채 0.576) · 클래스 축 `[:, :, 1]` | 8 | T8 | ☑ |
| A5-2-T11 | 비즈니스 리포트 | README 11절 | **실측**: 문제·데이터·K·군집표·페르소나·Global·Local·Dependence·제언(대상/메시지/액션 표)·한계·알고리즘 비교·보너스 1 · `cross_check_readme.py` 숫자 전수 대조 0 불일치 | 8 | T10 | ☑ |
| A5-2-T12 | 재현·채점 | `analysis_clustering.py` → `analysis_shap.py` | **실측**: Python 3.10·3.13 재실행 · `check_mission.py` 원문 43/43 · 보너스 2/2 · STRICT pytest 34 passed · 라벨잡음 상한(오라클 AUC 0.9502 vs RF 0.9418) | 3 | T11 | ☑ |

## 4. 위험 · Plan B (studylog 04-plan 의 원본 표를 그대로 옮긴 것)

| 위험 | 대응 |
|---|---|
| shap 버전 API(실측: (n,feat,2), `plots.dependence` 없음) | 버전을 requirements에 고정(`shap==0.49.1` — Python 3.10~3.13 지원) + 대체 함수명을 가이드에 명시 |
| 실데이터 군집이 약함(실루엣 0.138) | **그걸 결론으로 쓴다.** 대신 ' 꼬리군 963'과 '연체 이력 군집'을 발견으로 보고 |
| PCA 산점도가 지저분 | 원본축 pairplot + 3D로 보완, EVR %를 캡션에 |
| K-Means 불안정(초기화) | `n_init=10`, 시드 고정, 5회 재실행해 군집 크기 변동 계수 보고 |
| 시간 초과 | 보너스 Streamlit 삭제, P5/P6(SHAP)·P4(페르소나) 유지 |

## 5. 진행 규칙 (세 개만)

1. 검증 파일(테스트·표)을 **먼저** 만든다. `tests/` 가 이 레포의 1번 산출물이다.
2. 리포트에 적는 모든 숫자는 이 레포가 실행해서 만든 파일(`reports/*`)에서 복사한다. 예상치는 '예상'으로 적는다.
3. 명세 최소치에 못 미치면 숨기지 않고 갭 표를 README에 둔다.

