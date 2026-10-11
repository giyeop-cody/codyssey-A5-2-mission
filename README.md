# A5-2 — 고객 군집화와 SHAP 설명

<!-- codyssey-links:start -->
## 🔗 Codyssey 연결

| 항목 | 링크 |
|---|---|
| **과제** | **A5-2** — AI가 왜 그런 결정을 했는지 이유를 사람에게 설명해주게 하기 · 심화(Advanced) 「AI/SW 심화」 · 표데이터 ML·해석(XAI) · 80h |
| 미션 원문 (정의서) | [`A5-2/a5-2-description.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A5-2/a5-2-description.md) · [`A5-2-mission.jpg`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A5-2/a5-2-mission.jpg) · [`meta.json`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A5-2/meta.json) |
| 이 과제 연결 카드 | [`A5-2/links.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A5-2/links.md) |
| 전체 연결 대장 | [`LINKS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/LINKS.md) · 진행 현황 [`PROGRESS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/PROGRESS.md) · [원문 API URL 41개](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/codyssey-all-urls.md) |
| 과정 허브 | [codyssey-A-studylog-hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub) `missions/A5-2/` · `repos/A5-2/` 서브모듈 |
| 통합 레포 | [codyssey](https://github.com/giyeop-cody/codyssey) → `A5-2/`(제출물) · `A5-2-studylog/`(학습기록) 서브모듈 |
| A→M 연결 | [codyssey-AI-Applied](https://github.com/giyeop-cody/codyssey-AI-Applied) '다음 단계 (M 과정 연결)' |
| 같은 과제의 다른 레포 | <sub>학습기록(스터디)</sub> [giyeop-cody/codyssey-A5-2-studylog](https://github.com/giyeop-cody/codyssey-A5-2-studylog) 🔒 |
| 같은 과목 다른 과제 | [A5-1](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A5-1/links.md) |

> 🔒 = 비공개 레포. 상태·pin 커밋은 연결 카드와 `PROGRESS.md` 에 있다. 이 표는 2026-10-10 기준이며 미션 원문 3종은 원본 데이터라 진행 상태를 쓰지 않는다.
<!-- codyssey-links:end -->

## 실행

```bash
pip install -r requirements.txt
python scripts/run_all.py
python scripts/evaluate_projection.py
python scripts/record_gates.py
python scripts/check_mission.py
python scripts/cross_check_readme.py
MISSION_STRICT=1 python -m pytest -q
streamlit run app.py
```

## 문제와 데이터 정책

원문 생성기와 finance_data.csv를 그대로 사용한다. 군집에는 6개 입력만 사용하고 credit_score·is_overdue는 제외한다. RobustScaler는 중앙값과 IQR로 스케일링하며 원본 행·값을 바꾸지 않는다. A5-1 채택 모델을 GridSearch까지 재현했고 확률과 변수 중요도가 일치한다.

## K 선택과 군집 요약

기존의 단일 변수 분할 제외 규칙은 원문에 없는 추가 제약이었다. 원문의 실루엣 최댓값 우선을 복원하고 ARI는 해석용 진단으로 남겼다. 전처리 변경 이유는 소득의 긴 꼬리와 연체횟수의 이산 분포를 다루기 위함이며, 타깃은 전처리와 K 선택에 쓰지 않았다.

| K | 전체 실루엣 | 인원 |
|---|---|---|

| **2** | 0.1689 | 6,069 / 3,931 |

| 3 | 0.1381 | 3,689 / 3,137 / 3,174 |

| 4 | 0.1422 | 2,854 / 2,850 / 3,336 / 960 |

| 5 | 0.1317 | 2,207 / 2,331 / 961 / 2,443 / 2,058 |

| 6 | 0.1295 | 1,794 / 1,777 / 1,760 / 954 / 1,958 / 1,757 |

| 7 | 0.1282 | 1,277 / 1,502 / 1,485 / 1,533 / 951 / 1,650 / 1,602 |

| 8 | 0.1294 | 1,201 / 1,488 / 1,279 / 1,400 / 1,285 / 1,227 / 1,172 / 948 |


실루엣 최대 **0.1689**, K=2. 엘보 knee=4는 보조 근거이며 실루엣과 일치하지 않는다. 단일 변수 연체횟수 분할과의 ARI는 1.000이다. 새로운 잠재 유형을 발견했다고 과장하지 않는다.

![K 선택](figures/01_k_selection.png)

실루엣이 가장 높은 K를 선택했다. ARI 그림은 시드 안정성과 단일 변수 의존도를 보여준다.

## 페르소나와 군집 통계

| 군집 | 인원 | 연체횟수 평균 | 사후 실제 연체율 |
|---|---|---|---|

| C0 최근 연체 없음 | 6,069 | 0.000 | 5.0% |

| C1 최근 연체 경험 | 3,931 | 1.287 | 22.8% |


![프로파일](figures/03_cluster_profile.png)

C0는 최근 연체가 없는 집단이고 C1은 최근 연체 경험이 있는 집단이다. 연령이나 소득 차이가 작으므로 그 차이를 페르소나 이름에 붙이지 않는다. 사후 연체율은 번호와 해석용이며 학습 입력이 아니다.

![PCA](figures/02_pca_clusters.png)

2D 설명분산은 42.3%이다. RobustScaler에서 PC1·PC2가 소득과 연체횟수의 정보를 담아 연체 0회와 1회 이상인 두 군집의 띠가 구분된다. 전체 피처 공간의 완전 분리나 예측 정확도를 뜻하지 않는다. 원본 피처 프로파일도 함께 확인한다.

## Global SHAP 해석

![Summary](figures/04_shap_summary.png)

상위 변수는 annual_income, overdue_count_6m, debt_ratio이며 전체 mean|SHAP|의 96.7%이다. 소득 증가는 위험을 낮추고 연체횟수·부채비율 증가는 위험을 높이는 경향을 보인다. 이는 합성 데이터의 생성 규칙을 복원한 결과이며 인과 관계를 증명하지 않는다. test 전체의 |base+Σφ−p| 최대 오차는 2.89e-15이다.

## Local 승인·거절 사례

규칙은 test 중 거절 확률 이상 또는 승인 확률 이하 고객 중 군집 중심에 가장 가까운 사례 선택이다. 거절 후보는 132명이다.

### 거절: csv 4779 행 · C1 · P(연체) = 0.5334

![거절](figures/05_waterfall_reject.png)

실제 라벨은 0이다. 예측과 실제 라벨이 일치한다고 가정하지 않는다.

| 변수 | 입력 | SHAP 기여 |
|---|---|---|

| annual_income | 3149.00 | +0.1977 |

| overdue_count_6m | 1.00 | +0.1103 |

| debt_ratio | 0.67 | +0.0924 |

| age | 51.00 | +0.0073 |

| spending_score | 60.00 | +0.0028 |

| credit_card_count | 6.00 | +0.0028 |

기준 확률에 위 기여를 더하면 예측 확률이 된다. 양의 기여는 연체확률을 올리고 음의 기여는 낮춘다.

### 승인: csv 9240 행 · C0 · P(연체) = 0.0144

![승인](figures/06_waterfall_approve.png)

실제 라벨은 0이다. 예측과 실제 라벨이 일치한다고 가정하지 않는다.

| 변수 | 입력 | SHAP 기여 |
|---|---|---|

| overdue_count_6m | 0.00 | -0.0514 |

| debt_ratio | 0.44 | -0.0310 |

| annual_income | 4381.00 | -0.0223 |

| age | 48.00 | -0.0005 |

| credit_card_count | 5.00 | -0.0004 |

| spending_score | 54.00 | -0.0001 |

기준 확률에 위 기여를 더하면 예측 확률이 된다. 양의 기여는 연체확률을 올리고 음의 기여는 낮춘다.


군집 C0 대표: csv 9240 행, P=0.0144.

![대표 C0](figures/10_persona_local_C0.png)


군집 C1 대표: csv 7769 행, P=0.1146.

![대표 C1](figures/10_persona_local_C1.png)

## 8. Dependence Plot (상위 2 + 비즈니스 1)

변수 선택(원문 L111): Summary 상위 2개 = annual_income, overdue_count_6m(코드가 순위에서 자동 선택) + 비즈니스 의미 = debt_ratio(DSR 규제와 직결). 색 = SHAP 이 추정한 상호작용이 가장 강한 변수.

![dep income](figures/07_dependence_annual_income.png)

**인사이트(연소득)**: 연소득의 기여는 약 3,883만원에서 부호가 바뀌고, 하위 구간(1,500~2,452만원)은 평균 +0.3002 로 연체확률을 30%p 가량 올린다. 반면 6,049만원 이상 구간은 −0.0828~−0.0885 로 거의 평평하다 — 소득이 일정 수준을 넘으면 더 벌어도 위험은 더 줄지 않는다. 그래서 소득 기준 심사는 '고소득 우대'보다 **약 3,900만원 이하 저소득 구간의 정밀 심사**에 효과가 몰려 있다.

![dep overdue](figures/08_dependence_overdue_count_6m.png)

**인사이트(연체횟수)**: 연체 0회는 −0.0554, 1회 +0.0451, 2회 +0.1889, 3회 +0.2795 로 기여가 계단처럼 오르고, 1→2회 상승폭(+0.1438)이 0→1회(+0.1006)보다 크다. 같은 2회 연체라도 기여가 0.1001~0.3041 로 3배 차이 나는데, 색을 보면 저소득(파랑)일수록 위에 있다 — 연체 이력은 소득이 낮은 고객에게 훨씬 치명적이다. 그러므로 '2회째 연체'를 막는 조기 알림이 가장 비용 대비 효과가 큰 개입 지점이다.

![dep debt](figures/09_dependence_debt_ratio.png)

**인사이트(부채비율)**: 부채비율은 약 0.576 에서 부호가 바뀌고, 0~0.1 구간 −0.0559 에서 0.9~1.0 구간 +0.0925 까지 오르며 0.5~0.7 구간에서 가장 가파르게 뛴다. 같은 부채비율에서 저소득(파랑) 고객의 기여가 고소득보다 크게 벌어진다 — 부채비율 하나의 고정 컷보다 **소득과 함께 보는 DSR 방식**이 이 모델의 판단과 맞는다. 실무적으로 0.5~0.7 구간 고객에게 부채를 조금만 줄여도 판정이 크게 바뀐다는 뜻이라, 대환·상환 유도의 효과가 가장 큰 구간이다.

> 주의: dependence 는 '모델이 그렇게 반응한다'는 것이지 인과가 아니다. 연소득 3,883 같은 전환점은 test 2,000명의 구간 평균을 보간한 값이고(`xai.json` → `dependence`), 트리 모델이라 계단 모양이 섞인다.



## 실행 제언

C0에는 상환 일정 안내와 기존 거래 유지 메시지를 제공한다. C1에는 연체 이력 확인과 상환 계획 상담을 제안한다. 두 군집만으로 승인·거절하지 않고 개별 모델 확률과 SHAP를 확인한다. 개인정보·공정성·실제 정책 검토 없이 이 합성 예제를 실제 대출 정책으로 사용하지 않는다.

## 한계와 추가 실험

군집은 연체 이력의 구분과 거의 같다. PCA는 일부 분산만 보여주며 새로운 고객 유형이나 인과 관계가 아니다. 데이터는 합성이며 실제 고객 모집단에서의 일반화는 검증되지 않았다. 분류 성능은 군집 모양과 별도로 평가한다.

## 알고리즘 비교

DBSCAN과 Ward 비교는 reports/algo_compare.json에 재계산했다. DBSCAN의 노이즈 제외 실루엣은 전체 표본 K-Means 실루엣과 바로 비교하지 않는다.

## 검증 기록

원문·evalmap 기반 변경은 docs/independent-reverification.md와 스터디 로그에 기록한다. 숫자는 reports/*.json에서 가져오며 cross_check_readme.py가 대조한다. 과거 K=4와 겹치는 PCA 설명은 당시 기록으로 남겼고 이 README는 현재 K=2 결과를 설명한다.


최신문항별답변: [독립재검증](docs/independent-reverification.md). 통합전체완료판정 및 커밋·푸시는 남은차이 때문에 보류했다.
