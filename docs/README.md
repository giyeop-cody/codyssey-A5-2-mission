# 문서

A5-2 고객 군집화 + SHAP 해석의 상세 문서입니다. README 는 요약이고, 근거는 이 문서들에 있습니다.

| # | 문서 | 내용 |
|---|---|---|
| 01 | [과제 정의](01-과제-정의.md) | 미션 개요 · 요구사항 대응표 · 데이터 정책 · 평가 관점 |
| 02 | [파이프라인](02-파이프라인.md) | 전체 흐름 · 모듈 책임 · 설계 원칙 · 재현 계층 |
| 03 | [군집화](03-군집화.md) | 스케일링 비교 · K 결정 3단계 · PCA 해석 · 프로파일 · 알고리즘 비교 |
| 04 | [SHAP 해석](04-SHAP-해석.md) | Global · Local(승인/거절·군집 대표) · Dependence · 라벨 잡음 상한 |
| 05 | [비즈니스 제언](05-비즈니스-제언.md) | 군집별 마케팅·리스크 전략 · 실행 우선순위 · 공통 원칙 |
| 06 | [검증](06-검증.md) | 게이트 3종 · 테스트가 검사하는 관계 · 재현성 · 정정 기록 |
| 07 | [보너스와 재현](07-보너스와-재현.md) | Streamlit 대시보드 · 알고리즘 비교 · 재현 가이드 · 트러블슈팅 |
| 08 | [학습 기록](08-학습기록.md) | 공부 순서(Day 1~7) · 구현 순서(P0~P8) · 가설 12건 · 회고 |
| 09 | [제출 점검](09-제출-점검.md) | 요구사항 43항목 대응 · 갭 9건 · 남은 과제 · 5분 확인 순서 |

## 숫자의 출처

README·문서의 수치는 모두 `reports/*.json` 에서 인용합니다. 손으로 옮겨 적은 값은
`scripts/cross_check_readme.py` 가 실패로 잡습니다.

| 파일 | 내용 |
|---|---|
| `reports/data_facts.json` | 데이터 해시·행/열·연체율·환경 버전 |
| `reports/k_selection.json` | K 스윕 표 · K 결정 추적 · 스케일링 비교 |
| `reports/clusters.json` | 군집 프로파일 · z-프로파일 · PCA EVR·로딩 |
| `reports/model.json` | A5-1 모델 재현 결과(GridSearch 포함) |
| `reports/xai.json` | Global 순위 · 사례 6건 · Dependence 표 |
| `reports/label_ceiling.json` | 라벨 잡음 상한(오라클 p*) |
| `reports/algo_compare.json` | K-Means · Ward · DBSCAN 비교 |
| `reports/gates.json` | 게이트 3종 판정 |
