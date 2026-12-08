# A5-2 평가 항목에 맞춘 산출물 개선

> ⚠️ **역사 기록(2026-12-08 이전)**: 이 문서는 K=2(또는 그 이전 K=4·StandardScaler) 시절의 기록이다. 현재 결과와 근거는 [README](../README.md)와 [docs/16](16-mission-update-2026-12-08.md)에 있다. 기록 보존을 위해 내용은 고치지 않았다.

작성일: 2026-10-11

기존 제출물과 evalmap을 대조한 차이를 코드·산출물·재실행 근거로 보완했다. 성능이 낮은 대조군도 보고하고, 과제 조건의 수학적 충돌이나 실기기 미검증을 성공으로 바꾸지 않는다.

## 검증

`TASKMAP_DIR=<codyssey-taskmap> python -m pytest -q` — 28 passed, 1154 warnings in 9.44s

A5-2는 taskmap 원문 코드 대조와 Streamlit AppTest 화면 렌더링까지 28개 테스트를 모두 통과했다.

## Q1-02 — 산출물 보강·분리 한계 유지

**문항 Q1-02**: PCA 시각화 결과에서 군집들이 서로 잘 구분되어 보이는가?

**수정 후 답변**: 원본 6피처와 K=4를 유지하고 설명분산 표시가 있는 PCA 3D와 표준화 원특성 군집 프로파일을 추가했다. 2D 설명분산 34.61%, 3D 51.29%로 여전히 겹침이 있어 잘 분리된다고 답하지 않는다. 데이터/축을 바꿔 분리된 것처럼 만들지 않는다.

**근거**: [scripts/evaluate_projection.py](../scripts/evaluate_projection.py) · [reports/projection-review.json](../reports/projection-review.json) · [figures/pca-3d-supplement.png](../figures/pca-3d-supplement.png) · [figures/cluster-profile-supplement.png](../figures/cluster-profile-supplement.png)

## Q3-01 — 선택 근거 명확화

**문항 Q3-01**: 군집 수(K)를 해당 값으로 결정한 이유를 Elbow와 Silhouette 근거와 함께 설명할 수 있는가?

**수정 후 답변**: 기존 선택 규칙 R1/R2와 K=4를 유지한다. Silhouette 최고 K=2, elbow=5, 단일 연체 규칙 ARI=1 제외, 안정성 후보 K=4라는 순서를 명확히 한다. 보조 그림은 선택 기준을 바꾸지 않으며 자연 군집이 강하다는 근거로 쓰지 않는다.

**근거**: [reports/k_selection.json](../reports/k_selection.json) · [scripts/evaluate_projection.py](../scripts/evaluate_projection.py) · [reports/projection-review.json](../reports/projection-review.json)
