# A5-2 재현 방법

## 환경

- Python 3.10 이상(원문 6절). 2026-12-08 에 Python 3.10.20 과 3.13 (Linux x86_64)에서 아래 전 과정을 다시 실행했다.
- 라이브러리는 `requirements.txt` 하나로 설치한다. 원문 7절에 따라 필수 라이브러리 버전을 고정했다: `scikit-learn==1.6.1`(A5-1 모델 재현의 전제), `shap==0.49.1`(Python 3.10~3.13 휠 제공).
- 예전에 있던 `requirements-verification-lock.txt` · `requirements-macos-intel.txt` 는 여러 미션을 함께 돌린 통합 환경의 덤프(torch·opencv 등 이 미션과 무관한 패키지, shap 0.46 포함)라 이 미션의 버전 명시와 충돌해 삭제했다.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python analysis_clustering.py          # 1단계
python analysis_shap.py                # 2단계(1단계 결과를 이어받음)
python scripts/evaluate_projection.py
python scripts/record_gates.py
python scripts/check_mission.py
python scripts/cross_check_readme.py
TASKMAP_DIR=<codyssey-taskmap 클론 경로> MISSION_STRICT=1 python -m pytest -q
```

`TASKMAP_DIR` 를 주면 `data_gen.py` 가 미션 원문 코드블록과 바이트 단위로 같은지도 검사한다(없으면 그 테스트 1개만 skip).

## 데이터

`data/finance_data.csv` 는 커밋하지 않는다. 없으면 `scripts/restore_original_input.py` 가 원문 생성기를 실행해 만들고, SHA-256 `4ddf83dd154ee23bb2374a2bbc1aa56d537ef7ad5114c2f162078756542fe1a2`(A5-1 과 같은 파일)와 다르면 멈춘다. 외부 데이터는 쓰지 않는다.

## 재현 범위

- 군집·모델·SHAP 수치는 플랫폼·Python 버전과 무관하게 같다. 다만 부동소수점 합산 순서 때문에 일부 값의 마지막 1~2자리(예: WCSS 의 소수 12번째 자리)가 다를 수 있다.
- Force Plot HTML 은 실행마다 무작위 요소 id 가 달라 바이트가 다르다.
- 테스트는 값의 존재가 아니라 값 사이의 관계(재라벨 규칙, 사례 정의, SHAP 합 = 예측, 대시보드 = 리포트)를 검사한다.
