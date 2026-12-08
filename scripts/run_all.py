"""전체 파이프라인 — 원문 7절 실행 순서 그대로: analysis_clustering → analysis_shap (→ README 정리).

    python scripts/run_all.py            # 전체(GridSearch 재현 포함, 2코어 기준 ~2분)
    python scripts/run_all.py --no-grid  # A5-1 GridSearch 재현 생략(빠른 반복용; 제출 산출물엔 쓰지 않는다)

각 단계는 루트의 analysis_clustering.py · analysis_shap.py 로 단독 실행할 수도 있다.
README 의 숫자는 전부 여기서 만든 reports/*.json 에서 복사한다(cross_check_readme.py 가 대조).
"""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analysis_clustering  # noqa: E402
import analysis_shap  # noqa: E402

STAGES = ("analysis_clustering", "analysis_shap")   # 순서가 계약이다(tests/test_repo_shape.py 가 검사)


def main(run_grid: bool = True) -> None:
    analysis_clustering.main()
    analysis_shap.main(run_grid=run_grid)
    from scripts import evaluate_projection
    evaluate_projection.main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-grid", action="store_true")
    main(run_grid=not ap.parse_args().no_grid)
