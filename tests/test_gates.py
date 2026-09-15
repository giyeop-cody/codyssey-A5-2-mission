"""A5-2 통과 게이트 테스트 — 자동 생성(hub/tools/gen_mission_repos.py).

각 함수의 docstring 이 곧 검수표다. 조건에 적힌 숫자는 학습기록 레포의 실측값이며,
판정은 **이 레포의 산출물**(reports/*.json, figures/*, *.md)에 대해 내린다.
"""
import json
import pathlib
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from conftest import needs  # noqa: E402

def metric(name):
    f = ROOT / 'reports' / name
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else None

@needs()
def test_01_G1_k_2_8_WCSS_실루엣_크기_표_선택_근():
    """[G1] k=2~8 WCSS+실루엣+크기 표, 선택 근거 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G1")

@needs()
def test_02_G2_PCA_산점도에_설명분산_각인():
    """[G2] PCA 산점도에 설명분산 각인 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G2")

@needs()
def test_03_G3_SHAP_재현_오차_1e_6():
    """[G3] SHAP 재현 오차 ≤1e-6 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G3")

