"""레포 꼴 검사 — 항상 실행된다(구현 여부와 무관하게 지켜야 할 것)."""
import pathlib
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_READM_존재하고_실행법포함():
    p = ROOT / "README.md"
    assert p.exists(), "README.md 필요"
    t = p.read_text(encoding="utf-8")
    assert "실행" in t, "README에 실행 방법이 있어야 한다"


def test_상세문서가_README_에서_모두_연결된다():
    """docs/README.md 목차의 링크가 실제 파일로 존재하고, README 가 docs/ 를 가리킨다."""
    import re
    idx = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\((\d{2}-[^)]+\.md)\)", idx)
    assert len(links) >= 9, "docs/README.md 목차가 9편 미만이다"
    for name in links:
        assert (ROOT / "docs" / name).exists(), f"docs/{name} 없음"
    assert "docs/01-" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_발표자료가_18장이고_그림이_존재한다():
    import re
    t = (ROOT / "index.html").read_text(encoding="utf-8")
    assert t.count('<section class="slide') == 18
    for src in set(re.findall(r'<img src="([^"]+)"', t)):
        assert (ROOT / src).exists(), f"발표 자료 그림 없음: {src}"


def test_데이터를_커밋하지_않는다():
    """요구: csv/그림 산출물은 재생 가능해야 하므로 git 추적 대상이 아니다(A5-1 규정의 일반화)."""
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8") if (ROOT / ".gitignore").exists() else ""
    assert "*.csv" in gi or "data/" in gi, ".gitignore 에 데이터 제외 규칙이 필요하다"


def test_시드_상수():
    """시드 리터럴은 한 곳(CLI 기본값 또는 config)에만 있어야 한다 — 재현성의 최소 조건."""
    import re
    roots = [d for d in (ROOT / "src", ROOT / "scripts") if d.exists()]
    if not roots:
        pytest.skip("코드가 아직 없다")
    bad = []
    for f in [p for d in roots for p in d.rglob("*.py")]:
        for ln in f.read_text(encoding="utf-8").splitlines():
            if re.search(r"(?<![\w_])seed\s*=\s*\d", ln) and not re.search(r"default_rng|add_argument", ln):
                bad.append(f"{f.name}: {ln.strip()[:48]}")
    assert not bad, "시드가 여러 곳에 리터럴로 박혔다: " + "; ".join(bad[:3])


def test_원문_실행순서_analysis_clustering_다음_analysis_shap():
    """원문 7절: 실행 순서 analysis_clustering → analysis_shap → README 정리."""
    assert (ROOT / "analysis_clustering.py").exists() and (ROOT / "analysis_shap.py").exists()
    run_all = (ROOT / "scripts" / "run_all.py").read_text(encoding="utf-8")
    i, j = run_all.find("analysis_clustering.main()"), run_all.find("analysis_shap.main(")
    assert 0 <= i < j, "run_all 이 analysis_clustering → analysis_shap 순서로 부르지 않는다"
    shap_src = (ROOT / "analysis_shap.py").read_text(encoding="utf-8")
    assert "cluster_labels.csv" in shap_src or "CLUSTER_LABELS_CSV" in shap_src, "2단계가 1단계 결과를 이어받지 않는다"


def test_원문_허용_라이브러리만_쓴다():
    """원문 7절: 필수 sklearn·shap, 허용 numpy·pandas·matplotlib·seaborn. XGBoost·LightGBM·SciPy 등 금지(보너스 app.py 의 streamlit 만 예외)."""
    import sys
    sys.path.insert(0, str(ROOT))
    from scripts.check_mission import third_party_violations
    assert third_party_violations() == []


def test_requirements_에_shap_sklearn_버전_고정():
    t = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    import re
    assert re.search(r"^shap==\d", t, re.M) and re.search(r"^scikit-learn==\d", t, re.M)
    assert not re.search(r"^(xgboost|lightgbm|catboost)", t, re.M | re.I)
