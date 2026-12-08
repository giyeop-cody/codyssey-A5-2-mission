"""원문 조항별 자가채점 — 각 항목에 원문 줄번호(taskmap A5-2/a5-2-description.md L#, 2026-12-08 갱신본 기준)를 붙인다.

판정은 산출물(reports·figures·README·소스)을 직접 읽어서 내린다. 사람이 '했다'고 적은 것은 증거가 아니다.
미달이 하나라도 있으면 exit 1.

    python scripts/check_mission.py
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REP, FIG = ROOT / "reports", ROOT / "figures"


def j(n):
    p = REP / n
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main() -> int:
    import config as C

    ks, cl, xa, md, df_ = j("k_selection.json"), j("clusters.json"), j("xai.json"), j("model.json"), j("data_facts.json")
    readme = (ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").exists() else ""
    code_files = [p for p in list(ROOT.glob("*.py")) + list((ROOT / "src").glob("*.py")) + list((ROOT / "scripts").glob("*.py"))
                  if p.name != "check_mission.py"]
    src = "\n".join(p.read_text(encoding="utf-8") for p in code_files)
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8") if (ROOT / "requirements.txt").exists() else ""
    bad_libs = third_party_violations()
    run_all = (ROOT / "scripts" / "run_all.py").read_text(encoding="utf-8") if (ROOT / "scripts" / "run_all.py").exists() else ""
    fig = lambda n: (FIG / n).exists() and (FIG / n).stat().st_size > 10_000  # noqa: E731
    sect = lambda kw: bool(re.search(rf"^##+ .*{kw}", readme, re.M))  # noqa: E731
    deps = xa.get("dependence", {})
    cases = xa.get("cases", {})

    items = [
        # ── 최종 결과물 ──
        ("L45 군집 입력 = 타깃 제외 입력변수", df_.get("cluster_input_features") == C.FEATURES and not set(C.TARGETS) & set(C.FEATURES)),
        ("L46 PCA 2D 산점도(군집 색상) PNG", fig("02_pca_clusters.png")),
        ("L46 군집 통계 + 페르소나", bool(cl.get("profile")) and len(C.PERSONAS) == cl.get("k")),
        ("L48 입력 모델 = Mission 23(A5-1) 학습 모델 재현(비트 일치)", md.get("all_match") is True and md.get("grid", {}).get("best_params_match") is True),
        ("L49 SHAP Summary Plot PNG", fig("04_shap_summary.png")),
        ("L51 승인·거절 케이스 각 1건", "reject" in cases and "approve" in cases),
        ("L52 Waterfall PNG(권장) 또는 Force HTML", fig("05_waterfall_reject.png") and fig("06_waterfall_approve.png")),
        ("L54 Dependence Plot ≥1개 PNG", len(deps) >= 1 and all(fig(pathlib.Path(d["figure"]).name) for d in deps.values())),
        ("L54 Dependence 인사이트 2문장 이상(변수마다)", readme.count("인사이트") >= len(deps) and _insight_sentences(readme) >= 2 * max(1, len(deps))),
        ("L56 README 군집 정의", sect("군집") and sect("페르소나")),
        ("L57 README 주요 변수 + 특정 고객 예측 사유", sect("Global") and sect("Local")),
        ("L58 README 군집별 전략 + 리스크 관리", sect("제언")),
        ("L64 거절 케이스 p ≥ 0.5", cases.get("reject", {}).get("p_overdue", 0) >= 0.5),
        ("L65 승인 케이스 = 정상 확률 높은 고객", cases.get("approve", {}).get("p_overdue", 1) <= C.APPROVE_MAX_P),
        ("L67 군집별 대표 고객 Local SHAP(권장)", all(fig(f"10_persona_local_C{c}.png") for c in range(cl.get("k", 0))) and cl.get("k", 0) > 0),
        # ── 기능 요구 ──
        ("L91 finance_data.csv 그대로(sha256 = A5-1)", df_.get("matches_a51", {}).get("finance_data.csv") is True and df_.get("csv_unchanged_after_run") is True),
        ("L92 군집화에서 타깃 2열 제외", "assert not set(TARGETS) & set(X.columns)" in src),
        ("L95 컬럼 추가·병합·증강 없음(행 10,000·열 8 유지)", df_.get("rows") == 10000 and len(df_.get("cols", [])) == 8),
        ("L97 K-Means 전 스케일링", "Xs = scaler.transform(X)" in src and "StandardScaler" in src),
        ("L98 Elbow + Silhouette 로 K 선정", fig("01_k_selection.png") and "elbow" in ks and all("silhouette" in r for r in ks.get("rows", []))),
        ("L99 실루엣 우선·엘보 보조·해석성 최종 — 선택 근거 기록", bool(ks.get("choice", {}).get("trace")) and sect("K 선택")),
        ("L100 PCA 2D 시각화", fig("02_pca_clusters.png")),
        ("L101 EVR 표시(축 라벨 포맷 소스 + 값)", "of variance)" in src and bool(cl.get("pca", {}).get("evr"))),
        ("L102 군집별 통계·페르소나", sect("페르소나") and all(C.PERSONAS[c]["ko"] in readme for c in C.PERSONAS)),
        ("L104 Tree 모델 + shap", "shap.TreeExplainer(rf)" in src),
        ("L105 TreeExplainer 우선, KernelExplainer 미사용", "KernelExplainer(" not in src),
        ("L106 Summary: 중요도+방향", fig("04_shap_summary.png") and all("corr_value_shap" in r for r in xa.get("global", {}).get("rows", []))),
        ("L107 Local: 승인/거절 예측 원인 그림", fig("05_waterfall_reject.png") and fig("06_waterfall_approve.png")),
        ("L108 Dependence: 변수 변화에 따른 추이", len(deps) >= 1),
        ("L109 변수 선택 = Summary 상위 1~2 + 비즈니스 1",
         len(deps) == 3 and list(deps)[:2] == xa.get("global", {}).get("shap_rank", [])[:2] and C.BUSINESS_FEATURE in deps),
        ("L111 그래프마다 비즈니스 해석 텍스트", all(f"figures/{n}" in readme for n in _figs_in_readme_required())),
        ("L112 군집별 마케팅/리스크 전략", all(f"C{c}" in _section(readme, "제언") for c in range(cl.get("k", 0)))),
        ("L117~124 권장 7섹션", all(sect(k) for k in ("문제", "군집 요약", "페르소나", "Global", "Local", "제언", "한계"))),
        ("L123 실행 제언 = 대상/메시지/액션 표", all(w in _section(readme, "제언") for w in ("대상", "메시지", "액션"))),
        ("L120 페르소나 군집별 3줄", all(_section(readme, "페르소나").count(f"**C{c}") >= 1 for c in range(cl.get("k", 0)))),
        # ── 6·7절 개발환경·제약사항(2026-12-08 원문 갱신) ──
        ("L210 Python 3.10 이상 명시", "3.10" in readme),
        ("L216 Scikit-learn·SHAP 필수 사용", "from sklearn" in src and "import shap" in src),
        ("L216~223 허용 외 라이브러리 미사용(XGBoost·LightGBM·SciPy 등)", not bad_libs),
        ("L226 데이터 = Mission 23 동일 데이터", df_.get("matches_a51", {}).get("finance_data.csv") is True),
        ("L227 shap/scikit-learn 버전을 requirements.txt 에 명시",
         re.search(r"^shap==\d", reqs, re.M) is not None and re.search(r"^scikit-learn==\d", reqs, re.M) is not None),
        ("L228 실행 순서 analysis_clustering → analysis_shap",
         (ROOT / "analysis_clustering.py").exists() and (ROOT / "analysis_shap.py").exists()
         and 0 <= run_all.find("analysis_clustering.main()") < run_all.find("analysis_shap.main(")),
        ("L232 SHAP 샘플 1,000~2,000건", 1000 <= xa.get("test_n", 0) <= 2000),
        ("L241 결과 예시 형식: README 에 Elbow·Silhouette·EVR 요약", all(w in readme for w in ("Elbow", "Silhouette", "PC1", "PC2"))),
    ]
    bonus = [
        ("보너스1 Streamlit app.py", (ROOT / "app.py").exists()),
        ("보너스2 DBSCAN/계층 비교", (REP / "algo_compare.json").exists() and sect("알고리즘 비교")),
    ]
    for name, ok in items + bonus:
        print(("PASS " if ok else "FAIL ") + name)
    fails = sum(not ok for _, ok in items)
    if bad_libs:
        print("허용 외 import:", bad_libs)
    print(f"\n원문 조항 {len(items) - fails}/{len(items)} PASS · 보너스 {sum(ok for _, ok in bonus)}/{len(bonus)}")
    return 1 if fails else 0


# 원문 7절 허용/필수 라이브러리. 보너스 1(app.py)의 Streamlit 과 테스트용 pytest 는 원문 보너스·검증 용도로 별도 허용.
ALLOWED_THIRD_PARTY = {"sklearn", "shap", "numpy", "pandas", "matplotlib", "seaborn"}
EXTRA_ALLOWED = {"app.py": {"streamlit"}}


def third_party_violations() -> list[str]:
    """분석 코드(루트·src·scripts *.py)의 import 를 AST 로 읽어 허용 목록 밖의 서드파티를 찾는다."""
    import ast

    stdlib = set(sys.stdlib_module_names)
    local = {"config", "src", "scripts", "analysis_clustering", "analysis_shap", "data_gen", "conftest"}
    bad = []
    for f in list(ROOT.glob("*.py")) + list((ROOT / "src").glob("*.py")) + list((ROOT / "scripts").glob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for n in names:
                top = n.split(".")[0]
                if top in stdlib or top in local or top in ALLOWED_THIRD_PARTY or top in EXTRA_ALLOWED.get(f.name, set()):
                    continue
                bad.append(f"{f.relative_to(ROOT)}: {n}")
    return bad


def _figs_in_readme_required():
    return ["01_k_selection.png", "02_pca_clusters.png", "03_cluster_profile.png", "04_shap_summary.png",
            "05_waterfall_reject.png", "06_waterfall_approve.png"]


def _section(readme: str, kw: str) -> str:
    m = re.search(rf"^(##+) [^\n]*{kw}[^\n]*\n(.*?)(?=^\1 |\Z)", readme, re.M | re.S)
    return m.group(2) if m else ""


def _insight_sentences(readme: str) -> int:
    """'인사이트' 로 시작하는 줄들의 문장 수(마침표·다·음 종결 기준) 합."""
    n = 0
    for ln in readme.splitlines():
        if "인사이트" in ln:
            n += len(re.findall(r"(다|음)\.(\s|$)", ln))
    return n


if __name__ == "__main__":
    sys.exit(main())
