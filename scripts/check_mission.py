"""원문 조항별 자가채점 — 각 항목에 원문 줄번호(taskmap A5-2/a5-2-description.md L#)를 붙인다.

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
    src = "\n".join(p.read_text(encoding="utf-8") for p in list((ROOT / "src").glob("*.py")) + list((ROOT / "scripts").glob("*.py"))
                    if p.name != "check_mission.py")
    fig = lambda n: (FIG / n).exists() and (FIG / n).stat().st_size > 10_000  # noqa: E731
    sect = lambda kw: bool(re.search(rf"^##+ .*{kw}", readme, re.M))  # noqa: E731
    deps = xa.get("dependence", {})
    cases = xa.get("cases", {})

    items = [
        # ── 최종 결과물 ──
        ("L47 군집 입력 = 타깃 제외 입력변수", df_.get("cluster_input_features") == C.FEATURES and not set(C.TARGETS) & set(C.FEATURES)),
        ("L48 PCA 2D 산점도(군집 색상) PNG", fig("02_pca_clusters.png")),
        ("L48 군집 통계 + 페르소나", bool(cl.get("profile")) and len(C.PERSONAS) == cl.get("k")),
        ("L50 입력 모델 = Mission 23(A5-1) 학습 모델 재현(비트 일치)", md.get("all_match") is True and md.get("grid", {}).get("best_params_match") is True),
        ("L51 SHAP Summary Plot PNG", fig("04_shap_summary.png")),
        ("L53 승인·거절 케이스 각 1건", "reject" in cases and "approve" in cases),
        ("L54 Waterfall PNG(권장) 또는 Force HTML", fig("05_waterfall_reject.png") and fig("06_waterfall_approve.png")),
        ("L56 Dependence Plot ≥1개 PNG", len(deps) >= 1 and all(fig(pathlib.Path(d["figure"]).name) for d in deps.values())),
        ("L56 Dependence 인사이트 2문장 이상(변수마다)", readme.count("인사이트") >= len(deps) and _insight_sentences(readme) >= 2 * max(1, len(deps))),
        ("L58 README 군집 정의", sect("군집") and sect("페르소나")),
        ("L59 README 주요 변수 + 특정 고객 예측 사유", sect("Global") and sect("Local")),
        ("L60 README 군집별 전략 + 리스크 관리", sect("제언")),
        ("L66 거절 케이스 p ≥ 0.5", cases.get("reject", {}).get("p_overdue", 0) >= 0.5),
        ("L67 승인 케이스 = 정상 확률 높은 고객", cases.get("approve", {}).get("p_overdue", 1) <= C.APPROVE_MAX_P),
        ("L69 군집별 대표 고객 Local SHAP(권장)", all(fig(f"10_persona_local_C{c}.png") for c in range(cl.get("k", 0))) and cl.get("k", 0) > 0),
        # ── 기능 요구 ──
        ("L93 finance_data.csv 그대로(sha256 = A5-1)", df_.get("matches_a51", {}).get("finance_data.csv") is True and df_.get("csv_unchanged_after_run") is True),
        ("L94 군집화에서 타깃 2열 제외", "assert not set(TARGETS) & set(X.columns)" in src),
        ("L97 컬럼 추가·병합·증강 없음(행 10,000·열 8 유지)", df_.get("rows") == 10000 and len(df_.get("cols", [])) == 8),
        ("L99 K-Means 전 스케일링", "Xs = scaler.transform(X)" in src and "StandardScaler" in src),
        ("L100 Elbow + Silhouette 로 K 선정", fig("01_k_selection.png") and "elbow" in ks and all("silhouette" in r for r in ks.get("rows", []))),
        ("L101 실루엣 우선·엘보 보조·해석성 최종 — 선택 근거 기록", bool(ks.get("choice", {}).get("trace")) and sect("K 선택")),
        ("L102 PCA 2D 시각화", fig("02_pca_clusters.png")),
        ("L103 EVR 표시(축 라벨 포맷 소스 + 값)", "of variance)" in src and bool(cl.get("pca", {}).get("evr"))),
        ("L104 군집별 통계·페르소나", sect("페르소나") and all(C.PERSONAS[c]["ko"] in readme for c in C.PERSONAS)),
        ("L106 Tree 모델 + shap", "shap.TreeExplainer(rf)" in src),
        ("L107 TreeExplainer 우선, KernelExplainer 미사용", "KernelExplainer(" not in src),
        ("L108 Summary: 중요도+방향", fig("04_shap_summary.png") and all("corr_value_shap" in r for r in xa.get("global", {}).get("rows", []))),
        ("L109 Local: 승인/거절 예측 원인 그림", fig("05_waterfall_reject.png") and fig("06_waterfall_approve.png")),
        ("L110 Dependence: 변수 변화에 따른 추이", len(deps) >= 1),
        ("L111 변수 선택 = Summary 상위 1~2 + 비즈니스 1",
         len(deps) == 3 and list(deps)[:2] == xa.get("global", {}).get("shap_rank", [])[:2] and C.BUSINESS_FEATURE in deps),
        ("L113 그래프마다 비즈니스 해석 텍스트", all(f"figures/{n}" in readme for n in _figs_in_readme_required())),
        ("L114 군집별 마케팅/리스크 전략", all(f"C{c}" in _section(readme, "제언") for c in range(cl.get("k", 0)))),
        ("L120~126 권장 7섹션", all(sect(k) for k in ("문제", "군집 요약", "페르소나", "Global", "Local", "제언", "한계"))),
    ]
    bonus = [
        ("보너스1 Streamlit app.py", (ROOT / "app.py").exists()),
        ("보너스2 DBSCAN/계층 비교", (REP / "algo_compare.json").exists() and sect("알고리즘 비교")),
    ]
    for name, ok in items + bonus:
        print(("PASS " if ok else "FAIL ") + name)
    fails = sum(not ok for _, ok in items)
    print(f"\n원문 조항 {len(items) - fails}/{len(items)} PASS · 보너스 {sum(ok for _, ok in bonus)}/{len(bonus)}")
    return 1 if fails else 0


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
