"""reports/*.json → reports/gates.json. 게이트 통과는 사람이 선언하지 않고 여기서 계산한다.

게이트 정의 = docs/learning-map.md (허브 발췌) 와 1:1:
  G1 K 결정      — k=2~8 WCSS+실루엣+크기 표 + 선택 근거(실루엣 우선·엘보 보조·해석 가능성 규칙 추적)
  G2 차원 축소   — PCA 산점도에 설명분산(EVR) 각인
  G3 해석 정확성 — SHAP 재현 오차 |base+Σφ−p̂| ≤ 1e-6

conftest 가 매 테스트 전에 부르므로 sklearn 을 import 하지 않고, reports 가 없으면 '미실행'을 쓰고 exit 0.
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = ROOT / "figures"


def j(name):
    p = REP / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> None:
    g = {}
    ks, cl, xa = j("k_selection.json"), j("clusters.json"), j("xai.json")

    if ks is None:
        g["G1"] = {"value": "reports/k_selection.json 없음 → 미실행", "pass": False, "how": "python scripts/run_all.py"}
    else:
        rows = ks["rows"]
        need = {"wcss", "silhouette", "sizes"}
        table_ok = [r["k"] for r in rows] == list(range(2, 9)) and all(need <= set(r) for r in rows)
        ch = ks["choice"]
        trace_ok = len(ch["trace"]) == 7 and ch["chosen_k"] in ch["candidates"]
        fig_ok = (FIG / "01_k_selection.png").exists()
        sil = {r["k"]: r["silhouette"] for r in rows}
        g["G1"] = {
            "value": (f"k=2~8 표 {'완비' if table_ok else '불완전'} · 실루엣 최대 k={ch['silhouette_best_k']} "
                      f"({ch['silhouette_best']:.4f}) = {ks['silhouette_best_equivalent_to']['feature']} 단일 분할(ARI "
                      f"{ks['silhouette_best_equivalent_to']['ari']:.3f}) → 해석 가능성(S3) 탈락 · 실루엣 상위 후보 {ch['candidates']} "
                      f"→ 선택 k={ch['chosen_k']} (실루엣 {sil[ch['chosen_k']]:.4f}, {ch['chosen_silhouette_rank']}위) · "
                      f"엘보 knee k={ch['elbow_knee_k']} · 규칙 {ch['rule_tier']}"),
            "pass": bool(table_ok and trace_ok and fig_ok),
            "how": "analysis_clustering.py → src/cluster.py sweep/choose_k → reports/k_selection.json · figures/01_k_selection.png",
        }

    if cl is None:
        g["G2"] = {"value": "reports/clusters.json 없음 → 미실행", "pass": False, "how": "python scripts/run_all.py"}
    else:
        evr = cl["pca"]["evr"]
        ok = (FIG / "02_pca_clusters.png").exists() and len(evr) == 2 and abs(sum(evr) - cl["pca"]["evr_2d_sum"]) < 1e-12
        g["G2"] = {
            "value": (f"PC1 {evr[0]*100:.1f}% · PC2 {evr[1]*100:.1f}% → 2D {cl['pca']['evr_2d_sum']*100:.1f}% "
                      f"(축 라벨·제목에 각인, 6성분 EVR 막대 병기)"),
            "pass": bool(ok),
            "how": "scripts/run_all.py::fig_pca — 라벨 문자열이 reports 의 evr 로 포맷됨(tests/test_mission.py 가 소스·값 교차검사)",
        }

    if xa is None:
        g["G3"] = {"value": "reports/xai.json 없음 → 미실행", "pass": False, "how": "python scripts/run_all.py"}
    else:
        e = xa["efficiency"]
        g["G3"] = {
            "value": f"|base+Σφ−p̂| 최대 {e['max_abs_err']:.2e} (test n={e['n']}, base={xa['base_value']:.4f}=train 양성률 {xa['train_positive_rate']:.4f})",
            "pass": bool(e["max_abs_err"] <= 1e-6),
            "how": "src/xai.py::efficiency — TreeExplainer(tree_path_dependent), 클래스 1 축",
        }

    (REP).mkdir(exist_ok=True)
    (REP / "gates.json").write_text(json.dumps(g, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for k, v in g.items():
        print(k, "PASS" if v["pass"] else "FAIL", "—", v["value"])


if __name__ == "__main__":
    main()
