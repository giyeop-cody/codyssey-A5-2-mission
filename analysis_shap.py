"""2단계 — 모델 해석(XAI) 분석(원문 7절 실행 순서: analysis_clustering → analysis_shap → README).

    python analysis_clustering.py   # 먼저(군집 소속 reports/cluster_labels.csv 를 만든다)
    python analysis_shap.py         # 그다음

A5-1(원문 'Mission 23') 채택 RandomForest 를 GridSearch 까지 재현(float 완전 일치 확인)
→ shap.TreeExplainer(KernelExplainer 미사용) · test 2,000명(원문 권장 샘플 1,000~2,000건)
→ Summary(Global) · Waterfall/Force(Local 승인·거절 + 군집 대표) · Dependence(상위 2 + 비즈니스 1).

산출물: reports/{model,xai,label_ceiling,metrics}.json · figures/04~11
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import warnings

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from src import ceiling as CE  # noqa: E402
from src import cluster as CL  # noqa: E402
from src import model as M  # noqa: E402
from src import xai as XA  # noqa: E402
from src._common import (CLUSTER_LABELS_CSV, DATA_CSV, FIGURES, clf_split, ensure_data, persona_name,  # noqa: E402
                         read_json, setup_matplotlib, sha256_file, write_json)


def load_clustering(df: pd.DataFrame):
    """1단계 산출물(군집 소속)을 이어받는다. 없으면 순서 위반 → 멈춘다."""
    if not CLUSTER_LABELS_CSV.exists() or read_json("clusters.json") is None:
        raise SystemExit("analysis_clustering.py 를 먼저 실행하라(원문 실행 순서: analysis_clustering → analysis_shap)")
    lab = pd.read_csv(CLUSTER_LABELS_CSV)
    assert (lab["csv_row"].to_numpy() == np.arange(len(df))).all(), "군집 소속 파일이 데이터 행과 맞지 않는다"
    labels = lab["cluster"].to_numpy()
    k = read_json("clusters.json")["k"]
    X = CL.cluster_input(df)
    Xs = CL.fit_scaler(X).transform(X)
    centroids_s = np.vstack([Xs[labels == c].mean(0) for c in range(k)])
    dist = np.linalg.norm(Xs - centroids_s[labels], axis=1)
    return labels, dist, k


def main(run_grid: bool = True) -> dict:
    setup_matplotlib()
    FIGURES.mkdir(exist_ok=True)
    df = ensure_data()
    csv_sha_before = sha256_file(DATA_CSV)
    assert (df.index.to_numpy() == np.arange(len(df))).all()
    labels, dist, k = load_clustering(df)

    # ── P5 모델(A5-1 재현) ────────────────────────────────────────────────────
    Xtr, Xte, ytr, yte = clf_split(df)
    pipe = M.fit_mission23_model(Xtr, ytr)
    prov = M.provenance(Xtr, ytr, Xte, yte, pipe, run_grid=run_grid)
    if not prov["all_match"]:
        raise SystemExit(f"A5-1 모델 재현 불일치 → 'Mission 23 모델'이 아니다: {prov}")
    write_json("model.json", prov)

    # ── P5~P6 SHAP ────────────────────────────────────────────────────────────
    sv1, base1, _ = XA.explain(pipe, Xte)
    p = pipe.predict_proba(Xte)[:, 1]
    y = yte.to_numpy()
    eff = XA.efficiency(pipe, Xte, sv1, base1)
    glob = XA.global_importance(sv1, Xte, prov["importances"])
    pos = Xte.index.to_numpy()
    cl_te = labels[pos]          # df 인덱스 = 0..9999 (read_csv 기본) → 위치 = 인덱스
    dist_te = dist[pos]
    sel = XA.select_cases(p, y, dist_te, cl_te, pos)
    cases = {name: XA.case_record(sel[name], Xte, sv1, base1, p, y, cl_te)
             for name in ("reject", "approve", "false_negative") if sel[name] is not None}
    reps = {c: XA.case_record(i, Xte, sv1, base1, p, y, cl_te) for c, i in sel["cluster_rep"].items()}
    # 사후 감사(모델 입력 아님): 라벨 생성 규칙(원문 생성기)과 사례를 대조 — '모델이 틀렸나, 라벨이 잡음인가'
    label_thr = CE.label_threshold(df)
    for rec in list(cases.values()) + list(reps.values()):
        r0 = df.loc[[rec["csv_row"]]]
        expected = float(CE.mu(r0).iloc[0])
        rec["post_hoc_audit"] = {"credit_score_actual": float(r0["credit_score"].iloc[0]), "label_threshold_q15": label_thr,
                                 "score_without_noise": float(round(expected, 2)),
                                 "below_threshold": bool(r0["credit_score"].iloc[0] < label_thr),
                                 "p_star_true_risk": float(CE.p_star(r0, label_thr)[0])}
    write_json("label_ceiling.json", CE.analyze(df, Xte, yte, p))

    top2 = glob["shap_rank"][:2]
    dep_feats = top2 + ([C.BUSINESS_FEATURE] if C.BUSINESS_FEATURE not in top2 else [glob["shap_rank"][2]])
    deps = {}
    for n, f in enumerate(dep_feats):
        facts_f = XA.dependence_facts(f, sv1, Xte)
        partner = XA.interaction_partner(f, sv1, Xte)
        facts_f["interaction_partner"] = partner
        facts_f["role"] = "summary 상위" if f in top2 else "비즈니스 의미(DSR)"
        fname = f"{7 + n:02d}_dependence_{f}.png"
        XA.plot_dependence(f, partner, sv1, Xte, facts_f, FIGURES / fname)
        facts_f["figure"] = f"figures/{fname}"
        deps[f] = facts_f

    XA.plot_summary(sv1, Xte, FIGURES / "04_shap_summary.png")
    XA.plot_waterfall(sel["reject"], sv1, base1, Xte, p,
                      f"Local — REJECT case (p>={C.REJECT_THRESHOLD}; most typical of its cluster: {persona_name(int(cl_te[sel['reject']]))})",
                      FIGURES / "05_waterfall_reject.png")
    XA.plot_waterfall(sel["approve"], sv1, base1, Xte, p,
                      f"Local — APPROVE case (p<={C.APPROVE_MAX_P}; most typical of its cluster: {persona_name(int(cl_te[sel['approve']]))})",
                      FIGURES / "06_waterfall_approve.png")
    XA.save_force_html(sel["reject"], sv1, base1, Xte, FIGURES / "05_force_reject.html")
    XA.save_force_html(sel["approve"], sv1, base1, Xte, FIGURES / "06_force_approve.html")
    for old in FIGURES.glob("10_persona_local_C*.png"):
        old.unlink()                 # 군집 수가 바뀌면 이전 대표 그림이 남지 않게
    for c, i in sel["cluster_rep"].items():
        XA.plot_waterfall(i, sv1, base1, Xte, p,
                          f"Persona representative — {persona_name(c)} (test customer nearest to centroid) → "
                          f"{'REJECT' if p[i] >= C.REJECT_THRESHOLD else 'APPROVE'}",
                          FIGURES / f"10_persona_local_C{c}.png")
    if sel["false_negative"] is not None:
        XA.plot_waterfall(sel["false_negative"], sv1, base1, Xte, p,
                          "Appendix — MISSED defaulter (actual overdue=1, approved p<0.5; most typical such case)",
                          FIGURES / "11_waterfall_false_negative.png")

    write_json("xai.json", {
        "explainer": "shap.TreeExplainer(tree_path_dependent) on Pipeline['model'] (RF); KernelExplainer 미사용",
        "output_space": "P(is_overdue=1) — RF predict_proba 클래스 1, φ 단위 = 확률",
        "test_n": int(len(Xte)), "base_value": base1, "train_positive_rate": float(ytr.mean()),
        "efficiency": eff, "global": glob,
        "decision_rule": {"reject_p_ge": C.REJECT_THRESHOLD, "approve_p_le": C.APPROVE_MAX_P},
        "test_decisions": {"reject_n": int((p >= C.REJECT_THRESHOLD).sum()), "approve_n": int((p < C.REJECT_THRESHOLD).sum()),
                           "confusion_at_0.5": {"TN": int(((p < .5) & (y == 0)).sum()), "FP": int(((p >= .5) & (y == 0)).sum()),
                                                "FN": int(((p < .5) & (y == 1)).sum()), "TP": int(((p >= .5) & (y == 1)).sum())}},
        "case_selection": {"pool_sizes": sel["pool_sizes"], "rule": XA.select_cases.__doc__.strip()},
        "cases": cases, "cluster_representatives": reps,
        "dependence": deps, "cluster_shap": XA.cluster_shap(sv1, cl_te, p),
    })

    # ── 정책 사후 확인 + 요약 ─────────────────────────────────────────────────
    facts = read_json("data_facts.json") or {}
    facts["csv_unchanged_after_run"] = bool(facts.get("csv_unchanged_after_run", True)
                                            and sha256_file(DATA_CSV) == csv_sha_before
                                            and csv_sha_before == facts.get("sha256", {}).get("finance_data.csv"))
    write_json("data_facts.json", facts)
    ks, cl = read_json("k_selection.json"), read_json("clusters.json")
    write_json("metrics.json", {
        "chosen_k": k, "silhouette_best_k": ks["choice"]["silhouette_best_k"],
        "silhouette": {str(r["k"]): r["silhouette"] for r in ks["rows"]},
        "pca_evr_2d": cl["pca"]["evr_2d_sum"], "shap_efficiency_max_err": eff["max_abs_err"],
        "shap_rank": glob["shap_rank"], "test_auc": prov["test_auc"], "a51_match": prov["all_match"],
        "reject_case_p": cases["reject"]["p_overdue"], "approve_case_p": cases["approve"]["p_overdue"],
        "grid_reproduced": run_grid,
    })
    print(f"[analysis_shap] eff={eff['max_abs_err']:.2e} | AUC={prov['test_auc']:.6f} match={prov['all_match']} | "
          f"reject p={cases['reject']['p_overdue']:.4f} approve p={cases['approve']['p_overdue']:.4f}")
    return {"cases": cases}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-grid", action="store_true", help="A5-1 GridSearch 재현 생략(빠른 반복용; 제출 산출물엔 쓰지 않는다)")
    main(run_grid=not ap.parse_args().no_grid)
