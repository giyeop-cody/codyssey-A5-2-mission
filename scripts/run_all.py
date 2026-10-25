"""전체 파이프라인: data → 군집화 → A5-1 모델 재현 → SHAP → reports/*.json · figures/*.png.

    python scripts/run_all.py            # 전체(GridSearch 재현 포함, 2코어 기준 ~2분)
    python scripts/run_all.py --no-grid  # A5-1 GridSearch 재현 생략(빠른 반복용; 제출 산출물엔 쓰지 않는다)

README 의 숫자는 전부 여기서 만든 reports/*.json 에서 복사한다(cross_check_readme.py 가 대조).
"""
from __future__ import annotations

import argparse
import pathlib
import platform
import sys
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from src import ceiling as CE  # noqa: E402
from src import cluster as CL  # noqa: E402
from src import model as M  # noqa: E402
from src import xai as XA  # noqa: E402
from src._common import (DATA_CSV, FIGURES, clf_split, ensure_data, setup_matplotlib,  # noqa: E402
                         sha256_file, write_json)

PALETTE = ["#2a9d8f", "#e9c46a", "#f4a261", "#e63946", "#6a4c93", "#457b9d", "#8d99ae", "#bc6c25"]


def persona_name(c: int) -> str:
    p = getattr(C, "PERSONAS", {}).get(c)
    return f"C{c} {p['en']}" if p else f"C{c}"


def fig_k_selection(sw, choice, plt):
    rows = sw["rows"]
    ks = [r["k"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ka = C.ELBOW_RANGE
    w = [sw["wcss_all"][k] / 1e4 for k in ka]
    ax = axes[0]
    ax.plot(ka, w, "o-", color="#264653")
    ax.axvline(choice["elbow_knee_k"], color="grey", ls="--", lw=1)
    ax.annotate(f"kneedle knee k={choice['elbow_knee_k']}", (choice["elbow_knee_k"], max(w)), fontsize=9,
                xytext=(4, -4), textcoords="offset points", va="top")
    ax.set(title="Elbow: WCSS (inertia, x1e4)", xlabel="k", ylabel="WCSS")
    ax = axes[1]
    s = [r["silhouette"] for r in rows]
    e = [r["sil_boot_sd"] for r in rows]
    ax.errorbar(ks, s, yerr=e, fmt="o-", color="#e76f51", capsize=3, label="full n=10,000 (bar: bootstrap sd)")
    ax.scatter([choice["silhouette_best_k"]], [choice["silhouette_best"]], s=140, facecolors="none",
               edgecolors="k", label=f"max silhouette k={choice['silhouette_best_k']}")
    ax.set(title="Silhouette (primary criterion)", xlabel="k", ylabel="silhouette")
    ax.legend(fontsize=8)
    ax = axes[2]
    st = [r["stability_ari_min"] for r in rows]
    sf = [r["single_feature_ari_max"] for r in rows]
    ax.plot(ks, st, "s-", color="#2a9d8f", label="R2 stability: min ARI over 10 seeds")
    ax.plot(ks, sf, "^-", color="#6a4c93", label="R1 max ARI vs single-feature split")
    ax.axhline(C.RULE_STABILITY_MIN_ARI, color="#2a9d8f", ls=":", lw=1)
    ax.axhline(C.RULE_SINGLE_FEATURE_ARI, color="#6a4c93", ls=":", lw=1)
    ax.set(title="Single-feature agreement and seed stability diagnostics", xlabel="k", ylabel="ARI", ylim=(-0.05, 1.08))
    ax.legend(fontsize=8, loc="center right")
    for a in axes:
        a.axvspan(choice["chosen_k"] - 0.35, choice["chosen_k"] + 0.35, color="gold", alpha=0.25)
    fig.suptitle(f"K selection — chosen k={choice['chosen_k']} (highest silhouette among "
                 f"candidates {choice['candidates']}). Silhouette-max k={choice['silhouette_best_k']} is retained per task policy.",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "01_k_selection.png", bbox_inches="tight")
    plt.close(fig)


def fig_pca(pca, labels, centroids_s, plt):
    Z = pca["Z"]
    evr = pca["evr"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    for c in np.unique(labels):
        m = labels == c
        ax.scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.45, color=PALETTE[c])
    cz = pca["model"].transform(centroids_s)
    ax.scatter(cz[:, 0], cz[:, 1], s=220, marker="X", color="k", edgecolors="white", linewidths=1.5)
    for c in range(len(cz)):
        ax.annotate(f"C{c}", cz[c], xytext=(10, -16) if c == len(cz) - 1 else (8, 6), textcoords="offset points", fontsize=10, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=PALETTE[c], alpha=0.9))
    ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}% of variance)")
    ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}% of variance)")
    ax.set_title(f"K-Means k={len(np.unique(labels))} on 6 robust-scaled features, projected by PCA — "
                 f"2D keeps only {pca['evr_2d_sum']*100:.1f}% of variance", fontsize=10)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", ms=7, color=PALETTE[c], label=f"{persona_name(c)} (n={(labels == c).sum():,})")
               for c in np.unique(labels)]
    handles.append(Line2D([], [], ls="", marker="X", ms=9, color="k", label="centroid (projected)"))
    ax.legend(handles=handles, fontsize=8, loc="upper left", framealpha=0.9)
    ax = axes[1]
    ea = np.array(pca["evr_all"])
    ax.bar(range(1, len(ea) + 1), ea * 100, color="#8d99ae")
    ax.plot(range(1, len(ea) + 1), np.cumsum(ea) * 100, "o-", color="#e63946", label="cumulative")
    for i, v in enumerate(ea):
        ax.text(i + 1, v * 100 + 1, f"{v*100:.1f}", ha="center", fontsize=8)
    ax.axhline(100 / len(ea), color="k", ls=":", lw=1, label=f"uniform = {100/len(ea):.1f}%")
    ax.set(title="Explained variance ratio per PC", xlabel="principal component", ylabel="% variance", ylim=(0, 105))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "02_pca_clusters.png", bbox_inches="tight")
    plt.close(fig)


def fig_profile(zp: pd.DataFrame, prof: pd.DataFrame, plt):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [6, 1.3]})
    ax = axes[0]
    im = ax.imshow(zp.to_numpy(), cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto")
    ax.set_xticks(range(len(C.FEATURES)), C.FEATURES, rotation=20, fontsize=9)
    ax.set_yticks(range(len(zp)), [persona_name(c) for c in zp.index], fontsize=9)
    for i in range(zp.shape[0]):
        for j, f in enumerate(C.FEATURES):
            ax.text(j, i, f"{zp.iloc[i, j]:+.2f}\n({prof.iloc[i][f]:.2f})" if f in ("debt_ratio", "overdue_count_6m")
                    else f"{zp.iloc[i, j]:+.2f}\n({prof.iloc[i][f]:.0f})", ha="center", va="center", fontsize=8,
                    color="white" if abs(zp.iloc[i, j]) > 1.0 else "black")
    ax.set_title("Cluster profile: z-score of cluster mean vs population (raw mean in parentheses) — clustering INPUT features only",
                 fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.025)
    ax = axes[1]
    r = prof["actual_overdue_rate"].to_numpy() * 100
    ax.barh(range(len(r)), r, color=[PALETTE[c] for c in prof.index])
    ax.set_yticks(range(len(r)), [f"C{c}" for c in prof.index])
    ax.invert_yaxis()
    for i, v in enumerate(r):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8)
    ax.set(title="post-hoc: actual\noverdue rate (target,\nNOT used in clustering)", xlabel="%", xlim=(0, max(r) * 1.35))
    ax.title.set_fontsize(8)
    fig.tight_layout()
    fig.savefig(FIGURES / "03_cluster_profile.png", bbox_inches="tight")
    plt.close(fig)


def main(run_grid: bool = True) -> None:
    plt = setup_matplotlib()
    FIGURES.mkdir(exist_ok=True)

    # ── P0 데이터·정책 ────────────────────────────────────────────────────────
    df = ensure_data()
    csv_sha_before = sha256_file(DATA_CSV)
    import shap
    import sklearn
    facts = {
        "rows": len(df), "cols": list(df.columns), "na_total": int(df.isna().sum().sum()),
        "overdue_rate": float(df[C.TARGET_CLF].mean()),
        "overdue_count_dist": {str(k): int(v) for k, v in df["overdue_count_6m"].value_counts().sort_index().items()},
        "income_floor_1500_rows": int((df["annual_income"] == 1500).sum()),
        "sha256": {"data_gen.py": sha256_file(ROOT / "data_gen.py"), "finance_data.csv": csv_sha_before},
        "matches_a51": {"data_gen.py": sha256_file(ROOT / "data_gen.py") == C.A51_REF["data_gen_sha256"],
                        "finance_data.csv": csv_sha_before == C.A51_REF["csv_sha256"]},
        "cluster_input_features": C.FEATURES, "excluded_targets": C.TARGETS,
        "env": {"python": platform.python_version(), "sklearn": sklearn.__version__, "shap": shap.__version__,
                "numpy": np.__version__, "pandas": pd.__version__},
    }

    # ── P1~P4 군집화 ──────────────────────────────────────────────────────────
    X = CL.cluster_input(df)
    scaler = CL.fit_scaler(X)
    Xs = scaler.transform(X)
    sw = CL.sweep(Xs)
    choice = CL.choose_k(sw)
    k = choice["chosen_k"]
    km = CL.kmeans(Xs, k)
    labels = CL.relabel_by_risk(km.labels_, df)
    # 재라벨 후 중심(표준화 공간) 재계산 — relabel 은 번호만 바꾼다
    centroids_s = np.vstack([Xs[labels == c].mean(0) for c in range(k)])
    dist = np.linalg.norm(Xs - centroids_s[labels], axis=1)
    pca = CL.pca_2d(Xs)
    prof = CL.profile(df, labels)
    zp = CL.zprofile(df, labels)
    scal = CL.scaling_compare(X, k)
    # k=2(실루엣 1위) 분할이 무엇과 같은지 — R1 근거를 한 줄로
    k2 = next(r for r in sw["rows"] if r["k"] == 2)

    write_json("k_selection.json", {"rows": sw["rows"], "elbow": {"wcss": sw["wcss_all"], "knee_k": sw["knee"],
                                                                  "kneedle_dist": sw["knee_dist"]},
                                    "rules": {"selection_policy": "taskmap: maximum silhouette, elbow supplementary; ARI diagnostic only", "scaler": "RobustScaler", "R1_single_feature_ari": C.RULE_SINGLE_FEATURE_ARI,
                                              "R2_stability_min_ari": C.RULE_STABILITY_MIN_ARI,
                                              "n_init": C.N_INIT, "seeds": C.STABILITY_SEEDS},
                                    "choice": choice, "k2_equivalent_to": {"feature": k2["single_feature"],
                                                                           "ari": k2["single_feature_ari_max"]},
                                    "scaling_compare": scal})
    pd.DataFrame(sw["rows"]).drop(columns=["sizes"]).assign(
        sizes=[" / ".join(map(str, r["sizes"])) for r in sw["rows"]]).to_csv(
        ROOT / "reports" / "k_sweep.csv", index=False, float_format="%.6f")
    prof.round(6).to_csv(ROOT / "reports" / "cluster_profile.csv", float_format="%.6f")
    write_json("clusters.json", {
        "k": k, "relabel_rule": "군집 번호 = 사후 실제 연체율 오름차순(C0 가장 낮음). 번호 고정용이며 군집 입력에는 타깃 없음",
        "profile": {int(c): {kk: (float(v) if kk != "n" else int(v)) for kk, v in row.items()} for c, row in prof.iterrows()},
        "zprofile": {int(c): {f: float(v) for f, v in row.items()} for c, row in zp.iterrows()},
        "population_mean": {f: float(df[f].mean()) for f in C.FEATURES},
        "population_overdue_rate": float(df[C.TARGET_CLF].mean()),
        "population_overdue_ge2_share": float((df["overdue_count_6m"] >= 2).mean()),
        "pca": {"evr": pca["evr"], "evr_2d_sum": pca["evr_2d_sum"], "evr_all": pca["evr_all"], "loadings": pca["loadings"],
                "feature_var_captured_2d": pca["feature_var_captured_2d"]},
        "centroids_raw": {int(c): dict(zip(C.FEATURES, scaler.inverse_transform(centroids_s[[c]])[0].round(4).tolist()))
                          for c in range(k)},
    })
    fig_k_selection(sw, choice, plt)
    fig_pca(pca, labels, centroids_s, plt)
    fig_profile(zp, prof, plt)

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
    assert (df.index.to_numpy() == np.arange(len(df))).all()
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

    # ── 보너스: 알고리즘 비교 ─────────────────────────────────────────────────
    write_json("algo_compare.json", CL.compare_algorithms(Xs, k, labels, df["overdue_count_6m"].to_numpy()))

    # ── 정책 사후 확인 + 요약 ─────────────────────────────────────────────────
    facts["csv_unchanged_after_run"] = sha256_file(DATA_CSV) == csv_sha_before
    write_json("data_facts.json", facts)
    write_json("metrics.json", {
        "chosen_k": k, "silhouette_best_k": choice["silhouette_best_k"],
        "silhouette": {str(r["k"]): r["silhouette"] for r in sw["rows"]},
        "pca_evr_2d": pca["evr_2d_sum"], "shap_efficiency_max_err": eff["max_abs_err"],
        "shap_rank": glob["shap_rank"], "test_auc": prov["test_auc"], "a51_match": prov["all_match"],
        "reject_case_p": cases["reject"]["p_overdue"], "approve_case_p": cases["approve"]["p_overdue"],
        "grid_reproduced": run_grid,
    })
    print(f"k={k} | sil-best k={choice['silhouette_best_k']} | EVR2D={pca['evr_2d_sum']:.4f} | "
          f"eff={eff['max_abs_err']:.2e} | AUC={prov['test_auc']:.6f} match={prov['all_match']} | "
          f"reject p={cases['reject']['p_overdue']:.4f} approve p={cases['approve']['p_overdue']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-grid", action="store_true")
    a = ap.parse_args()
    main(run_grid=not a.no_grid)
