"""1단계 — 고객 군집화 분석(원문 7절 실행 순서: analysis_clustering → analysis_shap → README).

    python analysis_clustering.py

finance_data.csv(원문 생성기 그대로) → 6개 입력(타깃 2열 제외) → RobustScaler → K-Means k=2~8 스윕
→ K 결정(실루엣 우선·엘보 보조·해석 가능성, src/cluster.choose_k) → PCA 2D(EVR 표시) → 군집 통계·페르소나
→ 보너스 2(DBSCAN·Ward 비교).

산출물: reports/{data_facts,k_selection,clusters,algo_compare}.json · reports/{k_sweep,cluster_profile,cluster_labels}.csv
        figures/01_k_selection.png · 02_pca_clusters.png · 03_cluster_profile.png
다음 단계 analysis_shap.py 는 reports/cluster_labels.csv 로 군집 소속을 이어받는다.
"""
from __future__ import annotations

import pathlib
import platform
import sys
import warnings

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from src import cluster as CL  # noqa: E402
from src._common import (CLUSTER_LABELS_CSV, DATA_CSV, FIGURES, PALETTE, REPORTS, ensure_data,  # noqa: E402
                         persona_name, setup_matplotlib, sha256_file, write_json)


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
    ax.plot(ks, st, "s-", color="#2a9d8f", label="S3b seed stability: min ARI over 10 seeds (>= %.2f)" % C.RULE_STABILITY_MIN_ARI)
    ax.plot(ks, sf, "^-", color="#6a4c93", label="S3a max ARI vs single-feature split (< %.2f)" % C.RULE_SINGLE_FEATURE_ARI)
    ax.axhline(C.RULE_STABILITY_MIN_ARI, color="#2a9d8f", ls=":", lw=1)
    ax.axhline(C.RULE_SINGLE_FEATURE_ARI, color="#6a4c93", ls=":", lw=1)
    ax.set(title="Interpretability: single-feature agreement & stability", xlabel="k", ylabel="ARI", ylim=(-0.05, 1.08))
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False)
    for a in axes:
        a.axvspan(choice["chosen_k"] - 0.35, choice["chosen_k"] + 0.35, color="gold", alpha=0.25)
    fig.suptitle(f"K selection — chosen k={choice['chosen_k']} (silhouette rank {choice['chosen_silhouette_rank']}, "
                 f"elbow knee k={choice['elbow_knee_k']}, rule {choice['rule_tier']}). "
                 f"Silhouette-max k={choice['silhouette_best_k']} equals a single-feature split -> not a persona.",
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
        # 중심이 2D 에서 겹칠 수 있어(C1·C2 는 카드 수로 갈리는데 PC1·PC2 가 그 축을 거의 담지 않는다) 라벨을 엇갈려 둔다
        off = [(8, 6), (-38, -22), (8, 8), (10, -16)][c % 4]
        ax.annotate(f"C{c}", cz[c], xytext=off, textcoords="offset points", fontsize=10, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=PALETTE[c], alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color="k", lw=0.7))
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
    im = ax.imshow(zp.to_numpy(), cmap="RdBu_r", vmin=-2.4, vmax=2.4, aspect="auto")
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


def main() -> dict:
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
    if k != len(C.PERSONAS):
        raise SystemExit(f"선택 k={k} 인데 config.PERSONAS 는 {len(C.PERSONAS)}개 — 페르소나를 다시 정의해야 한다")
    km = CL.kmeans(Xs, k)
    labels = CL.relabel_by_risk(km.labels_, df)
    # 재라벨 후 중심(스케일 공간) 재계산 — relabel 은 번호만 바꾼다
    centroids_s = np.vstack([Xs[labels == c].mean(0) for c in range(k)])
    pca = CL.pca_2d(Xs)
    prof = CL.profile(df, labels)
    zp = CL.zprofile(df, labels)
    scal = CL.scaling_compare(X, k)
    # 실루엣 1위 분할이 무엇과 같은지 — S3a 근거를 한 줄로
    sb = next(r for r in sw["rows"] if r["k"] == choice["silhouette_best_k"])

    write_json("k_selection.json", {
        "rows": sw["rows"],
        "elbow": {"wcss": sw["wcss_all"], "knee_k": sw["knee"], "kneedle_dist": sw["knee_dist"]},
        "rules": {"selection_policy": "원문 K 결정 가이드: S1 실루엣 상위 K_SHORTLIST → S2 엘보 knee ±ELBOW_TOLERANCE → "
                                      "S3 해석 가능성(단일 변수 분할 아님 · 시드 안정)",
                  "scaler": "RobustScaler", "K_SHORTLIST": C.K_SHORTLIST, "ELBOW_TOLERANCE": C.ELBOW_TOLERANCE,
                  "S3a_single_feature_ari_lt": C.RULE_SINGLE_FEATURE_ARI,
                  "S3b_stability_min_ari_ge": C.RULE_STABILITY_MIN_ARI,
                  "n_init": C.N_INIT, "seeds": C.STABILITY_SEEDS},
        "choice": choice,
        "silhouette_best_equivalent_to": {"k": sb["k"], "feature": sb["single_feature"], "ari": sb["single_feature_ari_max"]},
        "scaling_compare": scal})
    pd.DataFrame(sw["rows"]).drop(columns=["sizes"]).assign(
        sizes=[" / ".join(map(str, r["sizes"])) for r in sw["rows"]]).to_csv(
        REPORTS / "k_sweep.csv", index=False, float_format="%.6f")
    prof.round(6).to_csv(REPORTS / "cluster_profile.csv", float_format="%.6f")
    pd.DataFrame({"csv_row": np.arange(len(df)), "cluster": labels}).to_csv(CLUSTER_LABELS_CSV, index=False)
    write_json("clusters.json", {
        "k": k, "relabel_rule": "군집 번호 = 사후 실제 연체율 오름차순(C0 가장 낮음). 번호 고정용이며 군집 입력에는 타깃 없음",
        "personas": {int(c): {"ko": p["ko"], "en": p["en"]} for c, p in C.PERSONAS.items()},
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

    # ── 보너스 2: 알고리즘 비교 ───────────────────────────────────────────────
    write_json("algo_compare.json", CL.compare_algorithms(Xs, k, labels, df["overdue_count_6m"].to_numpy()))

    facts["csv_unchanged_after_run"] = sha256_file(DATA_CSV) == csv_sha_before
    write_json("data_facts.json", facts)
    print(f"[analysis_clustering] k={k} (rule {choice['rule_tier']}) | silhouette-best k={choice['silhouette_best_k']} "
          f"| EVR2D={pca['evr_2d_sum']:.4f} | sizes={np.bincount(labels).tolist()}")
    return {"k": k, "choice": choice}


if __name__ == "__main__":
    main()
