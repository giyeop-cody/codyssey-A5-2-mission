"""보조 산출물 — PCA 투영 손실을 정량화하고 3D 투영·원특성 프로파일을 보조 그림으로 남긴다.

analysis_clustering.py 가 만든 군집 소속(reports/cluster_labels.csv)을 그대로 쓴다(재적합하지 않음 → 번호·색이 본 그림과 같다).
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from config import FEATURES, SEED  # noqa: E402
from src._common import CLUSTER_LABELS_CSV, FIGURES, PALETTE, REPORTS, ensure_data, persona_name, setup_matplotlib  # noqa: E402
from src.cluster import cluster_input, fit_scaler  # noqa: E402


def main() -> dict:
    plt = setup_matplotlib()
    df = ensure_data()
    X = cluster_input(df)
    Xs = fit_scaler(X).transform(X)
    labels = pd.read_csv(CLUSTER_LABELS_CSV)["cluster"].to_numpy()
    k = int(labels.max()) + 1
    p = PCA(random_state=SEED).fit(Xs)
    Z = p.transform(Xs)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    for c in range(k):
        ax.scatter(*Z[labels == c, :3].T, s=3, alpha=.25, color=PALETTE[c], label=persona_name(c))
    ax.legend(markerscale=3, fontsize=8)
    ax.set(xlabel="PC1", ylabel="PC2", zlabel="PC3",
           title=f"PCA 3D (supplement): explained variance {p.explained_variance_ratio_[:3].sum():.1%}; k={k}")
    fig.tight_layout()
    fig.savefig(FIGURES / "pca-3d-supplement.png", dpi=140)
    plt.close(fig)

    means = np.stack([Xs[labels == c].mean(0) for c in range(k)])
    fig, ax = plt.subplots(figsize=(9, 4))
    im = ax.imshow(means, cmap="coolwarm", vmin=-2, vmax=2)
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=25, ha="right")
    ax.set_yticks(range(k), [persona_name(c) for c in range(k)])
    for i in range(k):
        for j in range(len(FEATURES)):
            ax.text(j, i, f"{means[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Cluster means in robust-scaled space (all 6 inputs — not limited to the PCA plane)")
    fig.colorbar(im, ax=ax, label="robust-scaled mean")
    fig.tight_layout()
    fig.savefig(FIGURES / "cluster-profile-supplement.png", dpi=140)
    plt.close(fig)

    out = {"chosen_k": k, "evr_2d": float(p.explained_variance_ratio_[:2].sum()),
           "evr_3d": float(p.explained_variance_ratio_[:3].sum()),
           "profiles": {str(i): dict(zip(FEATURES, row.tolist())) for i, row in enumerate(means)},
           "policy": "Data and clustering inputs are unchanged. PCA is fitted to all six robust-scaled inputs; "
                     "3D and profile plots are supplementary views of the same labels."}
    (REPORTS / "projection-review.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[evaluate_projection] EVR 2D={out['evr_2d']:.4f} 3D={out['evr_3d']:.4f}")
    return out


if __name__ == "__main__":
    main()
