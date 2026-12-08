"""고객 군집화(원문 최종결과물 1 · 기능요구 2).

입력 = 6피처(타깃 2열 제외) → RobustScaler → K-Means(k=2~8) 스윕 → 원문 K 결정 가이드(실루엣 우선·엘보 보조·해석 가능성)로 K 선택
→ PCA 2D(EVR 각인) → 군집 통계·페르소나 근거표.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import RobustScaler, StandardScaler

from config import (ELBOW_RANGE, ELBOW_TOLERANCE, FEATURES, K_RANGE, K_SHORTLIST, N_INIT, RULE_SINGLE_FEATURE_ARI,
                    RULE_STABILITY_MIN_ARI, SEED, SIL_BOOT, SIL_BOOT_N, SIL_SAMPLE_SCALING, STABILITY_SEEDS,
                    TARGETS)


def cluster_input(df: pd.DataFrame) -> pd.DataFrame:
    """군집화 입력: 6피처만. 타깃이 섞이면 즉시 실패(원문 L92)."""
    X = df[FEATURES].copy()
    assert not set(TARGETS) & set(X.columns), "타깃이 군집 입력에 섞였다"
    assert X.isna().sum().sum() == 0, "결측이 있다 — 대치 정책을 먼저 정해야 한다"
    return X


def fit_scaler(X: pd.DataFrame) -> RobustScaler:
    """중앙값/IQR 스케일링: 원본과 6개 입력을 유지하고 이상치 영향을 줄인다."""
    return RobustScaler().fit(X)


def kmeans_1d(x: np.ndarray, k: int) -> np.ndarray:
    """피처 1개로 만든 k-분할(R1 비교 기준). overdue_count_6m 은 값이 5종뿐이라 k≥6 이면
    sklearn 이 ConvergenceWarning(군집 수 < k)을 낸다 — 예상된 상황이고 ARI 는 그대로 유효하므로 이 호출에서만 숨긴다.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(x)


def kmeans(Xs: np.ndarray, k: int, seed: int = SEED) -> KMeans:
    return KMeans(n_clusters=k, n_init=N_INIT, random_state=seed).fit(Xs)


def kneedle(ks, wcss) -> tuple[int, list[float]]:
    """정규화 WCSS 곡선과 양 끝을 잇는 현 사이 거리 최대점 = elbow."""
    ks = np.asarray(ks, float)
    w = np.asarray(wcss, float)
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (w - w.min()) / (w.max() - w.min())
    d = (1 - x) - y
    return int(ks[int(np.argmax(d))]), d.round(4).tolist()


def sweep(Xs: np.ndarray) -> dict:
    """k=1~10 WCSS(엘보), k=2~8 실루엣(전체+부트스트랩)·크기·안정성·단일변수 ARI."""
    rng = np.random.default_rng(SEED)
    wcss = {}
    models = {}
    for k in ELBOW_RANGE:
        km = kmeans(Xs, k)
        wcss[k] = float(km.inertia_)
        models[k] = km
    knee, knee_d = kneedle(ELBOW_RANGE, [wcss[k] for k in ELBOW_RANGE])

    rows = []
    for k in K_RANGE:
        lab = models[k].labels_
        sil = float(silhouette_score(Xs, lab))
        boot = []
        for _ in range(SIL_BOOT):
            idx = rng.choice(len(Xs), SIL_BOOT_N, replace=False)
            boot.append(silhouette_score(Xs[idx], lab[idx]))
        # R2 안정성: 시드 10개 각각 n_init=N_INIT 로 적합 → 최저 inertia 해 대비 ARI
        fits = [kmeans(Xs, k, seed=s) for s in STABILITY_SEEDS]
        best = min(fits, key=lambda m: m.inertia_).labels_
        aris = [adjusted_rand_score(best, m.labels_) for m in fits]
        # R1 단일변수: 각 피처 하나만으로 1D K-Means 한 분할과의 ARI 최대값
        single = {}
        for j, f in enumerate(FEATURES):
            l1 = kmeans_1d(Xs[:, [j]], k)
            single[f] = float(adjusted_rand_score(lab, l1))
        top_f = max(single, key=single.get)
        rows.append({
            "k": k,
            "wcss": wcss[k],
            "wcss_per_n": wcss[k] / len(Xs),
            "silhouette": sil,
            "sil_boot_mean": float(np.mean(boot)),
            "sil_boot_sd": float(np.std(boot)),
            "sizes": np.bincount(lab).tolist(),
            "stability_ari_min": float(min(aris)),
            "stability_ari_mean": float(np.mean(aris)),
            "single_feature_ari_max": single[top_f],
            "single_feature": top_f,
        })
    return {"rows": rows, "wcss_all": wcss, "knee": knee, "knee_dist": knee_d}


def choose_k(sw: dict) -> dict:
    """원문 4-2 'K 결정 가이드'를 3단계 규칙으로 옮긴다(상수는 config.py).

    ① Silhouette 우선 — 실루엣 상위 K_SHORTLIST 개만 후보
    ② Elbow 보조     — knee 와 ±ELBOW_TOLERANCE 이내
    ③ 해석 가능성    — 단일 변수 분할과 같지 않음(ARI < RULE_SINGLE_FEATURE_ARI) · 시드 안정(최저 ARI ≥ RULE_STABILITY_MIN_ARI)
    후보 안에서 ①②③ 모두 통과한 실루엣 최상위를 고른다. 없으면 ①③, 그래도 없으면 실루엣 최댓값.
    """
    rows = sw["rows"]
    knee = sw["knee"]
    ranked = sorted(rows, key=lambda r: -r["silhouette"])
    rank = {r["k"]: i + 1 for i, r in enumerate(ranked)}
    sil_best = ranked[0]
    trace = []
    for r in rows:
        s1 = rank[r["k"]] <= K_SHORTLIST
        s2 = abs(r["k"] - knee) <= ELBOW_TOLERANCE
        s3a = r["single_feature_ari_max"] < RULE_SINGLE_FEATURE_ARI
        s3b = r["stability_ari_min"] >= RULE_STABILITY_MIN_ARI
        why = [f"S1 실루엣 {rank[r['k']]}위({r['silhouette']:.4f}) — 상위 {K_SHORTLIST} {'이내' if s1 else '밖'}",
               f"S2 엘보 knee={knee} 와 차이 {abs(r['k'] - knee)} — {'일치' if s2 else '불일치'}(±{ELBOW_TOLERANCE})",
               f"S3a 단일변수({r['single_feature']}) 분할과 ARI {r['single_feature_ari_max']:.3f} — "
               f"{'새 정보 있음' if s3a else '피처 1개 구간 나누기와 같음(페르소나 불가)'}",
               f"S3b 시드 안정성 최저 ARI {r['stability_ari_min']:.3f} — {'안정' if s3b else '불안정'}"]
        trace.append({"k": r["k"], "silhouette_rank": rank[r["k"]], "S1": s1, "S2": s2, "S3": bool(s3a and s3b),
                      "통과": bool(s1 and s2 and s3a and s3b), "사유": why})
    t_by_k = {t["k"]: t for t in trace}
    short = [r for r in ranked if t_by_k[r["k"]]["S1"]]
    for tier, ok in (("S1+S2+S3", lambda t: t["S1"] and t["S2"] and t["S3"]),
                     ("S1+S3", lambda t: t["S1"] and t["S3"])):
        pick = [r for r in short if ok(t_by_k[r["k"]])]
        if pick:
            chosen, tier_used = pick[0], tier
            break
    else:
        chosen, tier_used = sil_best, "S1 only (silhouette max fallback)"
    return {
        "chosen_k": chosen["k"],
        "rule_tier": tier_used,
        "silhouette_best_k": sil_best["k"],
        "silhouette_best": sil_best["silhouette"],
        "chosen_silhouette": chosen["silhouette"],
        "chosen_silhouette_rank": rank[chosen["k"]],
        "elbow_knee_k": knee,
        "elbow_knee_within_1_of_chosen": abs(knee - chosen["k"]) <= ELBOW_TOLERANCE,
        "candidates": [r["k"] for r in short],
        "trace": trace,
    }


def scaling_compare(X: pd.DataFrame, k: int) -> dict:
    """스케일링이 '비슷함'의 정의를 바꾼다는 증거: 무스케일 / Standard / Robust."""
    out = {}
    for name, Xt in [("none", X.to_numpy(float)),
                     ("standard", StandardScaler().fit_transform(X)),
                     ("robust", RobustScaler().fit_transform(X))]:
        lab = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit_predict(Xt)
        # 각 피처 1개로 만든 분할과의 ARI → 무엇이 군집을 '지배'하는가
        dom = {f: float(adjusted_rand_score(lab, kmeans_1d(Xt[:, [j]], k))) for j, f in enumerate(FEATURES)}
        top = max(dom, key=dom.get)
        out[name] = {
            "silhouette_sample": float(silhouette_score(Xt, lab, sample_size=SIL_SAMPLE_SCALING, random_state=SEED)),
            "sizes": np.bincount(lab).tolist(),
            "dominant_feature": top,
            "dominant_ari": dom[top],
            "feature_std": {f: float(Xt[:, j].std()) for j, f in enumerate(FEATURES)},
        }
    return out


def pca_2d(Xs: np.ndarray) -> dict:
    full = PCA(random_state=SEED).fit(Xs)
    p2 = PCA(n_components=2, random_state=SEED).fit(Xs)
    return {
        "model": p2,
        "Z": p2.transform(Xs),
        "evr": p2.explained_variance_ratio_.tolist(),
        "evr_2d_sum": float(p2.explained_variance_ratio_.sum()),
        "evr_all": full.explained_variance_ratio_.tolist(),
        "loadings": {f"PC{i+1}": dict(zip(FEATURES, p2.components_[i].round(4).tolist())) for i in range(2)},
        # 피처별로 2D 평면이 담은 분산 비율 = Σ_k corr(feature, PC_k)^2 = Σ_k loading^2·λ_k / var(feature)
        "feature_var_captured_2d": dict(zip(FEATURES, ((p2.components_ ** 2) * p2.explained_variance_[:, None]).sum(0)
                                            / Xs.var(axis=0, ddof=1))),
    }


def profile(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """군집별 통계표. 타깃 2열은 '사후 확인용'으로만 붙인다(군집 입력엔 없음)."""
    g = df.assign(cluster=labels).groupby("cluster")
    prof = g[FEATURES].mean()
    prof.insert(0, "n", g.size())
    prof["share"] = prof["n"] / len(df)
    prof["overdue_ge1_share"] = g["overdue_count_6m"].apply(lambda s: float((s >= 1).mean()))
    prof["overdue_ge2_share"] = g["overdue_count_6m"].apply(lambda s: float((s >= 2).mean()))
    prof["actual_overdue_rate"] = g["is_overdue"].mean()
    prof["credit_score_mean"] = g["credit_score"].mean()
    return prof


def zprofile(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """군집 평균을 전체 평균·표준편차로 표준화(z) — 페르소나 문장의 '차이'를 재는 자."""
    mu, sd = df[FEATURES].mean(), df[FEATURES].std(ddof=0)
    return (df.assign(cluster=labels).groupby("cluster")[FEATURES].mean() - mu) / sd


def relabel_by_risk(labels: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    """군집 번호를 '사후 실제 연체율' 오름차순으로 다시 붙인다(C0=가장 안전). 그림·표 가독성용.

    K-Means 번호는 임의라 시드·버전에 따라 바뀐다 → 정렬 기준을 고정해야 README 가 안 깨진다.
    """
    rate = pd.Series(df["is_overdue"].values).groupby(labels).mean().sort_values(kind="mergesort")
    mapping = {old: new for new, old in enumerate(rate.index)}
    return np.vectorize(mapping.get)(labels)


def compare_algorithms(Xs: np.ndarray, k: int, km_labels: np.ndarray, overdue: np.ndarray | None = None) -> dict:
    """보너스 2: DBSCAN·Agglomerative(ward) vs K-Means.

    DBSCAN eps 는 k-거리 그래프(min_samples 번째 이웃 거리)의 분위로 정한다 — 기존 probe 의
    '앞 3피처 노름 5% 분위'는 6차원 거리와 무관해서 폐기(studylog 08 X7).
    """
    from sklearn.cluster import DBSCAN, AgglomerativeClustering
    from sklearn.neighbors import NearestNeighbors

    out = {"kmeans": {"silhouette": float(silhouette_score(Xs, km_labels)),
                      "sizes": np.bincount(km_labels).tolist()}}
    ag = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xs)
    out["agglomerative_ward"] = {
        "silhouette": float(silhouette_score(Xs, ag)),
        "sizes": np.bincount(ag).tolist(),
        "ari_vs_kmeans": float(adjusted_rand_score(km_labels, ag)),
    }
    min_samples = 2 * Xs.shape[1]   # 관례: 2×차원
    nn = NearestNeighbors(n_neighbors=min_samples).fit(Xs)
    kd = np.sort(nn.kneighbors(Xs)[0][:, -1])
    db_rows = []
    for q in (0.50, 0.75, 0.90, 0.95):
        eps = float(np.quantile(kd, q))
        lab = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Xs)
        n_cl = len(set(lab)) - (1 if -1 in lab else 0)
        mask = lab != -1
        sil = float(silhouette_score(Xs[mask], lab[mask])) if n_cl >= 2 and mask.sum() > n_cl else None
        sizes = np.bincount(lab[mask]).tolist() if mask.any() else []
        db_rows.append({"eps_quantile": q, "eps": eps, "min_samples": min_samples, "n_clusters": n_cl,
                        "noise_share": float((~mask).mean()), "silhouette_non_noise": sil,
                        "largest_cluster_share": (max(sizes) / len(Xs)) if sizes else 0.0,
                        "ari_vs_kmeans": float(adjusted_rand_score(km_labels, lab))})
    if overdue is not None:   # 무엇을 '찾았나': 연체횟수 층(0/1/≥2)과의 일치도
        lvl = np.clip(overdue, 0, 2)
        out["kmeans"]["ari_vs_overdue_level"] = float(adjusted_rand_score(lvl, km_labels))
        out["agglomerative_ward"]["ari_vs_overdue_level"] = float(adjusted_rand_score(lvl, ag))
        for r in db_rows:
            lab = DBSCAN(eps=r["eps"], min_samples=min_samples).fit_predict(Xs)
            r["ari_vs_overdue_level"] = float(adjusted_rand_score(lvl, lab))
    out["dbscan"] = db_rows
    out["kdist_quantiles"] = {str(q): float(np.quantile(kd, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    return out
