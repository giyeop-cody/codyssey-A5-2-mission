"""보너스 1 의 백엔드 — Streamlit 없이도 테스트할 수 있게 UI 와 분리한다.

predict_explain(고객 dict) → 연체확률·판정·소속 군집(페르소나)·SHAP 기여.
모델·스케일러·K-Means 는 run_all 과 **같은 함수**로 만든다(복사 구현 금지 → 결과가 갈라지지 않게).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

import config as C
from src import cluster as CL
from src._common import clf_split, ensure_data
from src.model import fit_mission23_model


@lru_cache(maxsize=1)
def backbone():
    import shap

    df = ensure_data()
    X = CL.cluster_input(df)
    scaler = CL.fit_scaler(X)
    Xs = scaler.transform(X)
    k = len(C.PERSONAS)
    km = CL.kmeans(Xs, k)
    labels = CL.relabel_by_risk(km.labels_, df)
    centroids = np.vstack([Xs[labels == c].mean(0) for c in range(k)])
    Xtr, _, ytr, _ = clf_split(df)
    pipe = fit_mission23_model(Xtr, ytr)
    ex = shap.TreeExplainer(pipe.named_steps["model"])
    return {"scaler": scaler, "centroids": centroids, "pipe": pipe, "explainer": ex}


def predict_explain(customer: dict) -> dict:
    b = backbone()
    row = pd.DataFrame([{f: float(customer[f]) for f in C.FEATURES}])
    p = float(b["pipe"].predict_proba(row)[0, 1])
    z = b["pipe"].named_steps["prep"].transform(row)
    sv = np.asarray(b["explainer"].shap_values(z))[0, :, 1]
    base = float(np.ravel(b["explainer"].expected_value)[1])
    zs = b["scaler"].transform(row)
    c = int(np.argmin(np.linalg.norm(b["centroids"] - zs, axis=1)))
    return {
        "p_overdue": p,
        "decision": "거절" if p >= C.REJECT_THRESHOLD else "승인",
        "cluster": c,
        "persona": C.PERSONAS[c]["ko"],
        "base_value": base,
        "shap": dict(zip(C.FEATURES, sv.tolist())),
        "sum_check": float(base + sv.sum() - p),
    }
