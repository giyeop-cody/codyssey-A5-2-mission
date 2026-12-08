"""분류 모델 — 원문 L48 「Mission 23(=A5-1)에서 학습한 분류 모델」을 그대로 재현한다.

A5-1 은 모델 파일을 남기지 않았다. 그래서 '같은 데이터 + 같은 코드 + 같은 시드'로 다시 만들고,
A5-1 이 reports 에 남긴 숫자(CV best AUC·test AUC·특징중요도 6개)와 **float 완전 일치**를 검사한다.
일치하지 않으면 그 모델은 'Mission 23 모델'이 아니므로 run_all 이 실패한다.
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import A51_REF, FEATURES, RF_PARAM_GRID, RF_PARAMS, SEED


def build_pipeline(**rf_params) -> Pipeline:
    """A5-1 src/features.py::build_preprocessor(수치형: median→StandardScaler) + RF 와 같은 구조."""
    prep = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                                ("sc", StandardScaler())]), list(FEATURES))])
    return Pipeline([("prep", prep), ("model", RandomForestClassifier(random_state=SEED, n_jobs=1, **rf_params))])


def fit_mission23_model(Xtr, ytr) -> Pipeline:
    return build_pipeline(**RF_PARAMS).fit(Xtr, ytr)


def provenance(Xtr, ytr, Xte, yte, fitted: Pipeline, run_grid: bool = True) -> dict:
    """재현 증명. run_grid=True 면 A5-1 의 GridSearch(프로토콜 B)를 다시 돌려 best 가 같은지까지 본다."""
    proba = fitted.predict_proba(Xte)[:, 1]
    auc = float(roc_auc_score(yte, proba))
    imp = dict(zip(FEATURES, fitted.named_steps["model"].feature_importances_.tolist()))
    out = {
        "a51_commit": A51_REF["commit"],
        "rf_params": RF_PARAMS,
        "train_n": int(len(Xtr)), "test_n": int(len(Xte)), "test_positive_n": int(yte.sum()),
        "test_auc": auc,
        "test_auc_matches_a51": auc == A51_REF["test_auc"],
        "importances": imp,
        "importances_match_a51": all(imp[f] == A51_REF["importances"][f] for f in FEATURES),
    }
    if run_grid:
        gs = GridSearchCV(build_pipeline(), {f"model__{k}": v for k, v in RF_PARAM_GRID.items()},
                          cv=StratifiedKFold(n_splits=5), scoring="roc_auc", n_jobs=-1).fit(Xtr, ytr)
        best = {k.split("__")[1]: v for k, v in gs.best_params_.items()}
        out["grid"] = {
            "best_params": best,
            "best_params_match": best == RF_PARAMS,
            "cv_best_auc": float(gs.best_score_),
            "cv_best_auc_matches_a51": float(gs.best_score_) == A51_REF["cv_best_auc"],
            "best_estimator_proba_identical": bool(np.array_equal(gs.best_estimator_.predict_proba(Xte), fitted.predict_proba(Xte))),
        }
    out["all_match"] = bool(out["test_auc_matches_a51"] and out["importances_match_a51"]
                            and (not run_grid or (out["grid"]["best_params_match"]
                                                  and out["grid"]["cv_best_auc_matches_a51"]
                                                  and out["grid"]["best_estimator_proba_identical"])))
    return out
