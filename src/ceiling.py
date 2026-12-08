"""라벨 잡음이 정하는 성능 상한 — 분석 전용(모델·군집 입력에 쓰지 않는다).

원문 생성기(data_gen.py)를 그대로 읽으면 라벨은 이렇게 만들어진다:
    score = round(clip(μ(x) + ε, 0, 1000)),  ε ~ N(0, 30)
    μ(x)  = 300 + income/100·3 − 50·overdue − 100·debt          (income 은 csv 에 이미 max(·,1500) 적용)
    y = 1 ⇔ score < T(하위 15% 분위 = 292.0) AND U > 0.2          (문턱 아래 고객의 20% 는 무작위로 0)
→ round(s) < T ⇔ s < T − 0.5 (경계는 측도 0) 이므로 참 확률(베이즈 최적, '오라클')은
    p*(x) = 0.8 · Φ((T − 0.5 − μ(x)) / 30)
오라클의 AUC 가 이 데이터에서 어떤 모델도 기대값으로 넘을 수 없는 상한이다. (T 를 실현 데이터의 상수로 '아는'
만큼 아주 약간 낙관적.) 유도 검증값(잔차 sd, 문턱 아래 y=1 비율)을 함께 기록해 유도가 맞는지 데이터로 확인한다.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score

from config import GEN_KEEP_BELOW, GEN_NOISE_SD, REJECT_THRESHOLD, SEED

CALIB_BINS = ((0, .05), (.05, .2), (.2, .5), (.5, .7), (.7, GEN_KEEP_BELOW + 0.01))
BOOT = 2000

_ERF = np.vectorize(math.erf, otypes=[float])


def norm_cdf(z) -> np.ndarray:
    """표준정규 누적분포 Φ(z) = (1 + erf(z/√2)) / 2 — 원문 7절 허용 라이브러리(NumPy)와 표준 math 로만 계산(scipy 미사용)."""
    return 0.5 * (1.0 + _ERF(np.asarray(z, dtype=float) / math.sqrt(2.0)))


def mu(X: pd.DataFrame) -> pd.Series:
    """잡음 없는 신용점수(생성식 그대로)."""
    return 300 + X["annual_income"] / 100 * 3 - X["overdue_count_6m"] * 50 - X["debt_ratio"] * 100


def label_threshold(df: pd.DataFrame) -> float:
    return float(df["credit_score"].quantile(0.15))


def p_star(X: pd.DataFrame, T: float) -> np.ndarray:
    return GEN_KEEP_BELOW * norm_cdf((T - 0.5 - np.asarray(mu(X), dtype=float)) / GEN_NOISE_SD)


def analyze(df: pd.DataFrame, Xte: pd.DataFrame, yte: pd.Series, p_rf: np.ndarray) -> dict:
    T = label_threshold(df)
    below = df["credit_score"] < T
    resid = df["credit_score"] - mu(df)
    y = np.asarray(yte)
    p_or = p_star(Xte, T)
    auc_rf, auc_or = roc_auc_score(y, p_rf), roc_auc_score(y, p_or)
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(BOOT):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            diffs.append(roc_auc_score(y[i], p_or[i]) - roc_auc_score(y[i], p_rf[i]))
    diffs = np.asarray(diffs)
    n_rej_or = int((p_or >= REJECT_THRESHOLD).sum())
    return {
        "purpose": "분석 전용 — 생성식으로 계산한 참 확률 p*(오라클)과 RF 비교. 모델·군집 입력에 쓰지 않음",
        "formula": f"p* = {GEN_KEEP_BELOW}·Φ((T−0.5−μ)/{GEN_NOISE_SD}),  μ = 300 + income/100·3 − 50·overdue − 100·debt",
        "derivation_checks": {
            "threshold_T": T, "cut_score": T - 0.5,
            "resid_mean": float(resid.mean()), "resid_std": float(resid.std()),
            "share_y1_below_T": float(df.loc[below, "is_overdue"].mean()),
            "share_y1_at_or_above_T": float(df.loc[~below, "is_overdue"].mean()),
            "oracle_mean_all": float(p_star(df, T).mean()), "actual_rate_all": float(df["is_overdue"].mean()),
        },
        "test_n": int(len(y)),
        "auc": {"rf": float(auc_rf), "oracle": float(auc_or), "gap": float(auc_or - auc_rf),
                "gap_boot_ci95": [float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))], "boot_n": int(len(diffs)),
                "rf_share_of_ceiling_above_random": float((auc_rf - .5) / (auc_or - .5))},
        "brier": {"rf": float(brier_score_loss(y, p_rf)), "oracle": float(brier_score_loss(y, p_or))},
        "max_true_risk": GEN_KEEP_BELOW,
        "confusion_at_reject_threshold": {
            name: dict(zip(["tn", "fp", "fn", "tp"], map(int, confusion_matrix(y, pp >= REJECT_THRESHOLD).ravel())))
            for name, pp in (("rf", p_rf), ("oracle", p_or))},
        "reject_n": {"rf": int((p_rf >= REJECT_THRESHOLD).sum()), "oracle": n_rej_or},
        "errors_at_reject_threshold": {name: int(((pp >= REJECT_THRESHOLD).astype(int) != y).sum())
                                       for name, pp in (("rf", p_rf), ("oracle", p_or))},
        "rf_threshold_matching_oracle_reject_n": float(np.sort(p_rf)[::-1][n_rej_or - 1]),
        "calibration_by_oracle_bin": [
            {"bin": [lo, hi], "n": int(m.sum()), "oracle_mean": float(p_or[m].mean()),
             "rf_mean": float(p_rf[m].mean()), "actual_rate": float(y[m].mean())}
            for lo, hi in CALIB_BINS for m in [(p_or >= lo) & (p_or < hi)] if m.sum()],
        "corr_rf_oracle": float(np.corrcoef(p_rf, p_or)[0, 1]),
    }
