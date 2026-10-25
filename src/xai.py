"""모델 해석(XAI) — 원문 최종결과물 2·3·4, 기능요구 3.

- TreeExplainer(기본 tree_path_dependent) 를 Pipeline 안의 RF 에 적용. KernelExplainer 는 쓰지 않는다.
- 입력은 Pipeline 의 전처리(대치→표준화)를 거친 값이지만, 표준화는 피처별 단조 1:1 변환이라
  기여(φ)는 원본 피처에 그대로 귀속된다 → 그림·표의 피처 값은 **원본 단위**로 표시한다.
- 출력 공간 = RF predict_proba 의 클래스 1(연체) 확률. φ 단위 = 확률(×100 하면 %p).
- 이진분류라 shap_values 가 (n, f, 2) — 클래스 축을 반드시 [:, :, 1] 로 고른다(studylog 01 §4).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from config import APPROVE_MAX_P, FEATURES, REJECT_THRESHOLD


def explain(pipe, X: pd.DataFrame):
    rf = pipe.named_steps["model"]
    Z = pipe.named_steps["prep"].transform(X)
    ex = shap.TreeExplainer(rf)
    sv = np.asarray(ex.shap_values(Z))
    assert sv.ndim == 3 and sv.shape[2] == 2, f"예상 (n,f,2), 실제 {sv.shape}"
    sv1 = sv[:, :, 1]
    base1 = float(np.ravel(ex.expected_value)[1])
    return sv1, base1, ex


def efficiency(pipe, X, sv1, base1) -> dict:
    p = pipe.predict_proba(X)[:, 1]
    err = np.abs(base1 + sv1.sum(1) - p)
    return {"max_abs_err": float(err.max()), "mean_abs_err": float(err.mean()), "n": int(len(p))}


def global_importance(sv1: np.ndarray, X: pd.DataFrame, rf_importances: dict) -> dict:
    mabs = np.abs(sv1).mean(0)
    order = np.argsort(-mabs)
    rows = []
    for i in order:
        f = FEATURES[i]
        v = X[f].to_numpy(float)
        # 방향: 피처 값과 φ 의 상관 + 상·하위 25% 구간의 평균 φ
        q25, q75 = np.quantile(v, [0.25, 0.75])
        lo, hi = sv1[v <= q25, i], sv1[v >= q75, i]
        rows.append({
            "feature": f,
            "mean_abs_shap": float(mabs[i]),
            "corr_value_shap": float(np.corrcoef(v, sv1[:, i])[0, 1]),
            "mean_shap_low25": float(lo.mean()),
            "mean_shap_high75": float(hi.mean()),
            "share_of_total": float(mabs[i] / mabs.sum()),
        })
    shap_rank = [r["feature"] for r in rows]
    rf_rank = sorted(rf_importances, key=lambda f: -rf_importances[f])
    return {"rows": rows, "shap_rank": shap_rank, "rf_importance_rank": rf_rank,
            "ranks_identical": shap_rank == rf_rank,
            "top3_share": float(sum(r["share_of_total"] for r in rows[:3])),
            "top3_identical": shap_rank[:3] == rf_rank[:3]}


def select_cases(p: np.ndarray, y: np.ndarray, dist: np.ndarray, cl: np.ndarray, idx: np.ndarray) -> dict:
    """사례 선정 규칙(손으로 고르지 않는다):

    - 거절: p ≥ REJECT_THRESHOLD 인 고객 중 '자기 군집 중심과 가장 가까운'(가장 전형적인) 1명
    - 승인: p ≤ APPROVE_MAX_P 인 고객 중 자기 군집 중심과 가장 가까운 1명
    - 군집 대표: 각 군집에서 중심과 가장 가까운 1명(판정은 p 로 붙인다)
    - 부록(오분류): 실제 연체(y=1)인데 승인(p<0.5)된 고객 중 가장 전형적인 1명 — '잘한 예만' 방지
    극단값(p 최대/최소)을 고르지 않는 이유: 극단 사례는 설명이 쉬워 보이지만 대표성이 없다.
    """
    def pick(mask):
        cand = np.where(mask)[0]
        if len(cand) == 0:
            return None
        return int(cand[np.argmin(dist[cand])])

    out = {
        "reject": pick(p >= REJECT_THRESHOLD),
        "approve": pick(p <= APPROVE_MAX_P),
        "false_negative": pick((y == 1) & (p < REJECT_THRESHOLD)),
        "cluster_rep": {int(c): pick(cl == c) for c in np.unique(cl)},
    }
    out["pool_sizes"] = {"reject": int((p >= REJECT_THRESHOLD).sum()), "approve": int((p <= APPROVE_MAX_P).sum()),
                         "false_negative": int(((y == 1) & (p < REJECT_THRESHOLD)).sum())}
    out["row_index"] = {k: (int(idx[v]) if isinstance(v, int) else None) for k, v in out.items()
                        if k in ("reject", "approve", "false_negative")}
    return out


def case_record(i: int, X: pd.DataFrame, sv1, base1, p, y, cl) -> dict:
    contrib = sorted(zip(FEATURES, sv1[i].tolist(), X.iloc[i].tolist()), key=lambda t: -abs(t[1]))
    return {
        "csv_row": int(X.index[i]),
        "cluster": int(cl[i]),
        "p_overdue": float(p[i]),
        "decision": "거절" if p[i] >= REJECT_THRESHOLD else "승인",
        "actual_is_overdue": int(y[i]),
        "base_value": base1,
        "features": {f: float(v) for f, v in zip(FEATURES, X.iloc[i].tolist())},
        "contributions": [{"feature": f, "shap": s, "value": v} for f, s, v in contrib],
        "sum_check": float(base1 + sv1[i].sum() - p[i]),
    }


def dependence_facts(feature: str, sv1, X: pd.DataFrame, bins: int = 10) -> dict:
    """dependence 그림에서 '문장'을 뽑기 위한 수치: 구간별 평균 φ, φ 의 부호가 바뀌는 지점."""
    j = FEATURES.index(feature)
    v = X[feature].to_numpy(float)
    s = sv1[:, j]
    uniq = np.unique(v)
    if len(uniq) <= 12:  # 이산 변수(연체횟수·카드 수)
        table = [{"value": float(u), "n": int((v == u).sum()), "mean_shap": float(s[v == u].mean()),
                  "min_shap": float(s[v == u].min()), "max_shap": float(s[v == u].max())} for u in uniq]
    else:
        edges = np.unique(np.quantile(v, np.linspace(0, 1, bins + 1)))
        b = np.clip(np.digitize(v, edges[1:-1]), 0, len(edges) - 2)
        table = [{"lo": float(edges[k]), "hi": float(edges[k + 1]), "n": int((b == k).sum()),
                  "mean_shap": float(s[b == k].mean())} for k in range(len(edges) - 1)]
    # 부호 전환: 구간표의 평균 φ 가 부호를 바꾸는 곳.
    # (1차 구현은 정렬 후 이동평균의 0 교차였는데, 이산 변수에서 '0 에서 바뀐다'로 잘못 보고 → studylog 09 T6)
    flips = []
    for a, b in zip(table[:-1], table[1:]):
        if np.sign(a["mean_shap"]) != np.sign(b["mean_shap"]):
            if "value" in a:   # 이산: 값 쌍으로 보고(보간한 0.55회 같은 값은 의미가 없다)
                flips.append({"between": [a["value"], b["value"]]})
            else:              # 연속: 구간 중점 사이 선형보간
                xa, xb = (a["lo"] + a["hi"]) / 2, (b["lo"] + b["hi"]) / 2
                x0 = xa + (0 - a["mean_shap"]) * (xb - xa) / (b["mean_shap"] - a["mean_shap"])
                flips.append({"at": float(x0), "bins": [[a["lo"], a["hi"]], [b["lo"], b["hi"]]]})
    steps = ([{"from": a["value"], "to": b["value"], "increase": float(b["mean_shap"] - a["mean_shap"])}
              for a, b in zip(table[:-1], table[1:])] if table and "value" in table[0] else None)
    return {"feature": feature, "table": table, "sign_flips": flips, "steps": steps,
            "corr_value_shap": float(np.corrcoef(v, s)[0, 1]),
            "shap_range": [float(s.min()), float(s.max())]}


def interaction_partner(feature: str, sv1, X: pd.DataFrame) -> str:
    j = FEATURES.index(feature)
    inds = shap.utils.approximate_interactions(j, sv1, X.to_numpy(float))
    return FEATURES[int(inds[0])]


def cluster_shap(sv1, cl, p) -> list[dict]:
    """군집별 평균 φ — 페르소나와 '왜 위험한가'를 잇는 표."""
    out = []
    for c in np.unique(cl):
        m = cl == c
        out.append({"cluster": int(c), "n_test": int(m.sum()), "mean_p": float(p[m].mean()),
                    "reject_share": float((p[m] >= REJECT_THRESHOLD).mean()),
                    "mean_shap": dict(zip(FEATURES, sv1[m].mean(0).tolist()))})
    return out


# ── 그림 ─────────────────────────────────────────────────────────────────────

def _expl(i, sv1, base1, X):
    return shap.Explanation(values=sv1[i], base_values=base1, data=X.iloc[i].to_numpy(float),
                            feature_names=list(FEATURES))


def plot_summary(sv1, X, path):
    import matplotlib.pyplot as plt
    plt.figure()
    import inspect
    kwargs = {}
    if "rng" in inspect.signature(shap.summary_plot).parameters:
        kwargs["rng"] = np.random.default_rng(0)
    else:
        # SHAP 0.46 uses NumPy global RNG. Restore caller state after plotting.
        rng_state = np.random.get_state()
        np.random.seed(0)
    try:
        shap.summary_plot(sv1, X, feature_names=list(FEATURES), show=False, plot_size=(8, 4.8), **kwargs)
    finally:
        if not kwargs:
            np.random.set_state(rng_state)
    ax = plt.gca()
    ax.set_xlabel("SHAP value (prob. units of P(overdue); + pushes toward REJECT)", fontsize=10)
    plt.title(f"Global: SHAP summary (beeswarm) — A5-1 RF, test n={len(X)}", fontsize=11)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close("all")


def plot_waterfall(i, sv1, base1, X, p, title, path):
    import matplotlib.pyplot as plt
    plt.figure()
    shap.plots.waterfall(_expl(i, sv1, base1, X), max_display=7, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 4.6)
    fig.suptitle(f"{title}\nP(overdue)={p[i]:.4f}  base E[f(X)]={base1:.4f}  (csv row {X.index[i]})",
                 fontsize=10, y=1.02)
    plt.savefig(path, bbox_inches="tight")
    plt.close("all")


def save_force_html(i, sv1, base1, X, path):
    fp = shap.plots.force(base1, sv1[i], X.iloc[i].round(2), feature_names=list(FEATURES))
    shap.save_html(str(path), fp)


def plot_dependence(feature, partner, sv1, X, facts, path):
    import matplotlib.pyplot as plt

    from config import SEED
    # shap 0.52 dependence_legacy 는 점 순서를 전역 np.random.shuffle 로 섞는다 → 실행마다 PNG 가 달라졌다
    # (studylog 09 T8). 전역 시드를 그림 직전에 고정해 바이트 재현을 회복한다.
    np.random.seed(SEED)
    shap.dependence_plot(feature, sv1, X, feature_names=list(FEATURES), interaction_index=partner,
                         show=False, alpha=0.6, dot_size=10)
    ax = plt.gca()
    ax.axhline(0, color="grey", lw=0.8, ls="--")
    for fl in facts["sign_flips"][:1]:
        if "at" in fl:
            x0, txt = fl["at"], f"SHAP sign flips ~{fl['at']:.3g}"
        else:
            x0 = sum(fl["between"]) / 2
            txt = f"SHAP sign flips between {fl['between'][0]:g} and {fl['between'][1]:g}"
        ax.axvline(x0, color="crimson", lw=0.9, ls=":")
        ax.annotate(txt, (x0, ax.get_ylim()[1]), fontsize=8, color="crimson", ha="left", va="top",
                    xytext=(3, -3), textcoords="offset points")
    ax.set_ylabel(f"SHAP({feature})  [prob. units]")
    ax.set_title(f"Dependence: {feature} (color = {partner})", fontsize=11)
    fig = plt.gcf()
    fig.set_size_inches(7, 4.4)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close("all")
