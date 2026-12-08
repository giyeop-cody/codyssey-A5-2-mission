"""미션 산출물 검사 — 정책·K 규칙·페르소나 주장·모델 출처·SHAP 정합성.

reports/*.json 은 conftest 의 autouse bootstrap 이 없으면 만든다(run_all.py).
'통과하지만 무의미한 테스트'를 피하려고, 값의 존재가 아니라 **값 사이의 관계**를 검사한다.
"""
import hashlib
import json
import os
import pathlib
import re
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402

REP = ROOT / "reports"


def rj(n):
    return json.loads((REP / n).read_text(encoding="utf-8"))


# ── 데이터 정책(원문 L91~95) ─────────────────────────────────────────────────

def test_생성기는_A51_원본과_바이트_일치():
    sha = hashlib.sha256((ROOT / "data_gen.py").read_bytes()).hexdigest()
    assert sha == C.A51_REF["data_gen_sha256"]


@pytest.mark.skipif(not os.environ.get("TASKMAP_DIR"), reason="TASKMAP_DIR(비공개 taskmap 클론 경로) 미지정")
def test_생성기는_원문_코드블록과_바이트_일치():
    """원문 md 에서 코드블록을 '직접' 꺼내 비교 — 내 복사본을 믿지 않는다."""
    md = pathlib.Path(os.environ["TASKMAP_DIR"], "A5-2", "a5-2-description.md").read_text(encoding="utf-8")
    block = re.search(r"```css\n(.*?)```", md, re.S).group(1)
    assert block.encode("utf-8") == (ROOT / "data_gen.py").read_bytes()


def test_csv는_A51과_같고_실행후에도_변하지_않는다():
    f = rj("data_facts.json")
    assert f["matches_a51"] == {"data_gen.py": True, "finance_data.csv": True}
    assert f["csv_unchanged_after_run"] is True
    assert f["rows"] == 10000 and len(f["cols"]) == 8 and f["na_total"] == 0


def test_군집_입력에_타깃이_없고_섞이면_실패한다(monkeypatch):
    import src.cluster as CL
    df = pd.read_csv(ROOT / "data" / "finance_data.csv")
    X = CL.cluster_input(df)
    assert list(X.columns) == C.FEATURES
    assert not set(C.TARGETS) & set(X.columns)
    # 구분력: 누군가 피처 목록에 타깃을 넣으면 cluster_input 이 멈춰야 한다
    monkeypatch.setattr(CL, "FEATURES", C.FEATURES + ["is_overdue"])
    with pytest.raises(AssertionError):
        CL.cluster_input(df)


# ── K 선택 규칙(사전 고정) ───────────────────────────────────────────────────

def test_kneedle_은_명백한_무릎을_찾는다():
    from src.cluster import kneedle
    k, _ = kneedle([1, 2, 3, 4, 5, 6], [100, 30, 20, 15, 12, 10])
    assert k == 2


def test_규칙을_다시_적용하면_같은_k():
    from src.cluster import choose_k
    ks = rj("k_selection.json")
    again = choose_k({"rows": ks["rows"], "knee": ks["elbow"]["knee_k"]})
    assert again["chosen_k"] == ks["choice"]["chosen_k"]
    assert again["chosen_k"] == len(C.PERSONAS), "페르소나 정의 수와 선택 k 가 다르다"


def _row(k, sil, single=0.3, stab=0.95):
    return {"k": k, "silhouette": sil, "single_feature_ari_max": single, "single_feature": "x", "stability_ari_min": stab}


def test_K규칙_실루엣이_최우선이다():
    """S1: 실루엣 상위 후보 밖의 K 는 엘보와 맞아도 고르지 않는다."""
    from src.cluster import choose_k
    rows = [_row(2, .30), _row(3, .25), _row(4, .10)]
    assert choose_k({"rows": rows, "knee": 4})["chosen_k"] in (2, 3)


def test_K규칙_실루엣_1위가_단일변수_분할이면_해석가능성으로_뺀다():
    """S3: 실루엣 1위라도 피처 1개 구간 나누기와 같으면(ARI≥0.95) 페르소나가 아니다 → 상위 후보 중 다음."""
    from src.cluster import choose_k
    rows = [_row(2, .20, single=1.0), _row(3, .12), _row(4, .15)]
    ch = choose_k({"rows": rows, "knee": 4})
    assert ch["chosen_k"] == 4 and ch["rule_tier"] == "S1+S2+S3"


def test_K규칙_모든_조건이_같으면_실루엣_1위():
    from src.cluster import choose_k
    rows = [_row(2, .20), _row(3, .15), _row(4, .10)]
    assert choose_k({"rows": rows, "knee": 2})["chosen_k"] == 2


def test_K규칙_후보가_모두_탈락하면_실루엣_최댓값으로_되돌아간다():
    from src.cluster import choose_k
    rows = [_row(2, .20, single=1.0), _row(3, .15, stab=.3), _row(4, .10)]
    ch = choose_k({"rows": rows, "knee": 4})
    assert ch["chosen_k"] == 2 and ch["rule_tier"].startswith("S1 only")


def test_실루엣_1위를_버린_이유가_수치로_남아있다():
    ks = rj("k_selection.json")
    ch = ks["choice"]
    if ch["chosen_k"] != ch["silhouette_best_k"]:
        tr = next(t for t in ch["trace"] if t["k"] == ch["silhouette_best_k"])
        assert tr["통과"] is False and (tr["S2"] is False or tr["S3"] is False)
        assert any(s.startswith(("S2", "S3")) for s in tr["사유"])
    chosen = next(t for t in ch["trace"] if t["k"] == ch["chosen_k"])
    assert chosen["S1"], "선택 K 는 실루엣 상위 후보 안에 있어야 한다(실루엣 우선)"


# ── 페르소나 이름이 주장하는 것 ──────────────────────────────────────────────

def test_페르소나_이름의_주장이_z프로파일과_맞다():
    zp = rj("clusters.json")["zprofile"]
    for c, p in C.PERSONAS.items():
        for feat, op, thr in p["claims"]:
            z = zp[str(c)][feat]
            assert abs(thr) >= C.PERSONA_MIN_ABS_Z
            assert (z < thr) if op == "<" else (z > thr), f"C{c} {p['ko']}: {feat} z={z:.2f} 가 '{op}{thr}' 를 못 지킨다"


def test_차이가_작은_변수는_이름에_쓰지_않는다():
    """|z|<0.5 인 변수(예: C1 의 소득 z≈−0.46)는 이름에 쓰지 않는다 — 데이터가 지지하지 않는 '고소득/저소득' 방지."""
    zp = rj("clusters.json")["zprofile"]
    words = {"annual_income": ("income", "소득"), "spending_score": ("spend", "소비"), "credit_card_count": ("card", "카드")}
    for c, p in C.PERSONAS.items():
        for f, ws in words.items():
            if abs(zp[str(c)][f]) < C.PERSONA_MIN_ABS_Z:
                assert not any(w in (p["en"] + p["ko"]).lower() for w in ws), f"C{c} 이름이 근거 없는 {f} 를 말한다"


def test_군집_번호는_사후_연체율_오름차순():
    prof = rj("clusters.json")["profile"]
    r = [prof[str(c)]["actual_overdue_rate"] for c in range(len(prof))]
    assert r == sorted(r)


# ── 모델 출처(원문 L48) ─────────────────────────────────────────────────────

def test_모델은_A51_채택모델과_float_완전일치():
    m = rj("model.json")
    assert m["test_auc"] == C.A51_REF["test_auc"]
    assert m["importances"] == {f: C.A51_REF["importances"][f] for f in C.FEATURES}
    if os.environ.get("MISSION_STRICT") == "1":
        assert "grid" in m, "제출 산출물은 GridSearch 재현 포함(run_all.py, --no-grid 금지)"
    if "grid" in m:
        assert m["grid"]["best_params_match"] and m["grid"]["cv_best_auc_matches_a51"] and m["grid"]["best_estimator_proba_identical"]


# ── SHAP 정합성 ─────────────────────────────────────────────────────────────

def test_efficiency_와_기준값():
    x = rj("xai.json")
    assert x["efficiency"]["max_abs_err"] <= 1e-6
    # 클래스 1 기준값 ≈ train 양성률(트리 학습표본 가중 평균). 클래스 0(≈0.88)을 집으면 여기서 걸린다.
    assert abs(x["base_value"] - x["train_positive_rate"]) < 0.01


def test_사례는_정의를_만족하고_합이_예측과_같다():
    x = rj("xai.json")
    rej, app = x["cases"]["reject"], x["cases"]["approve"]
    assert rej["p_overdue"] >= C.REJECT_THRESHOLD and rej["decision"] == "거절"
    assert app["p_overdue"] <= C.APPROVE_MAX_P and app["decision"] == "승인"
    for c in list(x["cases"].values()) + list(x["cluster_representatives"].values()):
        assert abs(c["sum_check"]) < 1e-9
        assert abs(c["base_value"] + sum(d["shap"] for d in c["contributions"]) - c["p_overdue"]) < 1e-9


def test_사례_재현_독립계산():
    """reports 의 사례 p 를 저장된 피처값으로 모델을 다시 만들어 독립 재계산한다."""
    from src._common import clf_split
    from src.model import fit_mission23_model
    df = pd.read_csv(ROOT / "data" / "finance_data.csv")
    Xtr, Xte, ytr, yte = clf_split(df)
    pipe = fit_mission23_model(Xtr, ytr)
    x = rj("xai.json")
    for name, c in x["cases"].items():
        row = df.loc[[c["csv_row"]], C.FEATURES]
        assert row.iloc[0].to_dict() == c["features"]
        assert pipe.predict_proba(row)[0, 1] == pytest.approx(c["p_overdue"], abs=1e-12)
        assert c["csv_row"] in set(Xte.index), "사례는 test 고객이어야 한다(학습 고객 설명은 낙관적)"


def test_dependence_변수_선택_규칙():
    x = rj("xai.json")
    deps = list(x["dependence"])
    assert deps[:2] == x["global"]["shap_rank"][:2]
    assert deps[2] == C.BUSINESS_FEATURE and len(deps) == 3


def test_부호_전환점은_관측값_사이에_있다():
    """이산 피처는 '값 a 와 b 사이'(인접 관측값, 평균 SHAP 부호가 실제로 바뀜),
    연속 피처는 인접 두 구간의 경계 근처(두 구간 중심 사이)여야 한다 (studylog 09 T6)."""
    for f, d in rj("xai.json")["dependence"].items():
        tab = d["table"]
        for fl in d["sign_flips"]:
            if "between" in fl:
                vals = [r["value"] for r in tab]
                a, b = fl["between"]
                i = vals.index(a)
                assert vals[i + 1] == b, (f, fl)
                assert tab[i]["mean_shap"] < 0 < tab[i + 1]["mean_shap"] or tab[i]["mean_shap"] > 0 > tab[i + 1]["mean_shap"]
            else:
                (lo1, hi1), (lo2, hi2) = fl["bins"]
                assert (lo1 + hi1) / 2 <= fl["at"] <= (lo2 + hi2) / 2, (f, fl)


def test_리포트_숫자_전수대조():
    import subprocess
    r = subprocess.run([sys.executable, "scripts/cross_check_readme.py"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


# ── 보너스 1: 대시보드 백엔드가 리포트와 같은 답을 내는가 ─────────────────────

def test_대시보드_백엔드는_리포트와_같은_확률_군집_SHAP():
    from src.service import predict_explain
    x = rj("xai.json")
    for c in list(x["cases"].values()) + list(x["cluster_representatives"].values()):
        r = predict_explain(c["features"])
        assert r["p_overdue"] == pytest.approx(c["p_overdue"], abs=1e-12)
        assert r["cluster"] == c["cluster"], "가장 가까운 중심 = 학습 시 소속 군집이어야 한다"
        got = r["shap"]
        for d in c["contributions"]:
            assert got[d["feature"]] == pytest.approx(d["shap"], abs=1e-12)


def test_대시보드가_실제로_렌더링된다():
    """Streamlit AppTest 로 app.py 를 헤드리스 실행 — 예외 없이 지표 3개와 그림이 나오는가."""
    st_testing = pytest.importorskip("streamlit.testing.v1")
    at = st_testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    labels = [m.label for m in at.metric]
    assert labels == ["연체 확률", "판정", "가까운 페르소나"]
    # 입력을 거절 사례로 바꾸면 판정이 '거절'로 바뀌어야 한다(위젯 → 백엔드 연결 확인)
    x = rj("xai.json")["cases"]["reject"]["features"]
    at.slider[0].set_value(int(x["age"]))
    at.number_input[0].set_value(int(x["annual_income"]))
    at.slider[1].set_value(int(x["spending_score"]))
    at.slider[2].set_value(float(x["debt_ratio"]))
    at.slider[3].set_value(int(x["credit_card_count"]))
    at.slider[4].set_value(int(x["overdue_count_6m"]))
    at.run()
    assert not at.exception
    assert at.metric[1].value == "거절"
    assert at.metric[0].value == f"{rj('xai.json')['cases']['reject']['p_overdue']*100:.1f}%"


def test_라벨잡음_상한_유도가_데이터와_맞고_RF는_상한을_넘지_않는다():
    """src/ceiling.py 의 오라클 p* 유도를 데이터로 검산(잔차 sd≈30, 문턱 아래 y=1≈0.8, 위 0) — 유도가 틀리면 '상한' 서술 전체가 무너진다."""
    c = rj("label_ceiling.json")
    d = c["derivation_checks"]
    assert 28 < d["resid_std"] < 32 and abs(d["resid_mean"]) < 2
    assert abs(d["share_y1_below_T"] - 0.8) < 0.03 and d["share_y1_at_or_above_T"] == 0.0
    assert abs(d["oracle_mean_all"] - d["actual_rate_all"]) < 0.01
    assert c["auc"]["oracle"] >= c["auc"]["rf"] and c["auc"]["gap_boot_ci95"][0] > 0
    assert c["auc"]["rf"] == rj("model.json")["test_auc"]          # 같은 모델·같은 test 를 썼다
    # 사례 감사의 p* 는 같은 함수에서 나온다
    for rec in rj("xai.json")["cases"].values():
        assert 0 <= rec["post_hoc_audit"]["p_star_true_risk"] <= c["max_true_risk"]
