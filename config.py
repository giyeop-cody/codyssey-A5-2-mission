"""A5-2 전역 상수 — 재현성의 단일 출처.

src/·scripts/·app.py 는 여기서만 읽는다(tests/test_repo_shape.py::test_시드_상수 가 리터럴 시드를 검사).
"""
from __future__ import annotations

SEED = 42

FEATURES = [
    "age",
    "annual_income",
    "spending_score",
    "debt_ratio",
    "credit_card_count",
    "overdue_count_6m",
]
TARGETS = ["credit_score", "is_overdue"]   # 원문 L94: 군집화 입력에서 제외
TARGET_CLF = "is_overdue"

FEATURE_KO = {
    "age": "나이",
    "annual_income": "연소득(만원)",
    "spending_score": "소비점수",
    "debt_ratio": "부채비율",
    "credit_card_count": "카드 수",
    "overdue_count_6m": "6개월 연체횟수",
}

# ── 군집화 ──────────────────────────────────────────────────────────────────
K_RANGE = list(range(2, 9))      # 표·그림 대상
ELBOW_RANGE = list(range(1, 11)) # kneedle 은 곡선 양 끝이 필요 → 1~10
N_INIT = 50                      # n_init=10 은 국소해로 '불안정'처럼 보였다(studylog 09 T2)
STABILITY_SEEDS = list(range(10))
SIL_BOOT = 20                    # 실루엣 부트스트랩 반복(표본 3,000)
SIL_BOOT_N = 3000
SIL_SAMPLE_SCALING = 4000         # 스케일링 비교표(무스케일 거리 계산이 무거워 표본)

# K 선택 규칙(사전 고정 — studylog 08 §2). 결과를 보고 바꾸지 않는다.
RULE_SINGLE_FEATURE_ARI = 0.95   # R1: 이 이상이면 '단일 변수 규칙'과 같은 분할 → 후보 제외
RULE_STABILITY_MIN_ARI = 0.80    # R2: 시드 10개 최적해 대비 ARI 최저값 하한

# ── 분류 모델: A5-1(= 원문 'Mission 23') 채택 모델을 그대로 재현 ─────────────
TEST_SIZE = 0.2
RF_PARAMS = {"n_estimators": 200, "max_depth": 6, "min_samples_leaf": 5}  # A5-1 GridSearch(프로토콜 B) best
RF_PARAM_GRID = {"n_estimators": [100, 200], "max_depth": [None, 6, 12], "min_samples_leaf": [1, 5]}

# A5-1 이 reports 에 남긴 값(codyssey-A5-1-mission@1fe556e reports/ensemble.json, data_facts.json).
# 재현 검사는 '같은 숫자'가 아니라 **float 완전 일치**로 한다.
A51_REF = {
    "commit": "1fe556e",
    "data_gen_sha256": "12a54b54c21c523734af8a2dc1f5041217c199503185059d1da2db5387b9dc8a",
    "csv_sha256": "4ddf83dd154ee23bb2374a2bbc1aa56d537ef7ad5114c2f162078756542fe1a2",
    "cv_best_auc": 0.9477842076512063,
    "test_auc": 0.9417589962121213,
    "importances": {
        "annual_income": 0.5114346022680887,
        "overdue_count_6m": 0.2526441706682394,
        "debt_ratio": 0.17113599128431084,
        "spending_score": 0.02787008396215035,
        "age": 0.023179655235183515,
        "credit_card_count": 0.013735496582027072,
    },
}

# ── 생성기 상수(data_gen.py 에서 읽은 값 — 분석 전용 src/ceiling.py 만 사용) ──────
GEN_NOISE_SD = 30.0      # credit_score 잡음 N(0, 30)
GEN_KEEP_BELOW = 0.8     # 문턱 아래 고객 중 y=1 로 남는 비율(rand > 0.2)

# ── 판정 정의(원문 L65~67) ──────────────────────────────────────────────────
REJECT_THRESHOLD = 0.5   # 원문 L66 '확률이5 이상' — 깨진 숫자, 0.5 로 해석(studylog 08 A1)
APPROVE_MAX_P = 0.05     # 승인 사례 = '정상 확률이 높은' 고객: p(연체) ≤ 0.05 (정상확률 ≥95%)

# ── Dependence plot 변수 ────────────────────────────────────────────────────
# 상위 2개는 mean|SHAP| 실측 순위에서 코드가 고른다(xai.py). 비즈니스 변수는 사람이 고정한다:
BUSINESS_FEATURE = "debt_ratio"  # DSR(총부채원리금상환비율) 규제와 직접 연결되는 변수

# ── 페르소나 이름(사람이 붙인다) + 그 이름이 주장하는 것 ─────────────────────
# 이름은 군집 통계를 **본 뒤에** 붙였다. 대신 각 이름의 주장(claims)을 clusters.json 의 z-프로파일로
# tests/test_personas.py 가 검사한다 → 데이터가 바뀌어 주장이 깨지면 테스트가 붉어진다.
# 규칙: |z| ≥ 0.5 인 차이만 이름에 쓴다. annual_income 은 모든 군집에서 |z| < 0.3 → 이름에 쓰지 않는다.
# 군집 번호는 cluster.relabel_by_risk(사후 실제 연체율 오름차순)로 고정된다.
PERSONAS = {
    0: {"en": "Low-debt stable", "ko": "저부채 안정형", "claims": [("debt_ratio", "<", -0.5)]},
    1: {"en": "Young high-debt", "ko": "청년 고부채형", "claims": [("age", "<", -0.5), ("debt_ratio", ">", 0.5)]},
    2: {"en": "Senior high-debt", "ko": "장년 고부채형", "claims": [("age", ">", 0.5), ("debt_ratio", ">", 0.5)]},
    3: {"en": "Repeat delinquent", "ko": "다회 연체형", "claims": [("overdue_count_6m", ">", 1.0)]},
}
PERSONA_MIN_ABS_Z = 0.5
