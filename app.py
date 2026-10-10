"""보너스 1 — 고객 정보를 넣으면 연체확률·판정·페르소나·SHAP 근거를 보여주는 대시보드.

    pip install -r requirements.txt   # streamlit 포함
    streamlit run app.py

로직은 src/service.py(테스트 대상)에 있고, 이 파일은 화면만 그린다.
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import shap  # noqa: E402
import streamlit as st  # noqa: E402

import config as C  # noqa: E402
from src.service import backbone, predict_explain  # noqa: E402

st.set_page_config(page_title="A5-2 대출 심사 설명 대시보드", layout="wide")
st.title("왜 이 판정인가? — 연체확률 + SHAP 근거")
st.caption("모델: A5-1(Mission 23) 채택 RandomForest 재현 · 설명: TreeExplainer · 판정: P(연체) ≥ 0.5 → 거절")


@st.cache_resource(show_spinner="모델·군집 준비 중(최초 1회)…")
def _warm():
    return backbone()


_warm()
with st.sidebar:
    st.header("고객 정보")
    age = st.slider("나이", 20, 69, 45)
    income = st.number_input("연소득(만원)", 1500, 15000, 5000, step=100)
    spend = st.slider("소비점수", 1, 99, 50)
    debt = st.slider("부채비율", 0.0, 1.0, 0.5, step=0.01)
    cards = st.slider("보유 카드 수", 1, 9, 5)
    od = st.slider("최근 6개월 연체횟수", 0, 6, 0)

cust = {"age": age, "annual_income": income, "spending_score": spend, "debt_ratio": debt,
        "credit_card_count": cards, "overdue_count_6m": od}
r = predict_explain(cust)

c1, c2, c3 = st.columns(3)
c1.metric("연체 확률", f"{r['p_overdue']*100:.1f}%")
c2.metric("판정", r["decision"])
c3.metric("가까운 페르소나", f"C{r['cluster']} {r['persona']}")

fig = plt.figure()
shap.plots.waterfall(shap.Explanation(values=np.array([r["shap"][f] for f in C.FEATURES]), base_values=r["base_value"],
                                      data=np.array([cust[f] for f in C.FEATURES], float), feature_names=C.FEATURES),
                     show=False)
st.pyplot(plt.gcf(), clear_figure=True)

top = sorted(r["shap"].items(), key=lambda kv: -abs(kv[1]))[:3]
st.subheader("영업 담당자용 한 줄 설명")
st.write(" · ".join(f"**{C.FEATURE_KO[f]}={cust[f]}** 이(가) 연체확률을 {'올렸다' if v > 0 else '낮췄다'}({v*100:+.1f}%p)"
                    for f, v in top))
st.caption(f"평균 고객의 연체확률 {r['base_value']*100:.1f}% 에서 출발해 각 항목의 기여를 더하면 {r['p_overdue']*100:.1f}% 가 된다"
           f"(합 검산 오차 {abs(r['sum_check']):.1e}). 학습 범위 밖 입력(예: 연소득 12,058만원 초과, 연체 4회 초과)은 "
           "트리 모델이 가장 가까운 학습값처럼 취급하므로 해석에 주의.")
