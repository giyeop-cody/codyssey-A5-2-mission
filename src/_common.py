"""공통 유틸 — 데이터 적재(원본 그대로), 해시, 분할, 기록."""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "finance_data.csv"
REPORTS = ROOT / "reports"
FIGURES = ROOT / "figures"


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def ensure_data() -> pd.DataFrame:
    """data/finance_data.csv 가 없으면 원문 생성기(data_gen.py)를 data/ 에서 실행한다.

    전처리·컬럼 추가는 여기서 하지 않는다(원문 L93~95 데이터 사용 정책). 읽기만 한다.
    """
    from scripts.restore_original_input import restore
    restore()
    return pd.read_csv(DATA_CSV)


def clf_split(df: pd.DataFrame):
    """A5-1 과 동일한 분류 분할(8:2 stratified, rs=SEED). 인덱스를 보존한다."""
    from sklearn.model_selection import train_test_split

    from config import FEATURES, SEED, TARGET_CLF, TEST_SIZE

    return train_test_split(df[FEATURES], df[TARGET_CLF], test_size=TEST_SIZE,
                            random_state=SEED, stratify=df[TARGET_CLF])


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def write_json(name: str, obj) -> pathlib.Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    p = REPORTS / name
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_default) + "\n", encoding="utf-8")
    return p


def read_json(name: str):
    p = REPORTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def setup_matplotlib():
    """한글 폰트가 있으면 쓰고, 없으면 영문 라벨로도 읽히게 둔다(그림 라벨은 영문 위주)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["savefig.dpi"] = 110
    plt.rcParams["svg.hashsalt"] = "a5-2"
    return plt


PALETTE = ["#2a9d8f", "#e9c46a", "#f4a261", "#e63946", "#6a4c93", "#457b9d", "#8d99ae", "#bc6c25"]
CLUSTER_LABELS_CSV = REPORTS / "cluster_labels.csv"


def persona_name(c: int) -> str:
    """그림 범례용 'C0 High-income stable' 표기(config.PERSONAS 단일 출처)."""
    from config import PERSONAS

    p = PERSONAS.get(int(c))
    return f"C{c} {p['en']}" if p else f"C{c}"
