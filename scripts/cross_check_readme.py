"""README 의 숫자 ↔ reports/*.json 전수 대조.

1) README 본문(코드블록·연결표 제외)에서 소수(0.1375, 34.6 …)와 천단위 정수(3,349 …)를 전부 뽑는다.
2) reports/*.json 의 모든 수치와 config 상수로 '허용 표기' 집합을 만든다(소수 0~4자리, ×100 퍼센트, 천단위 쉼표).
3) README 의 숫자가 집합에 없으면 실패 — '손으로 쓴 숫자'를 잡는다.
4) 핵심 주장 몇 개는 위치까지 확인한다(값이 우연히 다른 곳에 있어도 통과하는 것을 막기 위해).

한계(정직하게): 소수 1자리 숫자는 우연 일치 가능성이 있다. 그래서 핵심 주장(4)을 따로 둔다.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ALLOW = {"3.13", "1.6.1", "0.52.0", "1.30"}   # 환경 버전 표기(측정값 아님)


def walk(o, out):
    if isinstance(o, bool):
        return
    if isinstance(o, (int, float)):
        out.append(float(o))
    elif isinstance(o, dict):
        for k, v in o.items():
            walk(v, out)
            try:
                out.append(float(k))
            except ValueError:
                pass
    elif isinstance(o, (list, tuple)):
        for v in o:
            walk(v, out)


def forms(v: float) -> set[str]:
    s = {repr(abs(v))}
    for x in (v, v * 100):
        for n in range(0, 5):
            t = f"{abs(x):.{n}f}"
            s.add(t)
            s.add(f"{abs(x):,.{n}f}".replace(",", ""))
    return s


def main() -> int:
    import config as C

    nums = []
    for p in (ROOT / "reports").glob("*.json"):
        walk(json.loads(p.read_text(encoding="utf-8")), nums)
    walk({k: getattr(C, k) for k in dir(C) if k.isupper()}, nums)
    # 사례 간 차이·합처럼 README 가 '계산해서' 말하는 값은 여기서 계산해 출처를 명시한다
    x = json.loads((ROOT / "reports" / "xai.json").read_text(encoding="utf-8"))
    rej = x["cases"]["reject"]
    derived = {
        "기준값 %": x["base_value"] * 100,
        "FN 잡음 크기": x["cases"]["false_negative"]["post_hoc_audit"]["credit_score_actual"]
        - x["cases"]["false_negative"]["post_hoc_audit"]["score_without_noise"],
        "거절 p %": rej["p_overdue"] * 100,
    }
    nums += list(derived.values())
    pool = set()
    for v in nums:
        pool |= forms(v)

    t = (ROOT / "README.md").read_text(encoding="utf-8")
    t = re.sub(r"<!-- codyssey-links:start -->.*?<!-- codyssey-links:end -->", "", t, flags=re.S)
    t = re.sub(r"```.*?```", "", t, flags=re.S)
    t = re.sub(r"\(figures/[^)]*\)|\(reports/[^)]*\)|`[^`]*\.(png|html|json|csv|py)`", "", t)
    t = re.sub(r"csv \d+ 행|csv \d+행", "", t)
    toks = re.findall(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+)(?![\w.])", t)
    bad = []
    for tok in toks:
        if tok in ALLOW:
            continue
        norm = tok.replace(",", "")
        if norm not in pool:
            bad.append(tok)

    # 핵심 주장(위치 포함)
    k = json.loads((ROOT / "reports" / "k_selection.json").read_text(encoding="utf-8"))
    cl = json.loads((ROOT / "reports" / "clusters.json").read_text(encoding="utf-8"))
    full = (ROOT / "README.md").read_text(encoding="utf-8")
    claims = {
        "선택 k": f"| **{k['choice']['chosen_k']}** |" in full,
        "실루엣 1위 값": f"**{k['choice']['silhouette_best']:.4f}**" in full,
        "EVR 2D": f"{cl['pca']['evr_2d_sum']*100:.1f}%" in full,
        "거절 사례 p": f"P(연체) = {rej['p_overdue']:.4f}" in full,
        "승인 사례 p": f"P(연체) = {x['cases']['approve']['p_overdue']:.4f}" in full,
        "상위3 비중": f"{x['global']['top3_share']*100:.1f}%" in full,
        "효율성 오차": f"{x['efficiency']['max_abs_err']:.2e}" in full,
        "거절 풀": f"{x['case_selection']['pool_sizes']['reject']}명" in full,
    }
    for c in range(cl["k"]):
        claims[f"C{c} 실제 연체율"] = f"{cl['profile'][str(c)]['actual_overdue_rate']*100:.1f}%" in full
        claims[f"C{c} 인원"] = f"{cl['profile'][str(c)]['n']:,}" in full

    print(f"README 숫자 {len(toks)}개 중 reports 에 없는 것 {len(bad)}개")
    for b in bad:
        print("  ✗", b)
    for name, ok in claims.items():
        print(("  ✓ " if ok else "  ✗ ") + name)
    return 0 if not bad and all(claims.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
