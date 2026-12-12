# -*- coding: utf-8 -*-

import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "results" / "expm_main" / "raw"
QB_PATH = ROOT / "data" / "questionbank.xlsx"
OUT_DIR = ROOT / "results" / "expm_main"

CITE_RE = re.compile(r"제\s*\d+\s*조(?:\s*의\s*\d+)?|별표\s*\d+")


def count_citations(text) -> int:
    if not isinstance(text, str) or not text.strip():
        return 0
    return len(CITE_RE.findall(text))


def gold_count(row) -> int:
    n = 0
    for i in (1, 2, 3):
        v = row.get(f"lawanswer_{i}")
        if isinstance(v, str) and v.strip() and v.strip() != "0":
            n += 1
    return n


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    qb = pd.read_excel(QB_PATH)
    qb["n_gold"] = qb.apply(gold_count, axis=1)
    gold_n = dict(zip(qb["number"].astype(str), qb["n_gold"]))

    files = sorted(RAW_DIR.glob("*_responses_sorted.csv"))
    if not files:
        sys.exit(f"응답 파일 없음: {RAW_DIR}")

    rows = []
    for f in files:
        df = pd.read_csv(f, usecols=["number", "format", "rep", "category",
                                     "parsed_legal_basis", "valid", "model"])
        df["n_cite"] = df["parsed_legal_basis"].map(count_citations)
        df["n_gold"] = df["number"].astype(str).map(gold_n)
        rows.append(df)
    all_df = pd.concat(rows, ignore_index=True)

    valid = all_df[all_df["valid"].astype(str).str.lower() == "true"]

    lines = [
        "# 근거 채점 규칙의 과다인용 노출도 (EXP-M §4.2 보조)", "",
        "> 생성: `expm_citation_multiplicity_check.py` · gold 채점 결과 비의존", "",
        f"응답 총 {len(all_df):,}행 · 유효 {len(valid):,}행 "
        f"({len(valid) / len(all_df):.1%}) · 모델 {valid['model'].nunique()}종", "",
        "채점 규칙 = `pred ⊇ gold`(모델 답변이 gold 근거를 전부 포함하면 일치). "
        "따라서 모델이 조문을 많이 나열할수록 통과가 쉬워진다. "
        "아래는 그 편향에 대한 노출 상한 실측이다.", "",
        "## 1. 모델별 응답당 인용 개수 분포 (유효 응답)", "",
        "| model | n | 평균 인용수 | 0개 | 1개 | 2개 | 3개+ |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, g in valid.groupby("model"):
        c = Counter(g["n_cite"])
        tot = len(g)
        lines.append(
            f"| {m} | {tot:,} | {g['n_cite'].mean():.2f} | "
            f"{c[0] / tot:.1%} | {c[1] / tot:.1%} | {c[2] / tot:.1%} | "
            f"{sum(v for k, v in c.items() if k >= 3) / tot:.1%} |")

    single = valid[valid["n_gold"] == 1]
    multi = valid[valid["n_gold"] >= 2]
    lines += [
        "", "## 2. 과다인용 노출도 (gold가 단일 조문인 문항)", "",
        "gold가 1개인데 모델이 2개 이상을 나열하면, 정답 조문이 그 안에 "
        "우연히 섞이기만 해도 통과한다.", "",
        "| model | gold단일 유효응답 | 인용 2개+ 비율 |",
        "|---|---|---|",
    ]
    for m, g in single.groupby("model"):
        lines.append(f"| {m} | {len(g):,} | **{(g['n_cite'] >= 2).mean():.1%}** |")

    lines += [
        "", f"전체: gold 단일 문항 유효응답 {len(single):,}행 중 "
        f"인용 2개 이상 = **{(single['n_cite'] >= 2).mean():.1%}**", "",
        "## 3. gold 복수 문항에서의 반대 방향 편향", "",
        f"gold가 2개 이상인 문항 유효응답 {len(multi):,}행 · "
        f"모델 인용 평균 {multi['n_cite'].mean():.2f}개 · "
        f"gold 개수만큼 이상 나열한 비율 "
        f"{(multi['n_cite'] >= multi['n_gold']).mean():.1%}", "",
        "> gold가 복수인데 모델이 하나만 대면 규칙상 불일치 → 이쪽은 UCR을 "
        "**키우는** 방향. 두 편향의 순효과는 gold lock 후 채점에서 확인한다.", "",
        "## 4. 집필 시 서술 방침", "",
        "- §4.2에 채점 규칙(pred ⊇ gold)과 그 **편향 방향**을 명시한다.",
        "- 과다인용 비율이 낮으면(대략 <5%) '노출은 있으나 실질 영향 미미'로 "
        "1문장 처리 + 부록 표.",
        "- 높으면 감도분석 필수: ① 첫 인용만 채점 ② 인용 수 상한 1개로 절단 후 "
        "재채점 — 둘 다 gold lock 후 저비용으로 가능.",
    ]

    valid.groupby(["model", "n_cite"]).size().reset_index(name="n").to_csv(
        OUT_DIR / "citation_multiplicity.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "citation_multiplicity.md").write_text(
        "\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("\nsaved:", OUT_DIR / "citation_multiplicity.md")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
