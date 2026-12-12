# -*- coding: utf-8 -*-
import hashlib
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
RB = ROOT / "results" / "rob1"


def load_frozen() -> tuple[pd.DataFrame, pd.DataFrame]:
    corpus = pd.read_csv(RB / "act_corpus.csv", encoding="utf-8-sig")
    man = pd.read_csv(RB / "rob1_manifest.csv", encoding="utf-8-sig")
    assert len(man) == 233, f"manifest 233 기대, {len(man)}"
    assert len(corpus) == 192, f"코퍼스 192개조 기대, {len(corpus)}"
    return corpus, man


def fmt_block(corpus: pd.DataFrame, keys: list[str]) -> str:
    sel = corpus[corpus["art_key"].isin(keys)]
    return "\n\n".join("도로교통법 " + t for t in sel["text"])


def build_chapter_arm(corpus: pd.DataFrame, man: pd.DataFrame) -> pd.DataFrame:
    ch_of = dict(zip(corpus["art_key"], corpus["chapter"]))
    rows = []
    for _, r in man.sort_values("number").iterrows():
        gks = r["gold_keys"].split(" | ")
        chapters = {ch_of[k] for k in gks}
        keys = corpus[corpus["chapter"].isin(chapters)]["art_key"].tolist()
        block = fmt_block(corpus, keys)
        rows.append({"number": r["number"], "gold_keys": r["gold_keys"],
                     "chapters": " | ".join(sorted(chapters)),
                     "n_articles": len(keys), "oracle_block": block})
    return pd.DataFrame(rows)


def build_full_arm(corpus: pd.DataFrame, man: pd.DataFrame) -> pd.DataFrame:
    block = fmt_block(corpus, corpus["art_key"].tolist())
    rows = [{"number": r["number"], "gold_keys": r["gold_keys"],
             "n_articles": len(corpus), "oracle_block": block}
            for _, r in man.sort_values("number").iterrows()]
    return pd.DataFrame(rows)


def verify(corpus: pd.DataFrame, df: pd.DataFrame, name: str) -> None:
    assert len(df) == 233, f"{name}: 233행 기대, {len(df)}"
    text_of = dict(zip(corpus["art_key"], corpus["text"]))
    for _, r in df.iterrows():
        for k in r["gold_keys"].split(" | "):
            assert text_of[k] in r["oracle_block"], f"{name}: 문항 {r['number']} gold {k} 블록 미포함"
    if name == "armF":
        assert df["oracle_block"].nunique() == 1, "armF: 전 문항 동일 블록이어야 함"


def main():
    corpus, man = load_frozen()

    arm_c = build_chapter_arm(corpus, man)
    arm_f = build_full_arm(corpus, man)
    verify(corpus, arm_c, "armC")
    verify(corpus, arm_f, "armF")

    arm_c.to_csv(RB / "rob1_oracle_chapter.csv", index=False, encoding="utf-8-sig")
    arm_f.to_csv(RB / "rob1_oracle_full.csv", index=False, encoding="utf-8-sig")

    lc = arm_c["oracle_block"].str.len()
    lf = int(arm_f["oracle_block"].str.len().iloc[0])
    stats = (f"armC 블록 문자수: mean {lc.mean():,.0f} / median {lc.median():,.0f} / "
             f"max {lc.max():,} · 조 수 mean {arm_c['n_articles'].mean():.1f} / max {arm_c['n_articles'].max()}"
             f" · 복수 장 문항 {int((arm_c['chapters'].str.contains(' | ', regex=False)).sum())}건")

    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]  # noqa: E731
    meta = [
        f"generated: {date.today().isoformat()}  (확장 arm — 결정론적: 법전 순서 제시·seed 불요)",
        "derived_from: act_corpus.csv·rob1_manifest.csv (동결 산출물 재사용·재파싱 없음)",
        "armC: gold 조 소속 장(복수 gold=합집합) 전 조문 · 법전 순서",
        "armF: 본칙 192개조 전문(전 문항 동일 블록) · 법전 순서",
        stats,
        f"armF 블록 문자수: {lf:,}",
        f"sha(chapter): {sha(RB / 'rob1_oracle_chapter.csv')}",
        f"sha(full): {sha(RB / 'rob1_oracle_full.csv')}",
    ]
    (RB / "rob1_ext_META.txt").write_text("\n".join(meta), encoding="utf-8")
    print("\n".join(meta))


if __name__ == "__main__":
    main()
