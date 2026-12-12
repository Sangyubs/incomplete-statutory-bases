# -*- coding: utf-8 -*-
import hashlib
import random
import re
import sys
from datetime import date
from pathlib import Path

import fitz
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
ACT_PDF = ROOT / "etc" / "도로교통법(법률)(제21246호)(20260701).pdf"
BANK = ROOT / "results" / "expm_prep" / "questionbank_gold_post_audit_v1.xlsx"
OUT = ROOT / "results" / "rob1"
SEED = 20260728
LAW_COLS = ["lawanswer_1", "lawanswer_2", "lawanswer_3"]

ART_RE = re.compile(r"^제(\d+)조(?:의(\d+))?\(([^)]{1,50})\)")
CH_RE = re.compile(r"^제(\d+)장\s*(.*)")
ADDENDA_RE = re.compile(r"^\s*부\s*칙")
FUTURE_RE = re.compile(r"^\[시행일\s*:")


def art_key(num: str, ui: str | None) -> str:
    return f"{num}조의{ui}" if ui else f"{num}조"


def parse_act() -> pd.DataFrame:
    doc = fitz.open(ACT_PDF)
    lines = []
    for i in range(doc.page_count):
        for ln in doc[i].get_text().splitlines():
            if "법제처" in ln and "국가법령정보센터" in ln:
                continue
            lines.append(ln.rstrip())

    arts, cur, chapter = [], None, ""
    for ln in lines:
        if ADDENDA_RE.match(ln) and cur is not None:
            break
        if FUTURE_RE.match(ln.strip()):
            cur = None
            continue
        mch = CH_RE.match(ln.strip())
        if mch:
            chapter = f"제{mch.group(1)}장 {mch.group(2).strip()}"
            continue
        m = ART_RE.match(ln.strip())
        if m:
            if cur:
                arts.append(cur)
            cur = {"art_key": art_key(m.group(1), m.group(2)), "num": int(m.group(1)),
                   "sub": int(m.group(2) or 0), "chapter": chapter,
                   "title": m.group(3), "text": [ln.strip()]}
        elif cur:
            cur["text"].append(ln)
    if cur:
        arts.append(cur)

    df = pd.DataFrame(arts)
    df["text"] = df["text"].map(lambda ls: "\n".join(ls).strip())
    dup = df[df.duplicated("art_key", keep=False)]
    assert dup.empty, f"본칙 중복 조 감지: {sorted(dup['art_key'].unique())}"
    assert len(df) >= 150, f"조문 수 비정상: {len(df)} (도로교통법 본칙 기대 ≥150)"
    return df


def act_only_items() -> pd.DataFrame:
    qb = pd.read_excel(BANK)
    main = qb[qb["cls_2"] != "동영상형"].copy()

    def cites(r):
        return [str(r[c]).strip() for c in LAW_COLS
                if isinstance(r[c], str) and str(r[c]).strip() not in ("", "0", "nan")]

    def is_act(c):
        return ("시행령" not in c) and ("규칙" not in c) and ("별표" not in c)

    main["gold_cites"] = main.apply(cites, axis=1)
    sel = main[main["gold_cites"].map(lambda cs: all(is_act(c) for c in cs))].copy()
    return sel


def cite_to_art_key(c: str) -> str:
    s = c.replace(" ", "")
    m = re.search(r"제(\d+)조(?:의(\d+))?", s)
    assert m, f"조문 패턴 미검출: {c}"
    return art_key(m.group(1), m.group(2))


def pick_distractors(corpus: pd.DataFrame, gold_keys: list[str]) -> list[str]:
    primary = corpus[corpus["art_key"] == gold_keys[0]].iloc[0]
    pool = corpus[(corpus["chapter"] == primary["chapter"])
                  & (~corpus["art_key"].isin(gold_keys))].copy()
    pool["dist"] = (pool["num"] - primary["num"]).abs() * 100 + (pool["sub"] - primary["sub"]).abs()
    pool = pool.sort_values(["dist", "num", "sub"])
    return pool["art_key"].head(3).tolist()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    corpus = parse_act()
    corpus.to_csv(OUT / "act_corpus.csv", index=False, encoding="utf-8-sig")
    print(f"[1] Act 코퍼스: {len(corpus)}개 조 · {corpus['chapter'].nunique()}개 장")

    items = act_only_items()
    assert len(items) == 233, f"법률만-gold 문항 233 기대, {len(items)}"
    have = set(corpus["art_key"])
    missing = []
    items["gold_keys"] = items["gold_cites"].map(lambda cs: [cite_to_art_key(c) for c in cs])
    for _, r in items.iterrows():
        for k in r["gold_keys"]:
            if k not in have:
                missing.append((r["number"], k))
    assert not missing, f"코퍼스 미존재 gold 조문: {missing[:10]}"
    uniq = sorted({k for ks in items["gold_keys"] for k in ks})
    print(f"[2] 매핑 게이트 통과: 233문항 · 고유 조 {len(uniq)}개 전수 코퍼스 존재")

    man = items[["number", "cls_2", "category"]].copy()
    man["gold_cites"] = items["gold_cites"].map(lambda cs: " | ".join(cs))
    man["gold_keys"] = items["gold_keys"].map(lambda ks: " | ".join(ks))
    man = man.sort_values("number")
    man.to_csv(OUT / "rob1_manifest.csv", index=False, encoding="utf-8-sig")

    fewer, rows = [], []
    text_of = dict(zip(corpus["art_key"], corpus["text"]))
    for _, r in man.sort_values("number").iterrows():
        gks = r["gold_keys"].split(" | ")
        ds = pick_distractors(corpus, gks)
        if len(ds) < 2:
            fewer.append(r["number"])
            continue
        provisions = gks + ds
        rng.shuffle(provisions)
        block = "\n\n".join("도로교통법 " + text_of[k] for k in provisions)
        rows.append({"number": r["number"], "gold_keys": " | ".join(gks),
                     "distractor_keys": " | ".join(ds), "n_distractors": len(ds),
                     "oracle_block": block})
    assert not fewer, f"distractor <2 문항(제외 필요): {fewer}"
    oracle = pd.DataFrame(rows)
    oracle.to_csv(OUT / "rob1_oracle.csv", index=False, encoding="utf-8-sig")
    n2 = int((oracle["n_distractors"] == 2).sum())
    print(f"[4·5] oracle 블록 {len(oracle)}건 (distractor 2개 fallback {n2}건) · seed {SEED}")

    # META
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]  # noqa: E731
    meta = [
        f"generated: {date.today().isoformat()}  seed: {SEED}",
        f"act_pdf: {ACT_PDF.name} (sha256:{sha(ACT_PDF)})",
        f"bank: {BANK.name} (sha256:{sha(BANK)})",
        f"corpus: {len(corpus)} articles / {corpus['chapter'].nunique()} chapters (본칙만·부칙 절단)",
        f"manifest: 233 items (법률만-gold — 실행 전 동결) · 고유 조 {len(uniq)}",
        f"oracle: gold 전 조 + 같은 장 최근접 distractor 3(fallback 2: {n2}건) · 제시 순서 seed 무작위",
        "distractor 규칙: 1번 gold 조와 같은 장 · 번호 거리 최근접 · gold 전체 제외 · 동률=낮은 번호",
        f"sha(manifest): {sha(OUT / 'rob1_manifest.csv')}",
        f"sha(oracle): {sha(OUT / 'rob1_oracle.csv')}",
    ]
    (OUT / "rob1_META.txt").write_text("\n".join(meta), encoding="utf-8")
    print(f"[META] {OUT / 'rob1_META.txt'}")


if __name__ == "__main__":
    main()
