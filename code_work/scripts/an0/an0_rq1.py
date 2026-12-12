from __future__ import annotations

import numpy as np
import pandas as pd

from an0_config import FRAME_MAIN, LABEL_EXPLORATORY, LABEL_PLAN
from an0_core import B_DEFAULT, SEED_DEFAULT, bootstrap_weights
from an0_estimate import estimate_rows, indicator_rows
from an0_metrics import (
    CATEGORY_GROUP,
    CHANCE_BASELINE,
    VISUAL_CATEGORIES,
    build_cells,
    per_item_ucr_summary,
    tripartite_indicators,
)


def chance_baseline_table(df: pd.DataFrame) -> pd.DataFrame:
    counts = (
        df.drop_duplicates(["number", "format"])
        .groupby("category")["number"].size().rename("n_items_observed")
    )
    rows = []
    for cat, c in CHANCE_BASELINE.items():
        rows.append({
            "subformat": cat,
            "n_items_observed": int(counts.get(cat, 0)),
            "chance_baseline_c": c,
            "c_expression": {
                0.25: "1/4", 0.10: "1/C(5,2)", 0.50: "1/2",
            }.get(c, "1/C(4,2)"),
            "frame": "choice 558 + ox 356",
            "label": LABEL_PLAN,
        })
    return pd.DataFrame(rows)


def rq1_tables(df: pd.DataFrame, models: list[str], items_558: np.ndarray) -> dict[str, pd.DataFrame]:
    cc = build_cells(df, "choice", item_ids=items_558, models=models)
    w = bootstrap_weights(cc.n_items, b=B_DEFAULT, seed=SEED_DEFAULT)

    main = estimate_rows(cc, w, FRAME_MAIN, label_status=LABEL_PLAN)

    per_model = main[main["model"] != "POOLED (model-equal-weight)"]
    rng = (
        per_model.groupby("metric")["point"]
        .agg(min_across_models="min", max_across_models="max", median_across_models="median")
        .reset_index()
    )
    rng["range_statement"] = rng.apply(
        lambda r: f"{r['metric']} ranged {r['min_across_models']:.3f}–{r['max_across_models']:.3f} across {len(models)} models",
        axis=1,
    )
    rng["frame"] = FRAME_MAIN
    rng["label"] = LABEL_PLAN

    strict = indicator_rows(tripartite_indicators(cc), cc.models, w, FRAME_MAIN, cc.n_items, suffix="_10of10")
    relaxed = indicator_rows(
        tripartite_indicators(cc, threshold=8), cc.models, w, FRAME_MAIN, cc.n_items, suffix="_ge8of10"
    )
    strict["definition"] = "strict 10/10 (plan §4 본안 · consistent-IPU)"
    relaxed["definition"] = "relaxed ≥8/10 (plan §4 기술 병기만)"
    tri = pd.concat([strict, relaxed], ignore_index=True)

    ucr_dist = per_item_ucr_summary(cc)
    ucr_dist["frame"] = FRAME_MAIN
    ucr_dist["note"] = "분모 0(10회 전부 오답) 문항은 기술통계에서 제외 — 주 지표 ratio-of-means는 영향 없음"

    return {"rq1_main": main, "rq1_range": rng, "rq1_tripartite": tri, "rq1_ucr_item_dist": ucr_dist}


def category_breakdown(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    ch = df[df["format"] == "choice"].copy()
    ch["cat_group"] = ch["category"].map(CATEGORY_GROUP)

    frames = []
    for group, sub in ch.groupby("cat_group"):
        items = np.array(sorted(sub["number"].unique()))
        cc = build_cells(df, "choice", item_ids=items, models=models)
        w = bootstrap_weights(cc.n_items, b=B_DEFAULT, seed=SEED_DEFAULT)
        t = estimate_rows(cc, w, f"category = {group}", label_status=LABEL_PLAN)
        t.insert(0, "category_group", group)
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def rq2_parallel(rq1_main: pd.DataFrame) -> pd.DataFrame:
    sub = rq1_main[
        rq1_main["metric_key"].isin(["ipu", "ucr"])
        & (rq1_main["model"] != "POOLED (model-equal-weight)")
    ].copy()

    verdicts = (
        sub.groupby("metric_key")["ci_lo"]
        .agg(min_ci_lo="min")
        .assign(all_models_ci_lo_gt_0=lambda d: d["min_ci_lo"] > 0)
        .reset_index()
    )
    out = sub.merge(verdicts, on="metric_key", how="left")
    out["inference_mode"] = "estimation only — no pairwise tests, no ranking claims (plan §8)"
    return out


def pure_ipu_overlap(df: pd.DataFrame, models: list[str], items_558: np.ndarray) -> dict[str, pd.DataFrame]:
    cc = build_cells(df, "choice", item_ids=items_558, models=models)
    pure = tripartite_indicators(cc)["pure_ipu"].astype(bool)  # (I, M)

    k = pure.sum(axis=1)
    dist = (
        pd.Series(k).value_counts().sort_index()
        .rename_axis("n_models_pure_ipu").reset_index(name="n_items")
    )
    dist["share_of_558"] = dist["n_items"] / cc.n_items
    dist["frame"] = FRAME_MAIN
    dist["label"] = LABEL_EXPLORATORY

    rows = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            a, b = pure[:, i], pure[:, j]
            inter, union = int((a & b).sum()), int((a | b).sum())
            rows.append({
                "model_a": models[i], "model_b": models[j],
                "n_pure_ipu_a": int(a.sum()), "n_pure_ipu_b": int(b.sum()),
                "n_intersection": inter, "n_union": union,
                "jaccard": inter / union if union else np.nan,
                "frame": FRAME_MAIN, "label": LABEL_EXPLORATORY,
            })
    return {"rq2_pureipu_kdist": dist, "rq2_pureipu_jaccard": pd.DataFrame(rows)}


def visual_tables(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    ch = df[df["format"] == "choice"]

    units: dict[str, list[str]] = {c: [c] for c in VISUAL_CATEGORIES}
    units["사진_일러 (합본)"] = ["사진형_5지2답", "일러스트형_5지2답"]

    frames = []
    for label, cats in units.items():
        items = np.array(sorted(ch.loc[ch["category"].isin(cats), "number"].unique()))
        cc = build_cells(df, "choice", item_ids=items, models=models)
        w = bootstrap_weights(cc.n_items, b=B_DEFAULT, seed=SEED_DEFAULT)
        t = estimate_rows(cc, w, f"visual = {label} (n={cc.n_items})", label_status=LABEL_PLAN)
        t.insert(0, "visual_unit", label)
        t["chance_c"] = CHANCE_BASELINE[cats[0]]
        frames.append(t)

    out = pd.concat(frames, ignore_index=True)
    out["interpretation_lock"] = (
        "OBSERVATIONAL ONLY — no causal format-effect claim (format and content are fully confounded, plan §9). "
        "일러스트형 n=15는 CI가 넓다는 점을 함께 서술할 것."
    )
    return out
