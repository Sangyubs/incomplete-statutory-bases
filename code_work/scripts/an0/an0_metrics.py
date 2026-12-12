from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from an0_core import weighted_item_means

CHANCE_BASELINE = {
    "문장형_4지1답": 0.25,
    "문장형_4지2답": 1.0 / 6.0,
    "안전표지형_4지1답": 0.25,
    "사진형_5지2답": 0.10,
    "일러스트형_5지2답": 0.10,
    "ox": 0.50,                     # O/X = 1/2
}

CATEGORY_GROUP = {
    "문장형_4지1답": "문장형",
    "문장형_4지2답": "문장형",
    "안전표지형_4지1답": "안전표지",
    "사진형_5지2답": "사진_일러",
    "일러스트형_5지2답": "사진_일러",
}

VISUAL_CATEGORIES = ["안전표지형_4지1답", "사진형_5지2답", "일러스트형_5지2답"]

INVALID_FLAG_THRESHOLD = 0.05


def load_graded(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")

    grounded = df["is_grounded"].fillna(0).astype(int)
    df["lga"] = (df["is_correct"].astype(int) * grounded).astype(int)
    df["ipu"] = (df["is_correct"].astype(int) * (1 - grounded)).astype(int)
    df["valid_int"] = df["valid"].astype(int)
    return df


def chance_by_item(df: pd.DataFrame, fmt: str) -> pd.Series:
    sub = df[df["format"] == fmt].drop_duplicates("number").set_index("number")
    return sub["category"].map(CHANCE_BASELINE)


@dataclass
class CellCounts:
    item_ids: np.ndarray
    models: list[str]
    categories: np.ndarray   # (n_items,)
    c: np.ndarray            # (n_items,) chance baseline
    n_runs: np.ndarray
    n_valid: np.ndarray
    n_correct: np.ndarray
    n_lga: np.ndarray
    n_ipu: np.ndarray

    @property
    def n_items(self) -> int:
        return len(self.item_ids)


def build_cells(
    df: pd.DataFrame,
    fmt: str,
    item_ids: np.ndarray | None = None,
    models: list[str] | None = None,
) -> CellCounts:
    sub = df[df["format"] == fmt]
    if item_ids is not None:
        sub = sub[sub["number"].isin(item_ids)]

    models = models or sorted(sub["model"].unique())
    items = np.array(sorted(sub["number"].unique())) if item_ids is None else np.asarray(item_ids)

    def pivot(col: str) -> np.ndarray:
        p = sub.pivot_table(index="number", columns="model", values=col, aggfunc="sum", fill_value=0)
        return p.reindex(index=items, columns=models, fill_value=0).to_numpy(dtype=float)

    n_runs = pivot("valid_int") * 0
    counts = sub.pivot_table(index="number", columns="model", values="rep", aggfunc="count", fill_value=0)
    n_runs = counts.reindex(index=items, columns=models, fill_value=0).to_numpy(dtype=float)

    meta = sub.drop_duplicates("number").set_index("number").reindex(items)
    categories = meta["category"].to_numpy()
    c = meta["category"].map(CHANCE_BASELINE).to_numpy(dtype=float)

    return CellCounts(
        item_ids=items,
        models=list(models),
        categories=categories,
        c=c,
        n_runs=n_runs,
        n_valid=pivot("valid_int"),
        n_correct=pivot("is_correct"),
        n_lga=pivot("lga"),
        n_ipu=pivot("ipu"),
    )


def item_props(cc: CellCounts) -> dict[str, np.ndarray]:
    acc = cc.n_correct / cc.n_runs
    lga = cc.n_lga / cc.n_runs
    ipu = cc.n_ipu / cc.n_runs
    accstar = (acc - cc.c[:, None]) / (1 - cc.c[:, None])
    return {"acc": acc, "lga": lga, "ipu": ipu, "accstar": accstar}


def boot_block(props: dict[str, np.ndarray], weights: np.ndarray) -> dict[str, np.ndarray]:
    keys = list(props.keys())
    n_models = props[keys[0]].shape[1]

    stacked = np.concatenate([props[k] for k in keys], axis=1)
    means = weighted_item_means(stacked, weights)  # (B, K*M)

    out: dict[str, np.ndarray] = {}
    for i, k in enumerate(keys):
        out[k] = means[:, i * n_models: (i + 1) * n_models]

    if "ipu" in out and "acc" in out:
        with np.errstate(divide="ignore", invalid="ignore"):
            out["ucr"] = np.where(out["acc"] > 0, out["ipu"] / out["acc"], np.nan)
    return out


def point_block(props: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {k: v.mean(axis=0) for k, v in props.items()}
    with np.errstate(divide="ignore", invalid="ignore"):
        out["ucr"] = np.where(out["acc"] > 0, out["ipu"] / out["acc"], np.nan)
    return out


def pool_models(arr: np.ndarray) -> np.ndarray:
    return arr.mean(axis=-1)


def pooled_ucr(block: dict[str, np.ndarray]) -> np.ndarray:
    acc = pool_models(block["acc"])
    ipu = pool_models(block["ipu"])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(acc > 0, ipu / acc, np.nan)


def stratum_masked(values: np.ndarray, strata: np.ndarray, label) -> np.ndarray:
    mask = (strata == label).astype(float)[:, None]
    return values * mask


def balanced_accstar(
    accstar: np.ndarray,
    strata: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    n_items = accstar.shape[0]
    parts = []
    for label in ("O", "X"):
        n_stratum = int(np.sum(strata == label))
        masked = stratum_masked(accstar, strata, label)
        if weights is None:
            parts.append(masked.sum(axis=0) / n_stratum)
        else:
            parts.append(weighted_item_means(masked, weights) * n_items / n_stratum)
    return 0.5 * parts[0] + 0.5 * parts[1]


def tripartite_indicators(cc: CellCounts, threshold: int | None = None) -> dict[str, np.ndarray]:
    if threshold is None:
        pure_ipu = (cc.n_ipu == cc.n_runs)
        never_correct = (cc.n_correct == 0)
    else:
        pure_ipu = (cc.n_ipu >= threshold)
        never_correct = (cc.n_runs - cc.n_correct >= threshold)

    mixed = ~(pure_ipu | never_correct)
    return {
        "pure_ipu": pure_ipu.astype(float),
        "never_correct": never_correct.astype(float),
        "mixed": mixed.astype(float),
    }


def per_item_ucr_summary(cc: CellCounts) -> pd.DataFrame:
    rows = []
    for m_idx, model in enumerate(cc.models):
        acc_n = cc.n_correct[:, m_idx]
        ipu_n = cc.n_ipu[:, m_idx]
        defined = acc_n > 0
        ucr_i = np.where(defined, ipu_n / np.where(acc_n == 0, 1, acc_n), np.nan)
        vals = ucr_i[defined]
        rows.append({
            "model": model,
            "n_items_total": cc.n_items,
            "n_items_defined": int(defined.sum()),
            "n_items_undefined_acc0": int((~defined).sum()),
            "ucr_item_median": float(np.median(vals)) if vals.size else np.nan,
            "ucr_item_mean": float(np.mean(vals)) if vals.size else np.nan,
            "share_ucr_eq_1": float(np.mean(vals == 1.0)) if vals.size else np.nan,
            "share_ucr_eq_0": float(np.mean(vals == 0.0)) if vals.size else np.nan,
        })
    return pd.DataFrame(rows)


def invalid_rate_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["model", "format"]).agg(
        n_runs=("valid_int", "size"),
        n_invalid=("valid_int", lambda s: int((s == 0).sum())),
    ).reset_index()
    g["invalid_rate"] = g["n_invalid"] / g["n_runs"]
    g["flagged_gt_5pct"] = g["invalid_rate"] > INVALID_FLAG_THRESHOLD
    return g


def invalid_rate_by_category(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["model", "category"]).agg(
        n_runs=("valid_int", "size"),
        n_invalid=("valid_int", lambda s: int((s == 0).sum())),
    ).reset_index()
    g["invalid_rate"] = g["n_invalid"] / g["n_runs"]
    return g


def valid_only_props(cc: CellCounts) -> dict[str, np.ndarray]:
    return {
        "num_correct": cc.n_correct.copy(),
        "num_lga": cc.n_lga.copy(),
        "num_ipu": cc.n_ipu.copy(),
        "den_valid": cc.n_valid.copy(),
    }


def build_cells_valid_only(df: pd.DataFrame, fmt: str, item_ids=None, models=None) -> CellCounts:
    return build_cells(df[df["valid"]], fmt, item_ids=item_ids, models=models)


def reliability_table(df: pd.DataFrame, invalid_as_value: bool = True) -> pd.DataFrame:
    work = df.copy()
    if invalid_as_value:
        work["answer_token"] = np.where(work["valid"], work["parsed_answer"].astype(str), "INVALID")
    else:
        work = work[work["valid"]].copy()
        work["answer_token"] = work["parsed_answer"].astype(str)

    g = work.groupby(["number", "model", "format"])["answer_token"]
    out = g.agg(
        modal_count=lambda s: int(s.value_counts().iloc[0]) if len(s) else 0,
        n_denom="size",
    ).reset_index()
    out["modal_agreement"] = np.where(out["n_denom"] > 0, out["modal_count"] / out["n_denom"], np.nan)
    out["fully_consistent"] = out["modal_count"] == out["n_denom"]
    return out
