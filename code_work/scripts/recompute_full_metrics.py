#!/usr/bin/env python3
"""Recompute the released full-frame RQ1 and paired RQ3 metrics."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
PACKAGE_ROOT = SCRIPT_PATH.parents[2]
DEFAULT_LABELS = PACKAGE_ROOT / "data" / "response_labels_full.csv"
DEFAULT_EXPECTED = PACKAGE_ROOT / "statistics" / "analysis" / "full_metrics_expected.csv"
SEED_DEFAULT = 20_260_707
B_DEFAULT = 10_000

RQ1_FIELDS = (
    "analysis",
    "scope",
    "model",
    "metric",
    "n_items",
    "n_responses",
    "point",
    "ci_low",
    "ci_high",
    "resampling",
)
RQ3_FIELDS = (
    "analysis",
    "scope",
    "model",
    "metric",
    "n_items",
    "n_responses",
    "point_mcq",
    "point_true_false",
    "point",
    "ci_low",
    "ci_high",
    "resampling",
)
FIELDNAMES = tuple(dict.fromkeys((*RQ1_FIELDS, *RQ3_FIELDS)))


def parse_args() -> argparse.Namespace:
    """Parse data paths and deterministic bootstrap settings."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--expected", type=Path, default=DEFAULT_EXPECTED)
    parser.add_argument("--bootstrap", type=int, default=B_DEFAULT)
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)
    parser.add_argument("--write-expected", action="store_true")
    parser.add_argument("--check", action="store_true")
    return parser.parse_args()


def load_labels(path: Path) -> list[dict[str, str]]:
    """Load and validate the allowlisted frozen response projection."""

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("No response labels were found.")

    required = {
        "source_item_number",
        "response_format",
        "model",
        "run",
        "category",
        "ox_polarity",
        "valid",
        "basis_match_label",
        "is_correct_itt",
        "is_grounded_itt",
    }
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    keys: set[tuple[str, str, str, str]] = set()
    for row in rows:
        key = (
            row["source_item_number"],
            row["response_format"],
            row["model"],
            row["run"],
        )
        if key in keys:
            raise ValueError(f"Duplicate response key: {key}")
        keys.add(key)
        if row["response_format"] not in {"choice", "ox"}:
            raise ValueError(f"Unexpected response format: {row['response_format']}")
        if row["valid"] not in {"0", "1"}:
            raise ValueError("valid must be binary 0/1")
        if row["is_correct_itt"] not in {"0", "1"}:
            raise ValueError("is_correct_itt must be binary 0/1")
        if row["is_grounded_itt"] not in {"0", "1"}:
            raise ValueError("is_grounded_itt must be binary 0/1")
        if row["basis_match_label"] not in {"", "0", "1"}:
            raise ValueError("basis_match_label must be blank or binary")
        if row["valid"] == "0":
            if row["basis_match_label"] != "":
                raise ValueError("Invalid responses must preserve a blank raw basis label")
            if row["is_correct_itt"] != "0" or row["is_grounded_itt"] != "0":
                raise ValueError("Invalid responses must receive zero ITT credit")

    formats = defaultdict(int)
    for row in rows:
        formats[row["response_format"]] += 1
    if formats != {"choice": 33_480, "ox": 21_360}:
        raise ValueError(f"Unexpected response counts: {dict(formats)}")
    return rows


def bootstrap_weights(
    n_items: int,
    *,
    bootstrap: int,
    seed: int,
    strata: np.ndarray | None = None,
) -> np.ndarray:
    """Draw item-cluster bootstrap multiplicities with optional fixed strata."""

    rng = np.random.default_rng(seed)
    weights = np.zeros((bootstrap, n_items), dtype=np.int32)
    if strata is None:
        indexes = rng.integers(0, n_items, size=(bootstrap, n_items))
        np.add.at(
            weights,
            (np.repeat(np.arange(bootstrap), n_items), indexes.ravel()),
            1,
        )
        return weights

    strata = np.asarray(strata)
    for label in np.unique(strata):
        positions = np.flatnonzero(strata == label)
        size = len(positions)
        local = rng.integers(0, size, size=(bootstrap, size))
        global_indexes = positions[local]
        np.add.at(
            weights,
            (np.repeat(np.arange(bootstrap), size), global_indexes.ravel()),
            1,
        )
    return weights


def build_cells(
    rows: Iterable[dict[str, str]],
    response_format: str,
    *,
    item_filter: set[str] | None = None,
) -> tuple[list[str], list[str], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Collapse runs to item-by-model ACC, LGA, gap, and ACC-star arrays."""

    selected = [
        row
        for row in rows
        if row["response_format"] == response_format
        and (item_filter is None or row["source_item_number"] in item_filter)
    ]
    items = sorted({row["source_item_number"] for row in selected}, key=int)
    models = sorted({row["model"] for row in selected})
    grouped: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    categories: dict[str, str] = {}
    polarities: dict[str, str] = {}
    for row in selected:
        correct = int(row["is_correct_itt"])
        grounded = int(row["is_grounded_itt"])
        grouped[(row["source_item_number"], row["model"])].append(
            (correct, correct * grounded)
        )
        categories[row["source_item_number"]] = row["category"]
        polarities[row["source_item_number"]] = row["ox_polarity"]

    acc = np.zeros((len(items), len(models)), dtype=float)
    lga = np.zeros_like(acc)
    for item_index, item in enumerate(items):
        for model_index, model in enumerate(models):
            values = grouped.get((item, model), [])
            if len(values) != 10:
                raise ValueError(f"Expected ten runs: item={item}, model={model}")
            acc[item_index, model_index] = np.mean([value[0] for value in values])
            lga[item_index, model_index] = np.mean([value[1] for value in values])

    gap = acc - lga
    if response_format == "ox":
        chance = np.full(len(items), 0.5)
    else:
        chance_map = {
            "문장형_4지1답": 0.25,
            "문장형_4지2답": 1.0 / 6.0,
            "안전표지형_4지1답": 0.25,
            "사진형_5지2답": 0.1,
            "일러스트형_5지2답": 0.1,
        }
        unknown = sorted({categories[item] for item in items}.difference(chance_map))
        if unknown:
            raise ValueError(f"Unknown choice categories: {unknown}")
        chance = np.asarray([chance_map[categories[item]] for item in items])
    accstar = (acc - chance[:, None]) / (1.0 - chance[:, None])
    polarity = np.asarray([polarities[item] for item in items])
    return items, models, {"acc": acc, "lga": lga, "gap": gap, "accstar": accstar}, chance, polarity


def aggregate(block: dict[str, np.ndarray], weights: np.ndarray | None) -> dict[str, np.ndarray]:
    """Aggregate item arrays model-wise and derive ratio-of-means UCR."""

    if weights is None:
        result = {name: values.mean(axis=0) for name, values in block.items()}
    else:
        denominator = weights.sum(axis=1, keepdims=True)
        result = {
            name: (weights @ values) / denominator
            for name, values in block.items()
        }
    result["ucr"] = np.divide(
        result["gap"],
        result["acc"],
        out=np.full_like(result["gap"], np.nan),
        where=result["acc"] > 0,
    )
    return result


def pooled(block: dict[str, np.ndarray], metric: str) -> np.ndarray:
    """Pool models equally, retaining ratio-of-means for UCR."""

    if metric == "ucr":
        gap = block["gap"].mean(axis=-1)
        acc = block["acc"].mean(axis=-1)
        return np.divide(gap, acc, out=np.full_like(gap, np.nan), where=acc > 0)
    return block[metric].mean(axis=-1)


def balanced_accstar(
    values: np.ndarray,
    polarity: np.ndarray,
    weights: np.ndarray | None,
) -> np.ndarray:
    """Compute the 50:50 O/X-weighted chance-corrected accuracy."""

    parts: list[np.ndarray] = []
    for label in ("O", "X"):
        mask = polarity == label
        if not mask.any():
            raise ValueError(f"Missing OX stratum: {label}")
        if weights is None:
            parts.append(values[mask].mean(axis=0))
        else:
            selected = weights[:, mask]
            parts.append((selected @ values[mask]) / selected.sum(axis=1, keepdims=True))
    return 0.5 * parts[0] + 0.5 * parts[1]


def interval(values: np.ndarray) -> tuple[float, float]:
    """Return the percentile 95% interval used by the paper."""

    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def six(value: float) -> str:
    """Format released values to six decimal places."""

    return f"{value:.6f}"


def compute_rq1(
    rows: list[dict[str, str]], bootstrap: int, seed: int
) -> list[dict[str, str]]:
    """Compute full 558-item RQ1 estimates and shared bootstrap intervals."""

    items, models, block, _, _ = build_cells(rows, "choice")
    if len(items) != 558 or len(models) != 6:
        raise ValueError("RQ1 requires 558 items and six models")
    weights = bootstrap_weights(len(items), bootstrap=bootstrap, seed=seed)
    point = aggregate(block, None)
    draws = aggregate(block, weights)
    output: list[dict[str, str]] = []
    for model_index, model in enumerate(models):
        for metric in ("acc", "lga", "gap", "ucr"):
            low, high = interval(draws[metric][:, model_index])
            output.append(
                {
                    "analysis": "RQ1_full_choice",
                    "scope": "model",
                    "model": model,
                    "metric": metric,
                    "n_items": "558",
                    "n_responses": "5580",
                    "point": six(float(point[metric][model_index])),
                    "ci_low": six(low),
                    "ci_high": six(high),
                    "resampling": "shared item-cluster bootstrap",
                }
            )
    for metric in ("acc", "lga", "gap", "ucr"):
        point_value = float(pooled(point, metric))
        draw_values = pooled(draws, metric)
        low, high = interval(draw_values)
        output.append(
            {
                "analysis": "RQ1_full_choice",
                "scope": "model_equal_pooled",
                "model": "MODEL_EQUAL_POOLED",
                "metric": metric,
                "n_items": "558",
                "n_responses": "33480",
                "point": six(point_value),
                "ci_low": six(low),
                "ci_high": six(high),
                "resampling": "shared item-cluster bootstrap",
            }
        )
    return output


def compute_rq3(
    rows: list[dict[str, str]], bootstrap: int, seed: int
) -> list[dict[str, str]]:
    """Compute paired 356-item RQ3 estimates with the registered resampling maps."""

    ox_items = {
        row["source_item_number"] for row in rows if row["response_format"] == "ox"
    }
    choice_items, models, choice, _, polarity_choice = build_cells(
        rows, "choice", item_filter=ox_items
    )
    ox_order, ox_models, ox, _, polarity = build_cells(rows, "ox")
    if choice_items != ox_order or models != ox_models or len(ox_order) != 356:
        raise ValueError("RQ3 choice and OX cells are not aligned")
    if set(polarity) != {"O", "X"} or np.sum(polarity == "O") != 178:
        raise ValueError("RQ3 requires the locked 178/178 OX polarity split")
    if any(value for value in polarity_choice):
        raise ValueError("Choice rows must not carry OX polarity")

    weights = bootstrap_weights(356, bootstrap=bootstrap, seed=seed)
    stratified = bootstrap_weights(
        356, bootstrap=bootstrap, seed=seed, strata=polarity
    )
    choice_point = aggregate(choice, None)
    ox_point = aggregate(ox, None)
    choice_draw = aggregate(choice, weights)
    ox_draw = aggregate(ox, weights)

    output: list[dict[str, str]] = []
    for metric in ("lga", "gap", "ucr"):
        mcq = float(pooled(choice_point, metric))
        true_false = float(pooled(ox_point, metric))
        delta = true_false - mcq
        draws = pooled(ox_draw, metric) - pooled(choice_draw, metric)
        low, high = interval(draws)
        output.append(
            {
                "analysis": "RQ3_paired",
                "scope": "model_equal_pooled",
                "model": "MODEL_EQUAL_POOLED",
                "metric": f"delta_{metric}_true_false_minus_mcq",
                "n_items": "356",
                "n_responses": "42720",
                "point_mcq": six(mcq),
                "point_true_false": six(true_false),
                "point": six(delta),
                "ci_low": six(low),
                "ci_high": six(high),
                "resampling": "shared paired item-cluster bootstrap",
            }
        )

    mcq_accstar = balanced_accstar(choice["accstar"], polarity, None).mean()
    tf_accstar = balanced_accstar(ox["accstar"], polarity, None).mean()
    mcq_boot = balanced_accstar(choice["accstar"], polarity, stratified).mean(axis=1)
    tf_boot = balanced_accstar(ox["accstar"], polarity, stratified).mean(axis=1)
    low, high = interval(tf_boot - mcq_boot)
    output.append(
        {
            "analysis": "RQ3_paired",
            "scope": "model_equal_pooled",
            "model": "MODEL_EQUAL_POOLED",
            "metric": "delta_accstar_true_false_minus_mcq",
            "n_items": "356",
            "n_responses": "42720",
            "point_mcq": six(float(mcq_accstar)),
            "point_true_false": six(float(tf_accstar)),
            "point": six(float(tf_accstar - mcq_accstar)),
            "ci_low": six(low),
            "ci_high": six(high),
            "resampling": "shared polarity-stratified item-cluster bootstrap",
        }
    )
    return output


def compute_rows(
    labels: list[dict[str, str]], bootstrap: int, seed: int
) -> list[dict[str, str]]:
    """Compute every released full-frame reproducibility row."""

    return [*compute_rq1(labels, bootstrap, seed), *compute_rq3(labels, bootstrap, seed)]


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    """Write deterministic expected output with a stable field order."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_expected(path: Path, actual: list[dict[str, str]]) -> None:
    """Fail if recomputation differs from the released expected table."""

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        expected = list(csv.DictReader(handle))
    normalized_actual = [
        {field: row.get(field, "") for field in FIELDNAMES}
        for row in actual
    ]
    if expected != normalized_actual:
        raise AssertionError("Recomputed full metrics differ from the expected CSV")


def print_summary(rows: list[dict[str, str]]) -> None:
    """Print the pooled headline rows for reviewer convenience."""

    for row in rows:
        if row["scope"] != "model_equal_pooled":
            continue
        if row["analysis"] == "RQ1_full_choice":
            print(f"RQ1 {row['metric']}: {row['point']} [{row['ci_low']}, {row['ci_high']}]")
        else:
            print(
                f"RQ3 {row['metric']}: {row['point']} "
                f"[{row['ci_low']}, {row['ci_high']}]"
            )


def main() -> int:
    """Run deterministic full-frame recomputation and optional verification."""

    args = parse_args()
    if args.bootstrap <= 0:
        raise ValueError("--bootstrap must be positive")
    labels = load_labels(args.labels)
    rows = compute_rows(labels, args.bootstrap, args.seed)
    if args.write_expected:
        write_csv(args.expected, rows)
    if args.check:
        check_expected(args.expected, rows)
        print(f"PASS: {args.expected.name} matches deterministic recomputation.")
    print_summary(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
