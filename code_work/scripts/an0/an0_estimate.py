from __future__ import annotations

import numpy as np
import pandas as pd

from an0_core import BootResult, summarize
from an0_metrics import CellCounts, boot_block, item_props, point_block, pool_models, pooled_ucr

METRIC_ORDER = ["acc", "lga", "ipu", "ucr", "accstar"]

METRIC_LABEL = {
    "acc": "ACC",
    "lga": "LGA",
    "ipu": "IPU Rate",
    "ucr": "UCR",
    "accstar": "ACC* (chance-corrected)",
}

METRIC_BOUNDS = {
    "acc": (0.0, 1.0),
    "lga": (0.0, 1.0),
    "ipu": (0.0, 1.0),
    "ucr": (0.0, 1.0),
    "accstar": (-1.0, 1.0),
}


def accstar_bounds(c: np.ndarray) -> tuple[float, float]:
    lower = float(np.mean(-c / (1.0 - c)))
    return (lower, 1.0)


def jackknife_metric(props: dict[str, np.ndarray], metric: str, m_idx: int) -> np.ndarray:
    n = props["acc"].shape[0]
    if metric == "ucr":
        ipu, acc = props["ipu"][:, m_idx], props["acc"][:, m_idx]
        num = (ipu.sum() - ipu) / (n - 1)
        den = (acc.sum() - acc) / (n - 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den > 0, num / den, np.nan)
    v = props[metric][:, m_idx]
    return (v.sum() - v) / (n - 1)


def jackknife_pooled(props: dict[str, np.ndarray], metric: str) -> np.ndarray:
    n = props["acc"].shape[0]
    if metric == "ucr":
        ipu = props["ipu"].mean(axis=1)
        acc = props["acc"].mean(axis=1)
        num = (ipu.sum() - ipu) / (n - 1)
        den = (acc.sum() - acc) / (n - 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den > 0, num / den, np.nan)
    v = props[metric].mean(axis=1)
    return (v.sum() - v) / (n - 1)


def estimate_rows(
    cc: CellCounts,
    weights: np.ndarray,
    frame_label: str,
    n_items_label: int | None = None,
    include_pooled: bool = True,
    label_status: str = "plan v1.1 (estimation)",
) -> pd.DataFrame:
    props = item_props(cc)
    point = point_block(props)
    boot = boot_block(props, weights)
    n_items = n_items_label or cc.n_items

    bounds = dict(METRIC_BOUNDS)
    bounds["accstar"] = accstar_bounds(cc.c)

    rows = []
    for m_idx, model in enumerate(cc.models):
        for metric in METRIC_ORDER:
            jk = jackknife_metric(props, metric, m_idx)
            res: BootResult = summarize(
                float(point[metric][m_idx]), boot[metric][:, m_idx],
                jackknife=jk, bounds=bounds[metric],
            )
            rows.append({
                "frame": frame_label,
                "n_items": n_items,
                "model": model,
                "metric": METRIC_LABEL[metric],
                "metric_key": metric,
                **res.as_row(),
                "label": label_status,
            })

    if include_pooled:
        for metric in METRIC_ORDER:
            if metric == "ucr":
                pt = float(pooled_ucr({k: v[None, :] for k, v in point.items()})[0])
                bt = pooled_ucr(boot)
            else:
                pt = float(point[metric].mean())
                bt = pool_models(boot[metric])
            jk_pooled = jackknife_pooled(props, metric)
            res = summarize(pt, bt, jackknife=jk_pooled, bounds=bounds[metric])
            rows.append({
                "frame": frame_label,
                "n_items": n_items,
                "model": "POOLED (model-equal-weight)",
                "metric": METRIC_LABEL[metric],
                "metric_key": metric,
                **res.as_row(),
                "label": label_status,
            })

    return pd.DataFrame(rows)


def indicator_rows(
    indicators: dict[str, np.ndarray],
    models: list[str],
    weights: np.ndarray,
    frame_label: str,
    n_items: int,
    suffix: str = "",
) -> pd.DataFrame:
    rows = []
    for name, mat in indicators.items():
        boot = (weights @ mat) / mat.shape[0]
        for m_idx, model in enumerate(models):
            v = mat[:, m_idx]
            jk = (v.sum() - v) / (len(v) - 1)
            res = summarize(float(v.mean()), boot[:, m_idx], jackknife=jk)
            rows.append({
                "frame": frame_label,
                "n_items": n_items,
                "model": model,
                "class": name + suffix,
                **res.as_row(),
            })
    return pd.DataFrame(rows)


def delta_row(
    point_a: float,
    point_b: float,
    boot_a: np.ndarray,
    boot_b: np.ndarray,
    *,
    label: str,
    metric: str,
    frame: str,
    n_items: int,
    unit: str,
    status: str,
) -> dict:
    delta_boot = boot_b - boot_a
    res = summarize(point_b - point_a, delta_boot, is_delta=True)
    return {
        "frame": frame,
        "n_items": n_items,
        "unit": unit,
        "metric": metric,
        "comparison": label,
        "point_a": point_a,
        "point_b": point_b,
        **res.as_row(),
        "status": status,
    }
