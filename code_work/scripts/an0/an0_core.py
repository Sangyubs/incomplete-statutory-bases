from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

B_DEFAULT = 10_000
SEED_DEFAULT = 20260707
ALPHA_DEFAULT = 0.05
BCA_BOUNDARY_TOL = 0.02


def bootstrap_weights(
    n_items: int,
    b: int = B_DEFAULT,
    seed: int = SEED_DEFAULT,
    strata: np.ndarray | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)

    if strata is None:
        idx = rng.integers(0, n_items, size=(b, n_items))
        weights = np.zeros((b, n_items), dtype=np.int32)
        np.add.at(weights, (np.repeat(np.arange(b), n_items), idx.ravel()), 1)
        return weights

    strata = np.asarray(strata)
    weights = np.zeros((b, n_items), dtype=np.int32)
    for lab in np.unique(strata):
        pos = np.flatnonzero(strata == lab)
        k = len(pos)
        local = rng.integers(0, k, size=(b, k))
        glob = pos[local]
        np.add.at(weights, (np.repeat(np.arange(b), k), glob.ravel()), 1)
    return weights


def weighted_item_means(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    n_items = values.shape[0]
    return (weights @ values) / n_items


@dataclass
class BootResult:
    point: float
    lo: float
    hi: float
    p_value: float | None = None
    method: str = "percentile"
    bca_lo: float | None = None
    bca_hi: float | None = None
    bca_triggered: bool = False
    n_boot: int = B_DEFAULT
    note: str = ""
    boot_dist: np.ndarray | None = field(default=None, repr=False)

    def as_row(self) -> dict:
        return {
            "point": self.point,
            "ci_lo": self.lo,
            "ci_hi": self.hi,
            "p_value": self.p_value,
            "ci_method": self.method,
            "bca_lo": self.bca_lo,
            "bca_hi": self.bca_hi,
            "bca_triggered": self.bca_triggered,
            "n_boot": self.n_boot,
            "note": self.note,
        }


def percentile_ci(boot: np.ndarray, alpha: float = ALPHA_DEFAULT) -> tuple[float, float]:
    finite = boot[np.isfinite(boot)]
    if finite.size == 0:
        return (np.nan, np.nan)
    return (
        float(np.quantile(finite, alpha / 2)),
        float(np.quantile(finite, 1 - alpha / 2)),
    )


def bootstrap_p_two_sided(boot: np.ndarray) -> float:
    finite = boot[np.isfinite(boot)]
    n = finite.size
    if n == 0:
        return np.nan
    p_le = (np.sum(finite <= 0) + 1) / (n + 1)
    p_ge = (np.sum(finite >= 0) + 1) / (n + 1)
    return float(min(1.0, 2 * min(p_le, p_ge)))


BOUNDS_PROPORTION = (0.0, 1.0)
BOUNDS_DIFFERENCE = (-1.0, 1.0)


def needs_bca(
    point: float,
    lo: float,
    hi: float,
    tol: float = BCA_BOUNDARY_TOL,
    bounds: tuple[float, float] = BOUNDS_PROPORTION,
) -> bool:
    lo_b, hi_b = bounds
    vals = [v for v in (point, lo, hi) if np.isfinite(v)]
    return any(min(abs(v - lo_b), abs(v - hi_b)) <= tol for v in vals)


def bca_ci(
    boot: np.ndarray,
    point: float,
    jackknife: np.ndarray,
    alpha: float = ALPHA_DEFAULT,
) -> tuple[float, float]:
    from scipy.stats import norm

    finite = boot[np.isfinite(boot)]
    if finite.size == 0 or not np.isfinite(point):
        return (np.nan, np.nan)

    prop = np.mean(finite < point)
    prop = min(max(prop, 1e-6), 1 - 1e-6)
    z0 = norm.ppf(prop)

    jk = jackknife[np.isfinite(jackknife)]
    if jk.size < 2:
        return percentile_ci(boot, alpha)
    jk_mean = jk.mean()
    num = np.sum((jk_mean - jk) ** 3)
    den = 6.0 * (np.sum((jk_mean - jk) ** 2) ** 1.5)
    a = 0.0 if den == 0 else num / den

    z_lo, z_hi = norm.ppf(alpha / 2), norm.ppf(1 - alpha / 2)
    a1 = norm.cdf(z0 + (z0 + z_lo) / (1 - a * (z0 + z_lo)))
    a2 = norm.cdf(z0 + (z0 + z_hi) / (1 - a * (z0 + z_hi)))
    a1, a2 = float(np.clip(a1, 0, 1)), float(np.clip(a2, 0, 1))
    return (float(np.quantile(finite, a1)), float(np.quantile(finite, a2)))


def summarize(
    point: float,
    boot: np.ndarray,
    *,
    is_delta: bool = False,
    jackknife: np.ndarray | None = None,
    alpha: float = ALPHA_DEFAULT,
    note: str = "",
    bounds: tuple[float, float] | None = None,
) -> BootResult:
    lo, hi = percentile_ci(boot, alpha)
    if bounds is None:
        bounds = BOUNDS_DIFFERENCE if is_delta else BOUNDS_PROPORTION

    res = BootResult(
        point=point, lo=lo, hi=hi, n_boot=int(boot.size), note=note,
        p_value=bootstrap_p_two_sided(boot) if is_delta else None,
        boot_dist=boot,
    )
    if needs_bca(point, lo, hi, bounds=bounds):
        res.bca_triggered = True
        if jackknife is not None:
            res.bca_lo, res.bca_hi = bca_ci(boot, point, jackknife, alpha)
        else:
            res.note = (res.note + " | BCa trigger 발동(jackknife 미제공)").strip(" |")
    return res


def holm_step_down(p_values: Sequence[float], alpha: float = ALPHA_DEFAULT) -> list[dict]:
    m = len(p_values)
    order = np.argsort(np.asarray(p_values, dtype=float))
    out: list[dict | None] = [None] * m

    stopped = False
    running_max = 0.0
    for rank, idx in enumerate(order):
        p = float(p_values[idx])
        threshold = alpha / (m - rank)
        if stopped or not np.isfinite(p) or p > threshold:
            stopped = True
            rejected = False
        else:
            rejected = True
        adj = min(1.0, (m - rank) * p) if np.isfinite(p) else np.nan
        if np.isfinite(adj):
            running_max = max(running_max, adj)
        out[idx] = {
            "p_raw": p,
            "holm_rank": rank + 1,
            "holm_threshold": threshold,
            "p_holm_adj": running_max if np.isfinite(adj) else np.nan,
            "rejected_at_05": rejected,
        }
    return [o for o in out if o is not None]


def jackknife_estimates(values: np.ndarray, stat_fn: Callable[[np.ndarray], float]) -> np.ndarray:
    n = values.shape[0]
    total = values.sum(axis=0)
    out = np.empty(n, dtype=float)
    for i in range(n):
        means = (total - values[i]) / (n - 1)
        out[i] = stat_fn(means)
    return out


def sensitivity_verdict(
    main_point: float,
    main_lo: float,
    main_hi: float,
    sens_point: float,
    sens_lo: float,
    sens_hi: float,
) -> dict:
    same_direction = np.sign(main_point) == np.sign(sens_point)
    excludes_zero = np.isfinite(sens_lo) and np.isfinite(sens_hi) and (sens_lo > 0 or sens_hi < 0)

    if not same_direction:
        verdict = "QUALIFIED (방향 역전)"
    elif not excludes_zero:
        verdict = "QUALIFIED (CI가 0을 포함)"
    else:
        verdict = "supportive"

    return {
        "main_point": main_point,
        "main_ci": f"[{main_lo:.4f}, {main_hi:.4f}]",
        "sens_point": sens_point,
        "sens_ci": f"[{sens_lo:.4f}, {sens_hi:.4f}]",
        "direction_agrees": bool(same_direction),
        "sens_ci_excludes_zero": bool(excludes_zero),
        "verdict": verdict,
    }
