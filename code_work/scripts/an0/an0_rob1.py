from __future__ import annotations

import numpy as np
import pandas as pd

from an0_config import FRAME_ROB1, LABEL_ROB1, ROB1_ARM_DESC, ROB1_ARMS
from an0_core import B_DEFAULT, SEED_DEFAULT, bootstrap_weights, summarize
from an0_metrics import boot_block, build_cells, item_props, load_graded, point_block

REPORTED_776 = {
    ("gemini_flash_lite", "arm1"): {"acc": 0.841, "lga": 0.627, "ucr": 0.255, "lga_ci": (0.562, 0.687)},
    ("gemini_flash_lite", "arm2"): {"acc": 0.940, "lga": 0.910, "ucr": 0.032, "lga_ci": (0.871, 0.944)},
    ("gemini_flash_lite", "armC"): {"acc": 0.931, "lga": 0.876, "ucr": 0.060, "lga_ci": (0.833, 0.914)},
    ("gemini_flash_lite", "armF"): {"acc": 0.940, "lga": 0.884, "ucr": 0.059, "lga_ci": (0.841, 0.923)},
    ("qwen_235b", "arm1"): {"acc": 0.671, "lga": 0.096, "ucr": 0.857, "lga_ci": (0.064, 0.130)},
    ("qwen_235b", "arm2"): {"acc": 0.880, "lga": 0.828, "ucr": 0.058, "lga_ci": (0.783, 0.873)},
    ("qwen_235b", "armC"): {"acc": 0.853, "lga": 0.768, "ucr": 0.099, "lga_ci": (0.715, 0.818)},
    ("qwen_235b", "armF"): {"acc": 0.843, "lga": 0.713, "ucr": 0.155, "lga_ci": (0.658, 0.765)},
}

REPRO_TOL = 0.0015

DELTA_COMPARISONS = [("arm1", "arm2"), ("arm2", "armC"), ("arm2", "armF"), ("armC", "armF")]


def _load_arms() -> dict[str, pd.DataFrame]:
    return {arm: load_graded(str(path)) for arm, path in ROB1_ARMS.items()}


def _common_frame(arms: dict[str, pd.DataFrame]) -> tuple[np.ndarray, list[str]]:
    item_sets = [set(d["number"].unique()) for d in arms.values()]
    items = np.array(sorted(set.intersection(*item_sets)))
    models = sorted(set.intersection(*[set(d["model"].unique()) for d in arms.values()]))
    return items, models


def arm_levels(arms: dict[str, pd.DataFrame], items: np.ndarray, models: list[str], w: np.ndarray):
    rows, checks = [], []
    for arm, d in arms.items():
        cc = build_cells(d, "choice", item_ids=items, models=models)
        props = item_props(cc)
        pt, bt = point_block(props), boot_block(props, w)

        for m_idx, model in enumerate(models):
            for key, label in [("acc", "ACC"), ("lga", "LGA"), ("ipu", "IPU Rate"), ("ucr", "UCR")]:
                res = summarize(float(pt[key][m_idx]), bt[key][:, m_idx])
                rows.append({
                    "frame": FRAME_ROB1, "n_items": cc.n_items,
                    "arm": arm, "arm_desc": ROB1_ARM_DESC[arm],
                    "model": model, "metric": label, "metric_key": key,
                    **res.as_row(), "label": LABEL_ROB1,
                })

            ref = REPORTED_776.get((model, arm))
            if ref:
                for key in ("acc", "lga", "ucr"):
                    got = float(pt[key][m_idx])
                    checks.append({
                        "arm": arm, "model": model, "metric": key,
                        "reported_in_ROB1_7.6": ref[key], "recomputed_AN0": round(got, 4),
                        "abs_diff": round(abs(got - ref[key]), 4),
                        "match_within_tol": abs(got - ref[key]) <= REPRO_TOL,
                    })
                lo, hi = ref["lga_ci"]
                res_lga = summarize(float(pt["lga"][m_idx]), bt["lga"][:, m_idx])
                checks.append({
                    "arm": arm, "model": model, "metric": "lga_CI_lo",
                    "reported_in_ROB1_7.6": lo, "recomputed_AN0": round(res_lga.lo, 4),
                    "abs_diff": round(abs(res_lga.lo - lo), 4),
                    "match_within_tol": abs(res_lga.lo - lo) <= 0.006,
                })
                checks.append({
                    "arm": arm, "model": model, "metric": "lga_CI_hi",
                    "reported_in_ROB1_7.6": hi, "recomputed_AN0": round(res_lga.hi, 4),
                    "abs_diff": round(abs(res_lga.hi - hi), 4),
                    "match_within_tol": abs(res_lga.hi - hi) <= 0.006,
                })

    check_df = pd.DataFrame(checks)
    check_df["note"] = (
        "점추정치 허용오차 ±0.0015(보고치 소수 3자리 반올림) / CI 허용오차 ±0.006"
        "(원 산출이 커밋되지 않은 임시 스크립트라 재표본 난수 경로가 동일하다고 보장할 수 없음)"
    )
    return pd.DataFrame(rows), check_df


def arm_deltas(arms: dict[str, pd.DataFrame], items: np.ndarray, models: list[str], w: np.ndarray) -> pd.DataFrame:
    blocks = {}
    for arm, d in arms.items():
        cc = build_cells(d, "choice", item_ids=items, models=models)
        props = item_props(cc)
        blocks[arm] = (point_block(props), boot_block(props, w))

    rows = []
    for a, b in DELTA_COMPARISONS:
        (pt_a, bt_a), (pt_b, bt_b) = blocks[a], blocks[b]
        for m_idx, model in enumerate(models):
            for key, label in [("acc", "ΔACC"), ("lga", "ΔLGA"), ("ucr", "ΔUCR")]:
                res = summarize(
                    float(pt_b[key][m_idx] - pt_a[key][m_idx]),
                    bt_b[key][:, m_idx] - bt_a[key][:, m_idx],
                    is_delta=True,
                )
                rows.append({
                    "frame": FRAME_ROB1, "n_items": len(items),
                    "comparison": f"{b} − {a}", "model": model,
                    "metric": label, "metric_key": key,
                    "point_from": float(pt_a[key][m_idx]), "point_to": float(pt_b[key][m_idx]),
                    **res.as_row(),
                    "ci_excludes_zero": bool(res.lo > 0 or res.hi < 0),
                    "label": LABEL_ROB1,
                })
    return pd.DataFrame(rows)


def citation_adherence(arms: dict[str, pd.DataFrame], items: np.ndarray, models: list[str]) -> pd.DataFrame:
    rows = []
    for arm, d in arms.items():
        sub = d[d["number"].isin(items)]
        for model in models:
            s = sub[sub["model"] == model]
            valid = s[s["valid"]]
            rows.append({
                "frame": FRAME_ROB1, "arm": arm, "arm_desc": ROB1_ARM_DESC[arm], "model": model,
                "n_runs": len(s), "n_valid": len(valid),
                "invalid_rate": float(1 - s["valid"].mean()) if len(s) else np.nan,
                "adherence_all_runs": float((s["n_citations"] >= 1).mean()) if len(s) else np.nan,
                "adherence_valid_only": float((valid["n_citations"] >= 1).mean()) if len(valid) else np.nan,
                "mean_n_citations_valid": float(valid["n_citations"].mean()) if len(valid) else np.nan,
                "share_zero_citation_valid": float((valid["n_citations"] == 0).mean()) if len(valid) else np.nan,
                "label": LABEL_ROB1,
            })
    out = pd.DataFrame(rows)
    out["note"] = (
        "ROB-1 §4 '분리 보고' 이행. adherence는 근거 제시 여부(형식)만 보며 정확성은 LGA가 담당한다."
    )
    return out


def _modal_state(d: pd.DataFrame, items: np.ndarray, models: list[str]) -> pd.DataFrame:
    sub = d[d["number"].isin(items) & d["model"].isin(models)]
    rows = []
    for (num, model), g in sub.groupby(["number", "model"]):
        vc = g["knowledge_state"].value_counts()
        state = vc.index[0] if (len(vc) == 1 or vc.iloc[0] > vc.iloc[1]) else "mixed"
        rows.append({"number": num, "model": model, "state": state})
    return pd.DataFrame(rows)


def state_transitions(arms: dict[str, pd.DataFrame], items: np.ndarray, models: list[str]) -> pd.DataFrame:
    base = _modal_state(arms["arm1"], items, models).rename(columns={"state": "state_arm1"})
    rows = []
    for arm in ("arm2", "armC", "armF"):
        tgt = _modal_state(arms[arm], items, models).rename(columns={"state": f"state_{arm}"})
        merged = base.merge(tgt, on=["number", "model"])
        for model in models:
            mm = merged[merged["model"] == model]
            ct = pd.crosstab(mm["state_arm1"], mm[f"state_{arm}"])
            for src in ct.index:
                for dst in ct.columns:
                    if ct.loc[src, dst] == 0:
                        continue
                    rows.append({
                        "frame": FRAME_ROB1, "model": model,
                        "transition": f"arm1 → {arm}",
                        "state_from": src, "state_to": dst,
                        "n_items": int(ct.loc[src, dst]),
                        "share_of_from": float(ct.loc[src, dst] / ct.loc[src].sum()),
                        "label": LABEL_ROB1,
                    })
    out = pd.DataFrame(rows)
    out["note"] = (
        "셀 대표 상태 = 3회차 최빈값(동률 = mixed). arm 간 회차 짝짓기는 생성이 독립적이라 성립하지 않는다. "
        "A2 = IPU(정답∧근거오류)."
    )
    return out


def branch_verdict(deltas: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for model in models:
        d = deltas[(deltas["model"] == model) & (deltas["metric_key"] == "lga")]

        def _get(cmp_label: str) -> pd.Series | None:
            s = d[d["comparison"] == cmp_label]
            return s.iloc[0] if len(s) else None

        c_vs2, f_vs2, f_vsC = _get("armC − arm2"), _get("armF − arm2"), _get("armF − armC")
        c_worse = bool(c_vs2 is not None and c_vs2["ci_hi"] < 0)
        f_worse = bool(f_vs2 is not None and f_vs2["ci_hi"] < 0)
        f_better = bool(f_vs2 is not None and f_vs2["ci_lo"] > 0)

        if f_better:
            branch = "branch 3 (armF > arm2) — §7.3 제외 규칙 발동 대상"
        elif c_worse or f_worse:
            branch = "branch 1 (arm2 > armC ≈ armF) — retrieval precision이 조건"
        else:
            branch = "branch 2 (arm2 ≈ armC ≈ armF) — 접근 자체가 지배 / precision 필요성 주장 불가"

        rows.append({
            "frame": FRAME_ROB1, "model": model,
            "delta_lga_armC_minus_arm2": None if c_vs2 is None else c_vs2["point"],
            "armC_significantly_worse": c_worse,
            "delta_lga_armF_minus_arm2": None if f_vs2 is None else f_vs2["point"],
            "armF_significantly_worse": f_worse,
            "armF_significantly_better_than_arm2": f_better,
            "delta_lga_armF_minus_armC": None if f_vsC is None else f_vsC["point"],
            "monotone_gradient_armF_below_armC": bool(f_vsC is not None and f_vsC["ci_hi"] < 0),
            "branch_verdict_7_2": branch,
            "exclusion_rule_7_3_triggered": f_better,
            "label": LABEL_ROB1,
        })

    out = pd.DataFrame(rows)
    any_excl = bool(out["exclusion_rule_7_3_triggered"].any())
    out["overall_exclusion_rule"] = (
        "TRIGGERED — 확장 실험 결과 제외" if any_excl else "NOT triggered — 부록 보고 + Discussion 2~3문장 허용"
    )
    out["mandatory_action"] = (
        "보고 여부와 무관하게 arm2의 'upper bound' 표현은 'high-precision provisioning condition'으로 "
        "소프트닝한다 (ROB-1 §7.3 최소 조치)."
    )
    out["terminology_lock"] = "`RAG works` 금지 / `grounded competence` 금지 — 허용 = oracle evidence about when RAG can work (§7.4)"
    return out


def rob1_tables() -> dict[str, pd.DataFrame]:
    arms = _load_arms()
    items, models = _common_frame(arms)
    w = bootstrap_weights(len(items), b=B_DEFAULT, seed=SEED_DEFAULT)

    levels, checks = arm_levels(arms, items, models, w)
    deltas = arm_deltas(arms, items, models, w)
    return {
        "rob1_levels": levels,
        "rob1_reproduction_check": checks,
        "rob1_deltas": deltas,
        "rob1_citation_adherence": citation_adherence(arms, items, models),
        "rob1_state_transitions": state_transitions(arms, items, models),
        "rob1_branch_verdict": branch_verdict(deltas, models),
    }
