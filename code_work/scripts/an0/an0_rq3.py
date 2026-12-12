from __future__ import annotations

import numpy as np
import pandas as pd

from an0_config import FRAME_PAIRED, LABEL_EXTENSION, LABEL_PLAN
from an0_core import B_DEFAULT, SEED_DEFAULT, bootstrap_weights, holm_step_down, summarize
from an0_metrics import (
    balanced_accstar, boot_block, build_cells, item_props, point_block, pool_models, pooled_ucr,
)

DELTA_LABEL = {
    "lga": "ΔLGA",
    "accstar": "ΔACC* (chance-corrected, polarity-weighted)",
    "ipu": "ΔIPU Rate",
    "ucr": "ΔUCR",
    "acc": "ΔACC (raw)",
}


def _delta_summary(pt_a: float, pt_b: float, bt_a: np.ndarray, bt_b: np.ndarray, report_p: bool):
    return summarize(pt_b - pt_a, bt_b - bt_a, is_delta=report_p, bounds=(-1.0, 1.0))


def pooled_rq3_endpoints(
    df: pd.DataFrame, models: list[str], ox_map: pd.DataFrame, seed: int = SEED_DEFAULT
) -> dict[str, tuple[float, float, np.ndarray, np.ndarray]]:
    items = np.array(sorted(df.loc[df["format"] == "ox", "number"].unique()))
    cc_ch = build_cells(df, "choice", item_ids=items, models=models)
    cc_ox = build_cells(df, "ox", item_ids=items, models=models)
    pol = ox_map.set_index("number")["ox_answer"].reindex(items).to_numpy()

    w = bootstrap_weights(len(items), b=B_DEFAULT, seed=seed)
    w_pol = bootstrap_weights(len(items), b=B_DEFAULT, seed=seed, strata=pol)

    props_ch, props_ox = item_props(cc_ch), item_props(cc_ox)
    pt_ch, pt_ox = point_block(props_ch), point_block(props_ox)
    bt_ch, bt_ox = boot_block(props_ch, w), boot_block(props_ox, w)

    ba_ch_pt = balanced_accstar(props_ch["accstar"], pol, None)
    ba_ox_pt = balanced_accstar(props_ox["accstar"], pol, None)
    ba_ch_bt = balanced_accstar(props_ch["accstar"], pol, w_pol)
    ba_ox_bt = balanced_accstar(props_ox["accstar"], pol, w_pol)

    return {
        "lga": (pt_ch["lga"].mean(), pt_ox["lga"].mean(),
                pool_models(bt_ch["lga"]), pool_models(bt_ox["lga"])),
        "ipu": (pt_ch["ipu"].mean(), pt_ox["ipu"].mean(),
                pool_models(bt_ch["ipu"]), pool_models(bt_ox["ipu"])),
        "acc": (pt_ch["acc"].mean(), pt_ox["acc"].mean(),
                pool_models(bt_ch["acc"]), pool_models(bt_ox["acc"])),
        "ucr": (float(pooled_ucr({k: v[None, :] for k, v in pt_ch.items()})[0]),
                float(pooled_ucr({k: v[None, :] for k, v in pt_ox.items()})[0]),
                pooled_ucr(bt_ch), pooled_ucr(bt_ox)),
        "accstar": (ba_ch_pt.mean(), ba_ox_pt.mean(),
                    pool_models(ba_ch_bt), pool_models(ba_ox_bt)),
    }


def rq3_tables(df: pd.DataFrame, models: list[str], ox_map: pd.DataFrame) -> dict[str, pd.DataFrame]:
    items = np.array(sorted(df.loc[df["format"] == "ox", "number"].unique()))
    cc_ch = build_cells(df, "choice", item_ids=items, models=models)
    cc_ox = build_cells(df, "ox", item_ids=items, models=models)

    pol = ox_map.set_index("number")["ox_answer"].reindex(items).to_numpy()
    n_o, n_x = int((pol == "O").sum()), int((pol == "X").sum())

    w = bootstrap_weights(len(items), b=B_DEFAULT, seed=SEED_DEFAULT)
    w_pol = bootstrap_weights(len(items), b=B_DEFAULT, seed=SEED_DEFAULT, strata=pol)

    props_ch, props_ox = item_props(cc_ch), item_props(cc_ox)
    pt_ch, pt_ox = point_block(props_ch), point_block(props_ox)
    bt_ch, bt_ox = boot_block(props_ch, w), boot_block(props_ox, w)

    ba_ch_pt = balanced_accstar(props_ch["accstar"], pol, None)
    ba_ox_pt = balanced_accstar(props_ox["accstar"], pol, None)
    ba_ch_bt = balanced_accstar(props_ch["accstar"], pol, w_pol)
    ba_ox_bt = balanced_accstar(props_ox["accstar"], pol, w_pol)

    pooled = {
        "lga": (pt_ch["lga"].mean(), pt_ox["lga"].mean(),
                pool_models(bt_ch["lga"]), pool_models(bt_ox["lga"])),
        "ipu": (pt_ch["ipu"].mean(), pt_ox["ipu"].mean(),
                pool_models(bt_ch["ipu"]), pool_models(bt_ox["ipu"])),
        "acc": (pt_ch["acc"].mean(), pt_ox["acc"].mean(),
                pool_models(bt_ch["acc"]), pool_models(bt_ox["acc"])),
        "ucr": (float(pooled_ucr({k: v[None, :] for k, v in pt_ch.items()})[0]),
                float(pooled_ucr({k: v[None, :] for k, v in pt_ox.items()})[0]),
                pooled_ucr(bt_ch), pooled_ucr(bt_ox)),
        "accstar": (ba_ch_pt.mean(), ba_ox_pt.mean(),
                    pool_models(ba_ch_bt), pool_models(ba_ox_bt)),
    }

    a, b, ba, bb = pooled["lga"]
    res_primary = _delta_summary(a, b, ba, bb, report_p=True)
    primary = pd.DataFrame([{
        "frame": FRAME_PAIRED, "n_items": len(items),
        "endpoint": "PRIMARY confirmatory — ΔLGA (OX − MCQ)",
        "aggregation": "pooled across models (model-equal-weight)",
        "point_mcq": a, "point_ox": b,
        **res_primary.as_row(),
        "multiplicity": "none (single primary endpoint)",
        "label": LABEL_PLAN,
    }])

    sec_keys = ["accstar", "ipu", "ucr"]
    sec_rows, sec_p = [], []
    for key in sec_keys:
        a, b, ba, bb = pooled[key]
        res = _delta_summary(a, b, ba, bb, report_p=True)
        sec_p.append(res.p_value)
        sec_rows.append({
            "frame": FRAME_PAIRED, "n_items": len(items),
            "endpoint": f"SECONDARY — {DELTA_LABEL[key]} (OX − MCQ)",
            "metric_key": key,
            "aggregation": "pooled across models (model-equal-weight)",
            "resampling": "polarity-stratified (O/X)" if key == "accstar" else "paired items (unstratified)",
            "point_mcq": a, "point_ox": b,
            **res.as_row(),
        })
    holm = holm_step_down(sec_p)
    secondary = pd.DataFrame([{**r, **h, "label": LABEL_PLAN} for r, h in zip(sec_rows, holm)])
    secondary["interpretation"] = (
        "supporting evidence for the decomposition narrative, not independent primary claims (plan §6/D-6)"
    )

    per_model_rows = []
    for key in ["lga", "accstar", "ipu", "ucr", "acc"]:
        for m_idx, model in enumerate(cc_ch.models):
            if key == "accstar":
                a, b = float(ba_ch_pt[m_idx]), float(ba_ox_pt[m_idx])
                ba_, bb_ = ba_ch_bt[:, m_idx], ba_ox_bt[:, m_idx]
                resamp = "polarity-stratified (O/X)"
            else:
                a, b = float(pt_ch[key][m_idx]), float(pt_ox[key][m_idx])
                ba_, bb_ = bt_ch[key][:, m_idx], bt_ox[key][:, m_idx]
                resamp = "paired items (unstratified)"
            res = _delta_summary(a, b, ba_, bb_, report_p=False)
            row = res.as_row()
            row["p_value"] = np.nan
            per_model_rows.append({
                "frame": FRAME_PAIRED, "n_items": len(items),
                "model": model, "metric": DELTA_LABEL[key], "metric_key": key,
                "resampling": resamp, "point_mcq": a, "point_ox": b,
                **row,
                "ci_excludes_zero": bool(res.lo > 0 or res.hi < 0),
                "label": LABEL_EXTENSION,
            })
    per_model = pd.DataFrame(per_model_rows)
    per_model["sign"] = np.sign(per_model["point"])

    repl = per_model.groupby("metric_key").agg(
        all_models_ci_exclude_zero=("ci_excludes_zero", "all"),
        n_models_ci_exclude_zero=("ci_excludes_zero", "sum"),
        all_models_same_sign=("sign", lambda s: bool(s.abs().sum() == len(s) and abs(s.sum()) == len(s))),
    ).reset_index()
    per_model = per_model.merge(repl, on="metric_key", how="left")
    per_model["inference_mode"] = "estimation only — no p-values, no confirmatory claim (amendment A-3)"
    per_model["replication_note"] = (
        "강한 재현 = 전 모델 CI가 0 배제 / 약한 재현 = 전 모델 부호 일치(방향만). "
        "부호 일치는 유의성 주장이 아니며 서술 시 그대로 표기할 것."
    )

    decomp_rows = []
    for scope, idx in [("POOLED", None)] + [(m, i) for i, m in enumerate(cc_ch.models)]:
        def _d(key: str) -> float:
            if idx is None:
                a, b, _, _ = pooled[key]
                return b - a
            if key == "accstar":
                return float(ba_ox_pt[idx] - ba_ch_pt[idx])
            return float(pt_ox[key][idx] - pt_ch[key][idx])

        d_acc, d_lga, d_ipu, d_accstar = _d("acc"), _d("lga"), _d("ipu"), _d("accstar")
        decomp_rows.append({
            "frame": FRAME_PAIRED, "n_items": len(items), "scope": scope,
            "delta_acc_raw": d_acc, "delta_lga": d_lga, "delta_ipu_raw": d_ipu,
            "identity_check_raw": d_acc - d_lga - d_ipu,
            "delta_accstar_corrected": d_accstar,
            "delta_ipu_corrected_residual": d_accstar - d_lga,
            "note": "corrected residual = ΔACC* − ΔLGA. LGA는 chance-immune이라 별도 보정을 하지 않는다(계획 §6) — 제시용 분해임",
            "label": LABEL_PLAN,
        })
    decomposition = pd.DataFrame(decomp_rows)

    ba_acc_ch = balanced_accstar(props_ch["acc"], pol, None)
    ba_acc_ox = balanced_accstar(props_ox["acc"], pol, None)
    bal_rows = []
    for m_idx, model in enumerate(cc_ch.models):
        for fmt, raw_v, bal_v, raw_s, bal_s in [
            ("MCQ (choice)", pt_ch["acc"][m_idx], ba_acc_ch[m_idx], pt_ch["accstar"][m_idx], ba_ch_pt[m_idx]),
            ("OX", pt_ox["acc"][m_idx], ba_acc_ox[m_idx], pt_ox["accstar"][m_idx], ba_ox_pt[m_idx]),
        ]:
            bal_rows.append({
                "frame": FRAME_PAIRED, "model": model, "format": fmt,
                "acc_raw_item_equal_weight": float(raw_v),
                "acc_balanced_polarity_5050": float(bal_v),
                "acc_diff_raw_minus_balanced": float(raw_v - bal_v),
                "accstar_raw_item_equal_weight": float(raw_s),
                "accstar_balanced_polarity_5050": float(bal_s),
                "accstar_diff": float(raw_s - bal_s),
            })
    balanced_tbl = pd.DataFrame(bal_rows)
    balanced_tbl["polarity_strata"] = f"O {n_o} / X {n_x}"
    balanced_tbl["note"] = (
        "개정 A-1: 실측 극성이 균형(O 178 / X 178)이라 balanced accuracy가 item 등가중 평균과 "
        "대수적으로 동일하다 → 차이 열이 0이면 사전등록한 보정장치가 비구속적이었음을 뜻한다."
    )

    bias = _response_bias(df, items, models, pol)

    from an0_estimate import estimate_rows
    lv_ch = estimate_rows(cc_ch, w, FRAME_PAIRED + " / MCQ side", label_status=LABEL_PLAN)
    lv_ox = estimate_rows(cc_ox, w, FRAME_PAIRED + " / OX side", label_status=LABEL_PLAN)
    lv_ch.insert(0, "format", "MCQ (choice)")
    lv_ox.insert(0, "format", "OX")
    levels = pd.concat([lv_ch, lv_ox], ignore_index=True)

    return {
        "rq3_primary": primary,
        "rq3_secondary": secondary,
        "rq3_per_model": per_model,
        "rq3_decomposition": decomposition,
        "rq3_ox_balanced_vs_raw": balanced_tbl,
        "rq3_response_bias": bias,
        "rq3_levels": levels,
    }


def _response_bias(df: pd.DataFrame, items: np.ndarray, models: list[str], pol: np.ndarray) -> pd.DataFrame:
    ox = df[(df["format"] == "ox") & (df["number"].isin(items))].copy()
    pol_map = pd.Series(pol, index=items)
    ox["polarity"] = ox["number"].map(pol_map)

    rows = []
    for model in models:
        sub = ox[ox["model"] == model]
        valid = sub[sub["valid"]]
        pred = valid["parsed_answer"].astype(str).str.strip().str.upper()
        row = {
            "frame": FRAME_PAIRED, "model": model,
            "n_runs": len(sub), "n_valid": len(valid),
            "p_pred_X": float((pred == "X").mean()) if len(valid) else np.nan,
            "p_pred_O": float((pred == "O").mean()) if len(valid) else np.nan,
        }
        for lab in ("O", "X"):
            s = sub[sub["polarity"] == lab]
            row[f"acc_gold_{lab}"] = float(s["is_correct"].mean()) if len(s) else np.nan
        row["acc_gap_X_minus_O"] = row["acc_gold_X"] - row["acc_gold_O"]
        rows.append(row)
    out = pd.DataFrame(rows)
    out["note"] = "run-level 집계(진단용) — 추론은 item bootstrap 표를 쓴다"
    return out
