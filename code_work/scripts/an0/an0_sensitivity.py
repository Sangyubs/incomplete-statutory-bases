from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from an0_config import FRAME_MAIN, FRAME_PAIRED, LABEL_PLAN
from an0_core import B_DEFAULT, SEED_DEFAULT, bootstrap_weights, sensitivity_verdict, summarize, weighted_item_means
from an0_metrics import boot_block, build_cells, build_cells_valid_only, item_props, point_block, pool_models

SENSITIVITY_NOT_RUN = [{
    "sensitivity": "polarity-balanced subsample n=274 (plan §6 P3)",
    "status": "NOT RUN — precondition dissolved",
    "reason": (
        "계획서가 지정한 절차는 'X층(219)에서 137 비복원 추출 + O층 전수 137'이나 "
        "실측 X층이 178이라 절차가 성립하지 않으며, paired 356 전체가 이미 O 178 / X 178 균형이라 "
        "감도의 목적도 소멸한다. → archive/items/AN-0_main_analysis.md 개정 A-2"
    ),
    "counted_in_qualified_rule": False,
}]


ENDPOINT_LABEL = {
    "lga": "ΔLGA (PRIMARY)",
    "accstar": "ΔACC* (secondary)",
    "ipu": "ΔIPU Rate (secondary)",
    "ucr": "ΔUCR (secondary)",
    "acc": "ΔACC raw (decomposition)",
}


def first_run_only(df: pd.DataFrame, models: list[str], ox_map: pd.DataFrame) -> dict[str, pd.DataFrame]:
    from an0_estimate import estimate_rows
    from an0_rq3 import pooled_rq3_endpoints

    d1 = df[df["rep"] == 1]
    items_558 = np.array(sorted(d1.loc[d1["format"] == "choice", "number"].unique()))

    cc = build_cells(d1, "choice", item_ids=items_558, models=models)
    w = bootstrap_weights(cc.n_items, b=B_DEFAULT, seed=SEED_DEFAULT)
    rq1 = estimate_rows(cc, w, FRAME_MAIN + " / first-run-only", label_status=LABEL_PLAN)
    rq1["sensitivity"] = "first-run-only"

    ep = pooled_rq3_endpoints(d1, models, ox_map)
    rows = []
    for key in ("lga", "accstar", "ipu", "ucr", "acc"):
        pt_a, pt_b, bt_a, bt_b = ep[key]
        res = summarize(pt_b - pt_a, bt_b - bt_a, is_delta=True, bounds=(-1.0, 1.0))
        rows.append({
            "sensitivity": "first-run-only",
            "frame": FRAME_PAIRED + " / first-run-only",
            "n_items": int(len(np.unique(d1.loc[d1['format'] == 'ox', 'number']))),
            "endpoint_key": key, "endpoint": ENDPOINT_LABEL[key],
            "point_mcq": pt_a, "point_ox": pt_b, **res.as_row(),
        })
    rq3 = pd.DataFrame(rows)
    rq3["estimand_note"] = "주 분석과 동일 산식(item 등가중·같은 재표집 규칙) — 크기 직접 비교 가능"
    return {"sens_firstrun_rq1": rq1, "sens_firstrun_rq3": rq3}


def _ratio_of_means_boot(cc, weights: np.ndarray, num_attr: str) -> tuple[np.ndarray, np.ndarray]:
    num = getattr(cc, num_attr)
    den = cc.n_valid
    num_b = weighted_item_means(num, weights)
    den_b = weighted_item_means(den, weights)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = np.where(den_b > 0, num_b / den_b, np.nan)
    point = np.where(den.sum(axis=0) > 0, num.sum(axis=0) / den.sum(axis=0), np.nan)
    return point, boot


def invalid_excluded(df: pd.DataFrame, models: list[str]) -> dict[str, pd.DataFrame]:
    items_558 = np.array(sorted(df.loc[df["format"] == "choice", "number"].unique()))
    items_356 = np.array(sorted(df.loc[df["format"] == "ox", "number"].unique()))

    cc = build_cells_valid_only(df, "choice", item_ids=items_558, models=models)
    w = bootstrap_weights(cc.n_items, b=B_DEFAULT, seed=SEED_DEFAULT)

    rows = []
    for metric, attr in [("ACC", "n_correct"), ("LGA", "n_lga"), ("IPU Rate", "n_ipu")]:
        pt, bt = _ratio_of_means_boot(cc, w, attr)
        for m_idx, model in enumerate(cc.models):
            res = summarize(float(pt[m_idx]), bt[:, m_idx])
            rows.append({
                "sensitivity": "invalid-excluded (ratio-of-means)",
                "frame": FRAME_MAIN + " / valid runs only",
                "model": model, "metric": metric, **res.as_row(),
            })
        res = summarize(float(np.nanmean(pt)), np.nanmean(bt, axis=1))
        rows.append({
            "sensitivity": "invalid-excluded (ratio-of-means)",
            "frame": FRAME_MAIN + " / valid runs only",
            "model": "POOLED (model-equal-weight)", "metric": metric, **res.as_row(),
        })
    rq1 = pd.DataFrame(rows)
    rq1["estimand_note"] = (
        "Σ분자/Σ유효 — 주 분석(item 등가중)과 산식이 다르므로 크기 직접 비교가 아니라 방향·유의성 판정에만 사용"
    )

    cc_ch = build_cells_valid_only(df, "choice", item_ids=items_356, models=models)
    cc_ox = build_cells_valid_only(df, "ox", item_ids=items_356, models=models)
    wp = bootstrap_weights(len(items_356), b=B_DEFAULT, seed=SEED_DEFAULT)

    assert set(cc_ch.categories) == {"문장형_4지1답"}, "paired frame 구성이 바뀌었다 — ACC* 상수 c 가정 재검토 필요"
    c_ch, c_ox = 0.25, 0.50

    def _pooled(cc, attr):
        pt, bt = _ratio_of_means_boot(cc, wp, attr)
        return float(np.nanmean(pt)), np.nanmean(bt, axis=1)

    acc_ch, acc_ch_b = _pooled(cc_ch, "n_correct")
    acc_ox, acc_ox_b = _pooled(cc_ox, "n_correct")
    lga_ch, lga_ch_b = _pooled(cc_ch, "n_lga")
    lga_ox, lga_ox_b = _pooled(cc_ox, "n_lga")
    ipu_ch, ipu_ch_b = _pooled(cc_ch, "n_ipu")
    ipu_ox, ipu_ox_b = _pooled(cc_ox, "n_ipu")

    endpoints = {
        "lga": (lga_ch, lga_ox, lga_ch_b, lga_ox_b),
        "ipu": (ipu_ch, ipu_ox, ipu_ch_b, ipu_ox_b),
        "acc": (acc_ch, acc_ox, acc_ch_b, acc_ox_b),
        "accstar": ((acc_ch - c_ch) / (1 - c_ch), (acc_ox - c_ox) / (1 - c_ox),
                    (acc_ch_b - c_ch) / (1 - c_ch), (acc_ox_b - c_ox) / (1 - c_ox)),
        "ucr": (ipu_ch / acc_ch, ipu_ox / acc_ox, ipu_ch_b / acc_ch_b, ipu_ox_b / acc_ox_b),
    }

    rows = []
    for key in ("lga", "accstar", "ipu", "ucr", "acc"):
        pt_a, pt_b, bt_a, bt_b = endpoints[key]
        res = summarize(pt_b - pt_a, bt_b - bt_a, is_delta=True, bounds=(-1.0, 1.0))
        rows.append({
            "sensitivity": "invalid-excluded (ratio-of-means)",
            "frame": FRAME_PAIRED + " / valid runs only",
            "n_items": len(items_356),
            "endpoint_key": key, "endpoint": ENDPOINT_LABEL[key],
            "point_mcq": pt_a, "point_ox": pt_b, **res.as_row(),
        })
    rq3 = pd.DataFrame(rows)
    rq3["estimand_note"] = (
        "Σ분자/Σ유효 — 주 분석(item 등가중)과 산식이 다르므로 방향·유의성 판정용. "
        "※ OX는 무효 0건이라 OX 쪽 값은 주 분석과 동일하다."
    )
    return {"sens_invalid_excluded_rq1": rq1, "sens_invalid_excluded_rq3": rq3}


def _gee_fit(data: pd.DataFrame, y: str, x_cols: list[str], group: str):
    import statsmodels.api as sm

    exog = sm.add_constant(data[x_cols].astype(float), has_constant="add")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sm.GEE(
                data[y].astype(float), exog, groups=data[group],
                family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable(),
            )
            return model.fit(), exog
    except Exception as exc:  # noqa: BLE001
        return f"FAILED: {type(exc).__name__}: {exc}", None


def _average_marginal_effect(res, exog: pd.DataFrame, col: str) -> float:
    x1, x0 = exog.copy(), exog.copy()
    x1[col], x0[col] = 1.0, 0.0
    inv = lambda z: 1.0 / (1.0 + np.exp(-z))  # noqa: E731
    return float(np.mean(inv(x1 @ res.params)) - np.mean(inv(x0 @ res.params)))


def _run_level(df: pd.DataFrame, items: np.ndarray, models: list[str], fmts: list[str]) -> pd.DataFrame:
    d = df[(df["number"].isin(items)) & (df["format"].isin(fmts))].copy()
    d["is_ox"] = (d["format"] == "ox").astype(int)
    for m in models[1:]:
        d[f"m_{m}"] = (d["model"] == m).astype(int)
    return d


def gee_sensitivity(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    items_356 = np.array(sorted(df.loc[df["format"] == "ox", "number"].unique()))
    items_558 = np.array(sorted(df.loc[df["format"] == "choice", "number"].unique()))
    rows = []

    def _row(analysis: str, res, exog, term: str, frame: str, n_clusters: int, outcome: str) -> dict:
        if isinstance(res, str):
            return {"analysis": analysis, "term": term, "outcome": outcome, "status": res}
        ci = res.conf_int()
        return {
            "analysis": analysis, "term": term, "outcome": outcome,
            "frame": frame, "n_obs": int(res.nobs), "n_clusters": n_clusters,
            "coef_logodds": float(res.params[term]), "se_robust": float(res.bse[term]),
            "ci_lo_logodds": float(ci.loc[term, 0]), "ci_hi_logodds": float(ci.loc[term, 1]),
            "p_value": float(res.pvalues[term]),
            "odds_ratio": float(np.exp(res.params[term])),
            "ame_pp_reference_only": (
                _average_marginal_effect(res, exog, term) if term == "is_ox" else np.nan
            ),
            "status": "converged",
        }

    d = _run_level(df, items_356, models, ["choice", "ox"])
    xcols = ["is_ox"] + [f"m_{m}" for m in models[1:]]

    for outcome, oname in [("lga", "LGA"), ("is_correct", "ACC")]:
        res, exog = _gee_fit(d, outcome, xcols, "number")
        rows.append(_row(
            f"RQ3 pooled ({oname} ~ is_ox + model FE)", res, exog, "is_ox",
            FRAME_PAIRED, len(items_356), oname,
        ))

    for outcome, oname in [("lga", "LGA"), ("is_correct", "ACC")]:
        for m in models:
            dm = d[d["model"] == m]
            res_m, exog_m = _gee_fit(dm, outcome, ["is_ox"], "number")
            rows.append(_row(
                f"RQ3 per-model [{m}] ({oname})", res_m, exog_m, "is_ox",
                FRAME_PAIRED, len(items_356), oname,
            ))

    d558 = _run_level(df, items_558, models, ["choice"])
    xcols558 = [f"m_{m}" for m in models[1:]]
    res3, exog3 = _gee_fit(d558, "lga", xcols558, "number")
    if isinstance(res3, str):
        rows.append({"analysis": "model main effect (LGA ~ model)", "term": "all",
                     "outcome": "LGA", "status": res3})
    else:
        for term in xcols558:
            rows.append(_row(
                f"model main effect (ref = {models[0]})", res3, exog3, term,
                FRAME_MAIN, len(items_558), "LGA",
            ))

    out = pd.DataFrame(rows)
    out["comparison_rule"] = (
        "bootstrap과 방향·유의성만 비교 — 크기 비교 금지(모수가 다름: pp 차이 vs 로그 오즈비). "
        "qualified 판정은 coef CI 기준, AME는 참고용."
    )
    out["coverage_note"] = (
        "GEE는 run-level 이진 결과에만 적용 가능하므로 ΔLGA·ΔACC만 대응물이 있다. "
        "ΔUCR(비의 차)·ΔACC*(chance 보정 후 차)는 GEE 대응물이 없어 bootstrap 결과로만 판단한다."
    )
    return out


def glmm_appendix(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    items = np.array(sorted(df.loc[df["format"] == "ox", "number"].unique()))
    d = _run_level(df, items, models, ["choice", "ox"])
    d = d.rename(columns={"number": "item"})
    d["item"] = d["item"].astype("category")
    d["model_c"] = d["model"].astype("category")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            vc = {"item": "0 + C(item)", "model": "0 + C(model_c)"}
            mod = BinomialBayesMixedGLM.from_formula("lga ~ is_ox", vc, d)
            res = mod.fit_vb(verbose=False)
        params = dict(zip(res.model.exog_names, res.params[: len(res.model.exog_names)]))
        vcp_log = dict(zip(res.model.vcp_names, res.vcp_mean))
        vcp_sd = {k: float(np.exp(v)) for k, v in vcp_log.items()}
        boundary = any(sd < 1e-3 for sd in vcp_sd.values())
        return pd.DataFrame([{
            "analysis": "GLMM crossed RE (item + model), variational Bayes",
            "frame": FRAME_PAIRED,
            "n_obs": len(d),
            "coef_is_ox_logodds": float(params.get("is_ox", np.nan)),
            "vc_log_sd": str({k: round(float(v), 4) for k, v in vcp_log.items()}),
            "vc_sd_natural": str({k: round(v, 4) for k, v in vcp_sd.items()}),
            "vc_variance_natural": str({k: round(v ** 2, 4) for k, v in vcp_sd.items()}),
            "variance_at_boundary": bool(boundary),
            "boundary_rule": "natural-scale SD < 1e-3 (vcp_mean is log SD, not SD)",
            "status": "fitted (variational approximation — not ML/REML)",
            "note": (
                "계획 §3 부록. 주 분석과 모수가 다르므로(conditional log-odds) 크기 비교 대상이 아니다. "
                "변분베이즈 근사이므로 표준적 수렴 진단이 제한적이라는 점을 함께 보고한다."
                + (" ★분산 성분이 경계 추정됨." if boundary else "")
            ),
        }])
    except Exception as exc:  # noqa: BLE001
        return pd.DataFrame([{
            "analysis": "GLMM crossed RE (item + model)",
            "frame": FRAME_PAIRED, "n_obs": len(d),
            "status": f"NOT CONVERGED / FAILED — {type(exc).__name__}: {exc}",
            "note": (
                "계획 §3 부록 명문에 따라 실패 사실 자체를 보고한다(사후 합리화 차단). "
                "주 분석·감도 판정에는 영향 없음."
            ),
        }])


def _excludes_zero(lo: float, hi: float) -> bool:
    return bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0))


def build_verdict(
    primary: pd.DataFrame,
    secondary: pd.DataFrame,
    firstrun_rq3: pd.DataFrame,
    invalid_rq3: pd.DataFrame,
    gee: pd.DataFrame,
) -> pd.DataFrame:
    main_eps = [{
        "endpoint_key": "lga", "role": "PRIMARY",
        "point": primary.iloc[0]["point"], "lo": primary.iloc[0]["ci_lo"], "hi": primary.iloc[0]["ci_hi"],
    }]
    for _, r in secondary.iterrows():
        main_eps.append({
            "endpoint_key": r["metric_key"], "role": "SECONDARY (Holm)",
            "point": r["point"], "lo": r["ci_lo"], "hi": r["ci_hi"],
            "holm_rejected": bool(r["rejected_at_05"]) if "rejected_at_05" in r else None,
        })

    gee_map = {}
    g_lga = gee[(gee["analysis"] == "RQ3 pooled (LGA ~ is_ox + model FE)") & (gee["term"] == "is_ox")]
    if len(g_lga) and g_lga.iloc[0].get("status") == "converged":
        gg = g_lga.iloc[0]
        gee_map["lga"] = (gg["coef_logodds"], gg["ci_lo_logodds"], gg["ci_hi_logodds"])

    rows = []
    for ep in main_eps:
        key = ep["endpoint_key"]
        if ep.get("holm_rejected") is None:
            main_detected = _excludes_zero(ep["lo"], ep["hi"])
            detection_basis = "95% CI excludes 0 (no multiplicity on the primary)"
        else:
            main_detected = bool(ep["holm_rejected"])
            detection_basis = "Holm-adjusted rejection at α=.05 (plan §12)"

        sens_list = []
        for name, tbl, scale in [
            ("first-run-only", firstrun_rq3, "동일 모수(pp) — 크기 비교 가능"),
            ("invalid-excluded", invalid_rq3, "ratio-of-means(pp) — 방향·유의성 판정용"),
        ]:
            s = tbl[tbl["endpoint_key"] == key]
            if len(s):
                s = s.iloc[0]
                sens_list.append((name, scale, s["point"], s["ci_lo"], s["ci_hi"]))
        if key in gee_map:
            c, lo, hi = gee_map[key]
            sens_list.append(("GEE (binomial, exchangeable, robust SE)",
                              "log-odds — 모수 상이, 방향·유의성만", c, lo, hi))

        for name, scale, s_pt, s_lo, s_hi in sens_list:
            literal = sensitivity_verdict(ep["point"], ep["lo"], ep["hi"], s_pt, s_lo, s_hi)
            sens_excl = _excludes_zero(s_lo, s_hi)

            if main_detected:
                verdict = literal["verdict"]
                rule_applied = "plan §3 qualified rule (as written)"
                direction = literal["direction_agrees"]
            else:
                direction = bool(np.sign(ep["point"]) == np.sign(s_pt))
                verdict = (
                    "DIVERGENT — 감도에서는 CI가 0을 배제(주 분석 null과 불일치)"
                    if sens_excl else "consistent null (감도에서도 CI가 0을 포함)"
                )
                rule_applied = (
                    "DEVIATION from literal rule — 주 분석이 null이라 강등할 확증적 주장이 없다. "
                    "literal_verdict 열에 문구 그대로의 판정을 병기한다."
                )

            rows.append({
                "endpoint_key": key, "role": ep["role"],
                "main_detected_effect": main_detected,
                "detection_basis": detection_basis,
                "main_point": ep["point"], "main_ci": f"[{ep['lo']:.4f}, {ep['hi']:.4f}]",
                "sensitivity": name, "scale": scale,
                "sens_point": s_pt, "sens_ci": f"[{s_lo:.4f}, {s_hi:.4f}]",
                "direction_agrees": direction, "sens_ci_excludes_zero": sens_excl,
                "literal_verdict": literal["verdict"],
                "interpretive_verdict": verdict,
                "verdict": verdict,
                "rule_applied": rule_applied,
            })

    out = pd.DataFrame(rows)

    prim = out[out["endpoint_key"] == "lga"]
    prim_detected = bool(prim["main_detected_effect"].any())
    prim_qualified = bool(prim["verdict"].astype(str).str.startswith("QUALIFIED").any())

    sec = out[(out["endpoint_key"] != "lga") & out["main_detected_effect"]]
    sec_qualified = sorted(set(
        sec.loc[sec["verdict"].astype(str).str.startswith("QUALIFIED"), "endpoint_key"]
    ))

    out["primary_claim_status"] = (
        ("QUALIFIED (강등)" if prim_qualified else "not qualified — 감도 전건 supportive")
        if prim_detected
        else "N/A — PRIMARY(ΔLGA)가 null이라 강등할 main claim이 없음"
    )
    out["secondary_qualified_endpoints"] = ", ".join(sec_qualified) if sec_qualified else "(none)"
    out["secondary_claim_status"] = (
        f"QUALIFIED: {', '.join(sec_qualified)}" if sec_qualified
        else "not qualified — 효과 검출 secondary의 감도 전건 supportive"
    )
    out["primary_status_literal_rule"] = (
        "QUALIFIED (강등)"
        if prim["literal_verdict"].astype(str).str.startswith("QUALIFIED").any()
        else "not qualified"
    )
    out["deviation_note"] = (
        "동결 계획 §3 문구는 primary가 효과를 검출한 경우를 전제로 쓰였다. primary가 null인 이번 "
        "결과에서는 문구를 기계 적용하면 −0.0004 대 0.0000이 '방향 역전'으로 기록된다. "
        "literal/interpretive 두 판정을 모두 남겨 사후 재량 여지를 없앤다."
    )
    out["primary_endpoint_status"] = (
        "PRIMARY(ΔLGA) 효과 검출됨" if main_eps[0]["point"] is not None and _excludes_zero(main_eps[0]["lo"], main_eps[0]["hi"])
        else "PRIMARY(ΔLGA) null — CI가 0을 포함. 강등 규칙 적용 대상 아님"
    )
    out["rule"] = (
        "계획 §3: 어떤 감도분석에서든 primary endpoint의 방향이 역전되거나 CI가 0을 포함하면 "
        "main claim을 'qualified'로 강등한다. ※ 주 분석이 null인 endpoint에는 강등할 주장이 없어 "
        "규칙이 적용되지 않으며, 대신 null의 감도 일관성을 보고한다."
    )
    out["excluded_from_rule"] = "polarity-balanced subsample n=274 (개정 A-2 — 전제 소멸로 미실행)"
    out["gee_coverage"] = "GEE 대응물은 ΔLGA·ΔACC만 존재(run-level 이진). ΔACC*·ΔUCR은 bootstrap 단독 판정."
    return out
