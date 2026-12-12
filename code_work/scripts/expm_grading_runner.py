# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code_work.scripts.expm_grading_core import (  # noqa: E402
    KEY_FIELDS, build_pair_frame, canon, count_citations, grade_answer,
    is_no_citation, key_of, knowledge_state, text_hash, validate_diag,
    validate_judgment,
)
from code_work.scripts.expm_grading_prompts import (  # noqa: E402
    N5_AMENDED_PROMPT, ORIGINAL_PROMPT, SCHEMA_EXTENDED_PROMPT, prompt_hash,
)

sys.stdout.reconfigure(encoding="utf-8")

STAGE_PROMPTS = {
    "main": None, "v6a": ORIGINAL_PROMPT, "v6b": N5_AMENDED_PROMPT,
    "v6c": SCHEMA_EXTENDED_PROMPT, "v4": ORIGINAL_PROMPT, "v4prime": None,
    "instrument": ORIGINAL_PROMPT,
}
SAMPLED_STAGES = ("v4", "v4prime")
PILOT_STAGES = ("v4", "v4prime", "v6a", "v6b", "v6c")


class GateError(RuntimeError):
    pass


class AuthOutage(Exception):
    pass


def require(cond, msg: str):
    if not cond:
        raise GateError(msg)


def load_config(name: str) -> dict:
    path = ROOT / "code_work" / "configs" / name
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    j = cfg.get("judge", {})
    prov = cfg.get("provenance", {})

    def jh(model_key: str) -> str:
        return text_hash(json.dumps({
            "model": j.get(model_key), "final_prompt": j.get("final_prompt"),
            "gold_version": prov.get("gold_version"),
            "matcher_version": prov.get("matcher_version"),
        }, sort_keys=True, ensure_ascii=False))

    cfg["_config_hash_j1"] = jh("judge1_model")
    cfg["_config_hash_j2"] = jh("judge2_model")
    for k in ("judge1_model", "judge2_model"):
        m = j.get(k)
        require(not (m and "latest" in str(m)), f"{k}에 latest alias 금지(모델 lock 규칙)")
    return cfg


def cfg_hash_for(cfg: dict, judge_id: str) -> str:
    return cfg["_config_hash_j1"] if judge_id == "judge1p" else cfg["_config_hash_j2"]


def out_dir(cfg: dict, live: bool) -> Path:
    d = ROOT / cfg["output"]["dir"] / ("live" if live else "dry")
    d.mkdir(parents=True, exist_ok=True)
    return d


def resolve_final_prompt(cfg: dict) -> str:
    key = cfg["judge"].get("final_prompt", "n5")
    return {"original": ORIGINAL_PROMPT, "n5": N5_AMENDED_PROMPT,
            "extended": SCHEMA_EXTENDED_PROMPT}[key]


def file_sha(path: Path, full: bool = True) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    d = h.hexdigest()
    return d if full else d[:12]


def require_odd_reps(call_reps: int):
    require(isinstance(call_reps, int) and call_reps >= 1 and call_reps % 2 == 1,
            f"call_reps는 양의 홀수여야 함(현재 {call_reps})")


class RunLock:
    def __init__(self, d: Path, force: bool = False):
        self.path = d / ".runlock"
        self._fh = open(self.path, "a+")
        try:
            self._fh.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._fh.close()
            raise GateError("다른 실행이 잠금을 보유 중 — 종료 대기 후 재시도")
        try:
            self._fh.seek(0); self._fh.truncate()
            self._fh.write(json.dumps({"pid": os.getpid(), "ts": time.time()}))
            self._fh.flush()
        except OSError:
            pass

    def release(self):
        try:
            if os.name == "nt":
                import msvcrt
                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            self._fh.close()


def input_gate(cfg: dict) -> dict:
    exp = cfg.get("expect", {})
    n_models = int(exp.get("n_models", 6))
    rows_per_model = int(exp.get("rows_per_model", 9140))
    cov_choice, cov_ox = int(exp.get("coverage_choice", 558)), int(exp.get("coverage_ox", 356))

    raw_dir = ROOT / cfg["input"]["raw_dir"]
    files = sorted(raw_dir.glob("*_responses_sorted.csv"))
    require(len(files) == n_models, f"raw CSV {n_models}종 기대, {len(files)}종")

    frames = []
    for f in files:
        df = pd.read_csv(f, usecols=["number", "format", "rep", "category",
                                     "parsed_answer", "parsed_legal_basis",
                                     "valid", "model"])
        require(len(df) == rows_per_model, f"{f.name}: {rows_per_model}행 기대, {len(df)}행")
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)

    require(raw.duplicated(subset=["model", "number", "format", "rep"]).sum() == 0,
            "(model,number,format,rep) 중복")
    require(raw["rep"].between(1, 10).all(), "rep 범위 위반")
    cov = raw.groupby("format")["number"].nunique()
    require(cov.get("choice") == cov_choice, f"choice 커버리지 {cov.get('choice')} ≠ {cov_choice}")
    if cov_ox == 0:
        require("ox" not in cov.index, "coverage_ox=0인데 ox 행 존재")
    else:
        require(cov.get("ox") == cov_ox, f"ox 커버리지 {cov.get('ox')} ≠ {cov_ox}")

    qb = pd.read_excel(ROOT / cfg["input"]["questionbank"])
    require(qb["number"].is_unique, "questionbank number 중복")
    missing_q = set(raw["number"].unique()) - set(qb["number"])
    require(not missing_q, f"questionbank에 없는 raw 문항 {sorted(missing_q)[:5]}")
    law_cols = ["lawanswer_1", "lawanswer_2", "lawanswer_3"]

    def gold_join(row):
        vals = [str(row[c]).strip() for c in law_cols
                if isinstance(row[c], str) and str(row[c]).strip() not in ("", "0", "nan")]
        return ", ".join(vals)

    qb["gold_legal_basis"] = qb.apply(gold_join, axis=1)
    used = qb[qb["number"].isin(raw["number"].unique())]
    require((used["gold_legal_basis"] != "").all(), "gold 근거 없는 문항 존재")

    if cov_ox == 0:
        ox_answers = {}
    else:
        ox = pd.read_csv(ROOT / cfg["input"]["ox_mapping"])
        require(len(ox) == cov_ox and ox["number"].is_unique, "ox_resolved_mapping 정합 위반")
        ox_answers = dict(zip(ox["number"], ox["ox_answer"]))
        missing_ox = set(raw.loc[raw["format"] == "ox", "number"].unique()) - set(ox_answers)
        require(not missing_ox, f"ox 정답 결측 {sorted(missing_ox)[:5]}")

    qb_ans = dict(zip(qb["number"], qb["answer"].astype(str)))
    cat = dict(zip(qb["number"], qb["category"].astype(str))) if "category" in qb.columns else {}
    ch = raw[(raw["format"] == "choice") & raw["valid"]].copy()

    def d7_violation(row) -> str:
        gold_n = str(qb_ans.get(row["number"], "")).count(",") + 1
        raw_parts = [p.strip() for p in str(row["parsed_answer"]).split(",")]
        if any(p == "" for p in raw_parts):
            return "empty"
        parts = raw_parts
        if len(parts) != gold_n:
            return "count"
        if len(parts) != len(set(parts)):
            return "dup"
        c = cat.get(row["number"], "") or str(row.get("category", ""))
        max_opt = 5 if "5지" in c else 4
        if any(not p.isdigit() or not (1 <= int(p) <= max_opt) for p in parts):
            return "range"
        return ""

    viol = ch.apply(d7_violation, axis=1)
    require((viol == "").all(),
            f"D-7 위반인데 valid=True인 행 {int((viol != '').sum())}건"
            f"({viol[viol != ''].value_counts().to_dict()})")

    valid_rows = raw[raw["valid"] == True]  # noqa: E712
    return {"raw": raw, "qb": qb, "ox_answers": ox_answers, "summary": {
        "total_rows": len(raw), "valid_rows": len(valid_rows),
        "gold_map_items": int(used["number"].nunique()),
        "no_citation_rows": int(valid_rows["parsed_legal_basis"].map(is_no_citation).sum()),
    }}


def build_manifest(gate: dict, cfg: dict, live: bool, write: bool = False) -> pd.DataFrame:
    raw, qb = gate["raw"], gate["qb"]
    gold_map = dict(zip(qb["number"], qb["gold_legal_basis"]))
    rows = raw[raw["valid"] == True].to_dict("records")  # noqa: E712
    df = pd.DataFrame(build_pair_frame(rows, gold_map))
    if write:
        tmp = out_dir(cfg, live) / "pair_manifest.tmp"
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, out_dir(cfg, live) / "pair_manifest.csv")
    return df


def build_pilot_manifest(cfg: dict) -> pd.DataFrame:
    p = ROOT / cfg["input"].get(
        "pilot_graded", "results/preliminary/final_analysis_output/full_graded_results.csv")
    df = pd.read_csv(p)
    gt_ok = df["law_answer"].notna() & (df["law_answer"].astype(str).str.strip() != "")
    pr_ok = df["predicted_legal_basis"].notna() & (df["predicted_legal_basis"].astype(str).str.strip() != "")
    rows = df[gt_ok & pr_ok].copy()
    rows["gold"] = rows["law_answer"].astype(str).str.strip()
    rows["pred"] = rows["predicted_legal_basis"].astype(str).str.strip()
    grp = rows.groupby(["gold", "pred"]).size().reset_index(name="n_rows")
    grp["pair_id"] = ["PL-" + text_hash(g + "|" + pr) for g, pr in zip(grp["gold"], grp["pred"])]
    grp["gold_legal_basis"] = grp["gold"]
    grp["gold_hash"] = grp["gold"].map(text_hash)
    grp["n_citations"] = grp["pred"].map(count_citations)
    grp["is_no_citation"] = grp["pred"].map(is_no_citation)
    grp["n_models"] = 1
    grp["number"] = ""
    expect_pairs = int(cfg.get("expect", {}).get("pilot_pairs", 1001))
    require(len(grp) == expect_pairs,
            f"파일럿 universe {len(grp)}쌍 ≠ 기대 {expect_pairs}(원본 축소·교체 감지)")
    require(grp["pair_id"].is_unique, "파일럿 pair_id 중복")
    return grp.drop(columns=["gold"])


class Checkpoint:
    def __init__(self, path: Path, repair: bool = False):
        self.path = path
        self.repair = repair
        self.events_by_key: dict[tuple, list] = {}
        self.cost_reserved = 0.0
        self.cost_settled = 0.0
        if path.exists():
            self._load()

    def _load(self):
        good_bytes = 0
        with open(self.path, "rb") as f:
            data = f.read()
        lines = data.split(b"\n")
        for i, bline in enumerate(lines):
            if not bline.strip():
                good_bytes += len(bline) + 1
                continue
            try:
                ev = json.loads(bline.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                if all(not l.strip() for l in lines[i + 1:]):
                    if self.repair:
                        print(f"⚠ 체크포인트 꼬리 손상 — truncate 복구: {bline[:60]!r}")
                        with open(self.path, "r+b") as f:
                            f.truncate(good_bytes)
                    return
                raise
            self._index(ev)
            good_bytes += len(bline) + 1
        if self.repair and data and not data.endswith(b"\n"):
            with open(self.path, "ab") as f:
                f.write(b"\n")

    def _index(self, ev: dict):
        self.events_by_key.setdefault(key_of(ev), []).append(ev)
        if ev.get("event") == "reserve":
            self.cost_reserved += float(ev.get("cost_reserved") or 0)
        elif ev.get("event") == "result":
            self.cost_settled += float(ev.get("cost_settled") or 0)

    def append(self, ev: dict):
        with open(self.path, "a", encoding="utf-8", newline="") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        self._index(ev)

    def is_complete(self, key: tuple) -> bool:
        return canon(self.events_by_key.get(key, [])).result is not None

    def canon_of(self, key: tuple):
        return canon(self.events_by_key.get(key, []))

    def pending_parse_fail(self) -> list[tuple]:
        out = []
        for k, evs in self.events_by_key.items():
            st = canon(evs)
            if st.result is not None and st.result.get("status") == "parse_fail":
                out.append(k)
        return out


def total_reserved(cfg: dict, live: bool) -> float:
    total = 0.0
    for p in out_dir(cfg, live).glob("checkpoint_*.jsonl"):
        total += Checkpoint(p).cost_reserved
    return total


_AUTH_TOKENS = ("401", "403", "PERMISSION_DENIED", "UNAUTHENTICATED", "API key",
                "invalid_api_key", "insufficient_quota")


async def call_judge_gemini(client, model_id: str, prompt: str, max_retry: int = 2):
    from code_work.scripts.expj_judge_rerun import safe_json_loads
    last_raw, usage_total = "", 0
    for attempt in range(max_retry + 1):
        try:
            resp = await client.aio.models.generate_content(
                model=model_id, contents=prompt, config={"temperature": 0})
            last_raw = resp.text or ""
            um = getattr(resp, "usage_metadata", None)
            usage_total += int(getattr(um, "total_token_count", 0) or 0)
            parsed = safe_json_loads(last_raw)
            label = validate_judgment(parsed.get("judgment"))
            if label is not None:
                diag = {"lawname_match": validate_diag(parsed.get("lawname_match")),
                        "article_match": validate_diag(parsed.get("article_match"))}
                return label, diag, str(parsed.get("reason", ""))[:300], last_raw, attempt + 1, usage_total
        except Exception as e:
            msg = f"{type(e).__name__}:{e}"
            if any(t in msg for t in _AUTH_TOKENS):
                raise AuthOutage(msg) from e
            await asyncio.sleep((2 ** attempt) * 2 + random.random())
            last_raw = f"EXC:{msg}"
    return None, {}, "", last_raw, max_retry + 1, usage_total


async def call_judge_openai_compat(cfg: dict, prompt: str, max_retry: int = 2):
    import requests
    from code_work.scripts.expj_judge_rerun import safe_json_loads
    j = cfg["judge"]
    key_env = j.get("judge2_key_env") or ""
    if key_env not in os.environ:
        raise AuthOutage(f"judge2 API 키 환경변수 미설정: {key_env}")
    url = str(j["judge2_base_url"]).rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {os.environ[key_env]}"}
    body = {"model": j["judge2_model"], "temperature": 0,
            "messages": [{"role": "user", "content": prompt}]}
    last_raw, usage_total = "", 0
    for attempt in range(max_retry + 1):
        try:
            r = await asyncio.to_thread(
                requests.post, url, json=body, headers=headers, timeout=120)
            if r.status_code in (401, 403):
                raise AuthOutage(f"judge2 HTTP {r.status_code}: {r.text[:120]}")
            if r.status_code >= 400:
                if any(t in r.text[:500] for t in _AUTH_TOKENS):
                    raise AuthOutage(f"judge2 HTTP {r.status_code}: {r.text[:120]}")
                raise RuntimeError(f"HTTP {r.status_code}")
            data = r.json()
            last_raw = data["choices"][0]["message"]["content"] or ""
            usage_total += int(data.get("usage", {}).get("total_tokens", 0) or 0)
            parsed = safe_json_loads(last_raw)
            label = validate_judgment(parsed.get("judgment"))
            if label is not None:
                diag = {"lawname_match": validate_diag(parsed.get("lawname_match")),
                        "article_match": validate_diag(parsed.get("article_match"))}
                return label, diag, str(parsed.get("reason", ""))[:300], last_raw, attempt + 1, usage_total
        except AuthOutage:
            raise
        except Exception as e:
            await asyncio.sleep((2 ** attempt) * 2 + random.random())
            last_raw = f"EXC:{type(e).__name__}:{e}"
    return None, {}, "", last_raw, max_retry + 1, usage_total


def mock_judge(pair: dict):
    label = 1 if pair["gold_legal_basis"] and pair["gold_legal_basis"].split(",")[0].strip() in pair["pred"] else 0
    return label, {"lawname_match": label, "article_match": label}, "mock", "MOCK", 1, 0


def stage_targets(cfg: dict, stage: str, live: bool, gate: dict = None, sample: int = 0,
                  write_manifest: bool = False):
    if stage in PILOT_STAGES:
        man = build_pilot_manifest(cfg)
    else:
        gate = gate or input_gate(cfg)
        man = build_manifest(gate, cfg, live, write=write_manifest)
    targets = man[~man["is_no_citation"]].to_dict("records")
    if stage in SAMPLED_STAGES or sample:
        rng = random.Random(cfg["run"].get("seed", 20260726))
        n = sample or int(cfg["run"].get("stability_sample", 300))
        targets = rng.sample(sorted(targets, key=lambda p: p["pair_id"]), min(n, len(targets)))
    return targets, man


async def run_stage(cfg: dict, stage: str, live: bool, mock: bool, confirm_cost: bool,
                    judge_id: str = "judge1p", sample: int = 0, call_reps: int = 1,
                    cost_cap_cli: float = 0.0):
    require(mock != live, "run에는 --mock 또는 --live 중 정확히 하나가 필요 (§7-⑥)")
    if live:
        require(confirm_cost, "--live에는 --i-confirm-cost 필수(과금 직전 확인 규칙)")
    require_odd_reps(call_reps)

    targets, _ = stage_targets(cfg, stage, live, sample=sample, write_manifest=True)
    record_stage_reps(cfg, live, stage, judge_id, call_reps)
    prompt_t = STAGE_PROMPTS[stage] or resolve_final_prompt(cfg)
    p_hash = prompt_hash(prompt_t)
    j = cfg["judge"]
    model_id = j["judge1_model"] if judge_id == "judge1p" else j["judge2_model"]
    require(bool(model_id), f"{judge_id} 모델 미설정")
    c_hash = cfg_hash_for(cfg, judge_id)
    unit = float(j.get("unit_cost_usd", 0.0006))
    max_retry = int(j.get("max_retry", 2))
    reserve_unit = 0.0 if mock else unit * (max_retry + 1)
    cap = cost_cap_cli or float(cfg["run"].get("cost_cap_usd", 10.0))
    already = total_reserved(cfg, live)

    ckpt = Checkpoint(out_dir(cfg, live) / f"checkpoint_{stage}_{judge_id}.jsonl", repair=True)
    client = None
    if not mock and judge_id == "judge1p":
        from google import genai
        client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    sem = asyncio.Semaphore(int(j.get("concurrency", 10)))
    reserved_local = 0.0
    stop = {"reason": None}

    async def one(pair: dict, call_idx: int):
        nonlocal reserved_local
        key = (pair["pair_id"], judge_id, stage, call_idx, model_id,
               c_hash, pair["gold_hash"], p_hash)
        if ckpt.is_complete(key):
            return "skip"
        if stop["reason"]:
            return "halt"
        async with sem:
            if stop["reason"]:
                return "halt"
            if already + reserved_local + reserve_unit > cap:
                stop["reason"] = "cap"
                return "cap"
            ckpt.append(_ev(key, "reserve", cost_reserved=reserve_unit, ts=time.time()))
            reserved_local += reserve_unit
            try:
                if mock:
                    label, diag, reason, raw, attempts, usage = mock_judge(pair)
                else:
                    prompt = prompt_t.format(gt_legal_basis=pair["gold_legal_basis"],
                                             llm_legal_basis=pair["pred"])
                    if judge_id == "judge1p":
                        label, diag, reason, raw, attempts, usage = await call_judge_gemini(
                            client, model_id, prompt, max_retry)
                    else:
                        label, diag, reason, raw, attempts, usage = await call_judge_openai_compat(
                            cfg, prompt, max_retry)
            except AuthOutage as e:
                stop["reason"] = f"auth:{e}"
                return "auth"
            status = "judged" if label is not None else "parse_fail"
            ckpt.append(_ev(key, "result", label=label, status=status, reason=reason,
                            attempts=attempts, ts=time.time(), usage_tokens=usage,
                            cost_settled=(0.0 if mock else unit * attempts),
                            raw_response=("" if mock else raw),
                            **{f"diag_{k}": v for k, v in diag.items()}))
            return status

    todo = [(p, ci) for p in targets for ci in range(1, call_reps + 1)]
    results = []
    for i in range(0, len(todo), 200):
        batch = await asyncio.gather(*(one(p, ci) for p, ci in todo[i:i + 200]))
        results.extend(batch)
        if stop["reason"]:
            print(f"★전역 정지({stop['reason']}) — 체크포인트 보존. 복구 후 재실행(재개 자동).")
            break
        done = min(i + 200, len(todo))
        if done % 1000 < 200:
            print(f"  진행 {done:,}/{len(todo):,} · 지역예약 ${reserved_local:.2f}")

    from collections import Counter
    print(f"[{stage}/{judge_id}] {Counter(results)} · 잔존 parse_fail {len(ckpt.pending_parse_fail())}")
    return stop["reason"] is None


def _ev(key: tuple, event: str, **payload) -> dict:
    ev = dict(zip(KEY_FIELDS, key))
    ev["event"] = event
    ev.update(payload)
    return ev


def _meta_path(cfg: dict, live: bool) -> Path:
    return out_dir(cfg, live) / "stage_meta.json"


def record_stage_reps(cfg: dict, live: bool, stage: str, judge_id: str, call_reps: int):
    p = _meta_path(cfg, live)
    meta = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    key = f"{stage}_{judge_id}"
    prev = meta.get(key)
    require(prev is None or prev == call_reps,
            f"{key}: 기존 call_reps={prev}와 불일치({call_reps}) — 의도 변경이면 stage_meta.json 정리 후 재실행")
    meta[key] = call_reps
    p.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def stage_reps(cfg: dict, live: bool, stage: str, judge_id: str, cli_reps: int | None) -> int:
    p = _meta_path(cfg, live)
    meta = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    stored = meta.get(f"{stage}_{judge_id}")
    require(stored is not None,
            f"{stage}_{judge_id}: stage_meta 기록 없음 — run 선행 필요(CLI 우회 불가, C4-B3)")
    require(cli_reps is None or cli_reps == stored,
            f"{stage}_{judge_id}: call_reps 불일치 — run 당시 {stored}, 지금 {cli_reps}")
    return stored


def aggregate_label(ckpt: Checkpoint, base_key: tuple, call_reps: int):
    require_odd_reps(call_reps)
    canons = []
    for ci in range(1, call_reps + 1):
        key = base_key[:3] + (ci,) + base_key[4:]
        canons.append(ckpt.canon_of(key))
    firsts = canons[0]
    if call_reps == 1:
        r = firsts.result
        if r is None:
            return None
        src = {"judged": "judge", "manual": "manual", "parse_fail": "parse_fail"}[r["status"]]
        return {"label": r.get("label"), "source": src, "votes": None,
                "status": r["status"], "result": r, "state": firsts}
    votes = []
    for st in canons:
        if st.result is None or st.result.get("status") == "parse_fail":
            return None
        votes.append(int(st.result["label"]))
    label = 1 if sum(votes) * 2 > len(votes) else 0
    rep_idx = votes.index(label)
    rep = canons[rep_idx]
    return {"label": label, "source": "majority", "votes": votes,
            "status": "judged", "result": rep.result, "state": rep}


def verify_stage(cfg: dict, stage: str, live: bool, judge_id: str = "judge1p",
                 sample: int = 0, call_reps: int | None = None) -> bool:
    call_reps = stage_reps(cfg, live, stage, judge_id, call_reps)
    require_odd_reps(call_reps)
    check_lock(cfg, live)
    targets, _ = stage_targets(cfg, stage, live, sample=sample)
    prompt_t = STAGE_PROMPTS[stage] or resolve_final_prompt(cfg)
    p_hash = prompt_hash(prompt_t)
    model_id = cfg["judge"]["judge1_model"] if judge_id == "judge1p" else cfg["judge"]["judge2_model"]
    c_hash = cfg_hash_for(cfg, judge_id)
    ckpt = Checkpoint(out_dir(cfg, live) / f"checkpoint_{stage}_{judge_id}.jsonl")

    valid_keys, missing = set(), []
    for t in targets:
        for ci in range(1, call_reps + 1):
            key = (t["pair_id"], judge_id, stage, ci, model_id, c_hash, t["gold_hash"], p_hash)
            valid_keys.add(key)
            if not ckpt.is_complete(key):
                missing.append(key)
    extra, stale = [], []
    for k in ckpt.events_by_key:
        if k in valid_keys:
            continue
        (stale if (k[1] == judge_id and k[2] == stage) else extra).append(k)
    pf = [k for k in ckpt.pending_parse_fail() if k in valid_keys]
    ok = not missing and not extra and not pf
    print(f"[verify {stage}/{judge_id}] 미완료 {len(missing)} · 잉여 {len(extra)} · "
          f"stale(이력) {len(stale)} · 잔존 parse_fail {len(pf)} → {'PASS' if ok else 'FAIL'}")
    return ok


def wilson_upper(k: int, n: int, z: float = 1.959964) -> float:
    if n == 0:
        return 1.0
    p = k / n
    denom = 1 + z * z / n
    center = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (center + margin) / denom


def _stage_labels(cfg: dict, stage: str, live: bool, targets: list,
                  judge_id: str = "judge1p", allow_partial: bool = False) -> dict:
    prompt_t = STAGE_PROMPTS[stage] or resolve_final_prompt(cfg)
    ph = prompt_hash(prompt_t)
    model_id = cfg["judge"]["judge1_model"]
    c_hash = cfg_hash_for(cfg, judge_id)
    reps = stage_reps(cfg, live, stage, judge_id, None)
    ck = Checkpoint(out_dir(cfg, live) / f"checkpoint_{stage}_{judge_id}.jsonl")
    out, missing = {}, 0
    for t in targets:
        agg = aggregate_label(ck, (t["pair_id"], judge_id, stage, 1, model_id, c_hash,
                                   t["gold_hash"], ph), reps)
        if agg is None or agg["status"] == "parse_fail":
            missing += 1
            continue
        out[t["pair_id"]] = int(agg["label"])
    require(allow_partial or missing == 0,
            f"[{stage}] 미완주 {missing}쌍 — 완주 전 판정 금지(--allow-partial로 진행률만 확인 가능)")
    return out


def compare_stages(cfg: dict, stage_a: str, stage_b: str, live: bool,
                   allow_partial: bool = False):
    require(stage_a in PILOT_STAGES and stage_b in PILOT_STAGES,
            "compare는 파일럿 universe stage 간에만(§11)")
    man = build_pilot_manifest(cfg)
    targets = man[~man["is_no_citation"]].to_dict("records")
    if allow_partial:
        for st_name in (stage_a, stage_b):
            done = len(_stage_labels(cfg, st_name, live, targets, allow_partial=True))
            print(f"  [{st_name}] 진행 {done}/{len(targets)}쌍")
        print("(--allow-partial: 완주 전 판정 통계는 산출하지 않음)")
        return None
    la = _stage_labels(cfg, stage_a, live, targets)
    lb = _stage_labels(cfg, stage_b, live, targets)
    common = sorted(set(la) & set(lb))
    meta = {p["pair_id"]: p for p in targets}
    affected = [k for k in common
                if meta[k]["n_citations"] >= 2 and "," not in str(meta[k]["gold_legal_basis"])]
    unaffected = [k for k in common if k not in set(affected)]

    def rates(keys):
        ch = [k for k in keys if la[k] != lb[k]]
        dn1 = [k for k in ch if la[k] == 1 and lb[k] == 0]
        base1 = [k for k in keys if la[k] == 1]
        return {"n": len(keys), "changed": len(ch),
                "rate": len(ch) / len(keys) if keys else 0.0,
                "up_0to1": len([k for k in ch if lb[k] == 1]), "down_1to0": len(dn1),
                "down_rate_base1": len(dn1) / len(base1) if base1 else 0.0}

    ra, ru = rates(affected), rates(unaffected)
    print(f"[compare {stage_a}→{stage_b}] 공통 {len(common)}쌍")
    print(f"  영향 쌍 {ra}")
    print(f"  비영향 쌍 {ru} · 변화율 Wilson 상한 {wilson_upper(ru['changed'], ru['n']):.4f}")
    return {"affected": ra, "unaffected": ru, "common": len(common)}


def stability_theta(cfg: dict, stage: str, live: bool):
    require(stage in SAMPLED_STAGES, "theta는 v4/v4prime 전용")
    call_reps = stage_reps(cfg, live, stage, "judge1p", None)
    require(call_reps >= 3, f"θ 산출은 쌍당 ≥3판정 필요(현재 {call_reps}) — run --call-reps 3 선행")
    targets, _ = stage_targets(cfg, stage, live)
    prompt_t = STAGE_PROMPTS[stage] or resolve_final_prompt(cfg)
    ph = prompt_hash(prompt_t)
    model_id = cfg["judge"]["judge1_model"]
    c_hash = cfg_hash_for(cfg, "judge1p")
    ckpt = Checkpoint(out_dir(cfg, live) / f"checkpoint_{stage}_judge1p.jsonl")
    n = k = incomplete = 0
    for t in targets:
        labs = []
        for ci in range(1, call_reps + 1):
            st = ckpt.canon_of((t["pair_id"], "judge1p", stage, ci, model_id, c_hash,
                                t["gold_hash"], ph))
            if st.result is not None and st.result.get("status") in ("judged", "manual"):
                labs.append(int(st.result["label"]))
        if len(labs) == call_reps:
            n += 1
            k += int(len(set(labs)) > 1)
        else:
            incomplete += 1
    require(incomplete == 0, f"[{stage}] 미완주 {incomplete}쌍 — θ 판정 금지")
    theta = wilson_upper(k, n)
    print(f"[{stage}] 완주 {n}쌍 · 비균일 {k} · 불일치율 {k/n if n else 0:.4f} · "
          f"Wilson 상한 θ = {theta:.4f} → {'단일 호출 유지' if theta <= 0.03 else '다수결 전환(§3.3)'}")
    return theta


MANUAL_THRESHOLD = 0.005


def blind_id_of(key: tuple) -> str:
    import hashlib
    return hashlib.sha256("|".join(str(x) for x in key).encode("utf-8")).hexdigest()


def _current_key_filter(cfg: dict, stage: str, judge_id: str):
    prompt_t = STAGE_PROMPTS[stage] or resolve_final_prompt(cfg)
    model_id = cfg["judge"]["judge1_model"] if judge_id == "judge1p" else cfg["judge"].get("judge2_model")
    return (model_id, cfg_hash_for(cfg, judge_id), prompt_hash(prompt_t))


def _manual_pending(cfg: dict, live: bool):
    d = out_dir(cfg, live)
    gold_main, gold_pilot = {}, {}
    mm = d / "pair_manifest.csv"
    if mm.exists():
        m = pd.read_csv(mm)
        gold_main = dict(zip(m["pair_id"], m["gold_hash"]))
    try:
        pm = build_pilot_manifest(cfg)
        gold_pilot = dict(zip(pm["pair_id"], pm["gold_hash"]))
    except (GateError, FileNotFoundError):
        pass
    meta_p = _meta_path(cfg, live)
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    pend = []
    for p in sorted(d.glob("checkpoint_*.jsonl")):
        parts = p.stem.split("_")          # checkpoint_{stage}_{judge}
        if len(parts) != 3:
            continue
        stage, judge_id = parts[1], parts[2]
        if stage not in STAGE_PROMPTS:
            continue
        if f"{stage}_{judge_id}" not in meta:
            continue
        reps = int(meta[f"{stage}_{judge_id}"])
        model_id, c_hash, p_hash = _current_key_filter(cfg, stage, judge_id)
        gold_of = gold_pilot if stage in PILOT_STAGES else gold_main
        ck = Checkpoint(p)
        for k in sorted(ck.pending_parse_fail()):
            if (k[1] == judge_id and k[2] == stage and 1 <= int(k[3]) <= reps
                    and k[4] == model_id and k[5] == c_hash and k[7] == p_hash
                    and gold_of.get(k[0]) == k[6]):
                pend.append((p.name, k))
    return pend


def manual_list(cfg: dict, live: bool, worksheet: bool = False):
    pend = _manual_pending(cfg, live)
    if not pend:
        print("잔존 parse_fail 없음")
        return
    d = out_dir(cfg, live)
    main_man = pd.read_csv(d / "pair_manifest.csv") if (d / "pair_manifest.csv").exists()         else pd.DataFrame(columns=["pair_id", "gold_legal_basis", "pred"])
    pilot_man = build_pilot_manifest(cfg)
    lookup = {**{r["pair_id"]: (r["gold_legal_basis"], r["pred"])
                 for _, r in main_man.iterrows()},
              **{r["pair_id"]: (r["gold_legal_basis"], r["pred"])
                 for _, r in pilot_man.iterrows()}}
    from collections import defaultdict
    by_uni = defaultdict(set)
    for _f, k in pend:
        uni = "pilot" if k[2] in PILOT_STAGES else "main"
        by_uni[uni].add(k[0])
    denom = {"main": max(len(main_man), 1), "pilot": max(len(pilot_man), 1)}
    for uni, ids in by_uni.items():
        frac = len(ids) / denom[uni]
        if frac > MANUAL_THRESHOLD:
            print(f"★규모 게이트[{uni}]: 잔존 {len(ids)}쌍 = {frac:.2%} > 0.5% — "
                  f"절차 재설계 후 사용자 결정 필요(§7-5). 워크시트 생성 중단.")
            return
    gp = lookup
    rows, mapping = [], []
    for fname, k in pend:
        bid = blind_id_of(k)
        g, pr = gp.get(k[0], ("?", "?"))
        rows.append({"blind_id": bid, "gold": g, "pred": pr, "label(0/1)": ""})
        mapping.append({"blind_id": bid, "file": fname, **dict(zip(KEY_FIELDS, k))})
    if worksheet:
        pd.DataFrame(rows).to_csv(d / "manual_worksheet.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(mapping).to_csv(d / "manual_mapping.csv", index=False, encoding="utf-8-sig")
        print(f"워크시트 {len(rows)}건 → manual_worksheet.csv (판정 후 manual-set --blind-id)")
    else:
        for r in rows:
            print(f"[{r['blind_id']}] gold: {r['gold']}\n     pred: {r['pred']}")
        summary = " · ".join(f"{u}: {len(ids)}/{denom[u]}" for u, ids in by_uni.items())
        print(f"총 {len(rows)}건 ({summary})")


def manual_set(cfg: dict, live: bool, blind_id: str, label: int, note: str):
    d = out_dir(cfg, live)
    lock = RunLock(d)
    try:
        check_lock(cfg, live)
        pend = _manual_pending(cfg, live)
        matches = [(f, k) for f, k in pend if blind_id_of(k) == blind_id]
        require(len(matches) == 1,
                f"blind_id {blind_id}: 현행 pending에서 미발견(이미 해소·구성 변경) — manual-list 재실행")
        fname, key = matches[0]
        by_uni = {}
        for _f, k in pend:
            uni = "pilot" if k[2] in PILOT_STAGES else "main"
            by_uni.setdefault(uni, set()).add(k[0])
        mm = pd.read_csv(d / "pair_manifest.csv") if (d / "pair_manifest.csv").exists() else []
        try:
            n_pilot = len(build_pilot_manifest(cfg))
        except (GateError, FileNotFoundError):
            n_pilot = 1
        denom = {"main": max(len(mm), 1), "pilot": max(n_pilot, 1)}
        for uni, ids in by_uni.items():
            require(len(ids) / denom[uni] <= MANUAL_THRESHOLD,
                    f"0.5% 게이트[{uni}] 초과 — 절차 재설계 후 사용자 결정(§7-5)")
        ck = Checkpoint(d / fname, repair=True)
        st = ck.canon_of(key)
        require(st.result is not None and st.result.get("status") == "parse_fail",
                f"blind_id {blind_id}: 현재 정본이 parse_fail이 아님")
        ck.append(_ev(key, "result", label=int(label), status="manual",
                      reason=f"manual:{note}", ts=time.time(), cost_settled=0.0,
                      operator="researcher"))
        print(f"blind_id {blind_id}: manual label={label} 기록({fname}) — 정본 교체(§7-2 ①)")
    finally:
        lock.release()


def _atomic_csv(df: pd.DataFrame, path: Path):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def export(cfg: dict, live: bool, call_reps: int | None = None, skip_judge2: bool = False):
    lock = RunLock(out_dir(cfg, live))
    try:
        return _export_locked(cfg, live, call_reps, skip_judge2)
    finally:
        lock.release()


def _export_locked(cfg: dict, live: bool, call_reps: int | None = None, skip_judge2: bool = False):
    call_reps = stage_reps(cfg, live, "main", "judge1p", call_reps)
    require_odd_reps(call_reps)
    check_lock(cfg, live)
    d0 = out_dir(cfg, live)
    (d0 / "export_meta.json").unlink(missing_ok=True)
    gate = input_gate(cfg)
    manifest = build_manifest(gate, cfg, live, write=False)
    prompt_t = resolve_final_prompt(cfg)
    p_hash = prompt_hash(prompt_t)
    j = cfg["judge"]
    prov = cfg.get("provenance", {})
    model1 = j["judge1_model"]
    c1 = cfg_hash_for(cfg, "judge1p")
    ck1 = Checkpoint(out_dir(cfg, live) / "checkpoint_main_judge1p.jsonl")
    has_j2 = bool(j.get("judge2_model")) and not skip_judge2
    ck2 = Checkpoint(out_dir(cfg, live) / "checkpoint_main_judge2.jsonl") if has_j2 else None
    c2 = cfg_hash_for(cfg, "judge2") if has_j2 else None
    reps_j2 = stage_reps(cfg, live, "main", "judge2", None) if has_j2 else 1

    recs, pf_pairs, j2_missing = [], [], []
    for p in manifest.to_dict("records"):
        base = {**p,
                "judge1p_model_id": model1, "judge1p_prompt_hash": p_hash,
                "judge1p_config_hash": c1,
                "gold_version": prov.get("gold_version", "pre_audit"),
                "matcher_version": prov.get("matcher_version", "v1")}
        if p["is_no_citation"]:
            rec = {**base, "judge1p_label": 0, "judge1p_status": "no_citation",
                   "label_source": "deterministic"}
            if has_j2:
                rec.update({"judge2_label": 0, "judge2_status": "no_citation",
                            "judge2_label_source": "deterministic", "judge2_votes": "",
                            "judge2_lawname_match": 0, "judge2_article_match": 0,
                            "judge2_diag_conflict": False,
                            "judge2_model_id": j["judge2_model"],
                            "judge2_prompt_hash": p_hash, "judge2_config_hash": c2})
            recs.append(rec)
            continue
        key1 = (p["pair_id"], "judge1p", "main", 1, model1, c1, p["gold_hash"], p_hash)
        agg = aggregate_label(ck1, key1, call_reps)
        if agg is None or agg["status"] == "parse_fail":
            pf_pairs.append(p["pair_id"])
            continue
        r, st = agg["result"], agg["state"]
        lm, am = r.get("diag_lawname_match"), r.get("diag_article_match")
        rec = {**base, "judge1p_label": agg["label"], "judge1p_status": agg["status"],
               "judge1p_reason": r.get("reason"), "judge1p_lawname_match": lm,
               "judge1p_article_match": am, "label_source": agg["source"],
               "votes": json.dumps(agg["votes"]) if agg["votes"] else "",
               "diag_conflict": (lm is not None and am is not None and
                                 agg["label"] != int(bool(lm and am))),
               "late_conflict": st.late_conflict, "manual_conflict": st.manual_conflict}
        if has_j2:
            key2 = (p["pair_id"], "judge2", "main", 1, j["judge2_model"], c2,
                    p["gold_hash"], p_hash)
            agg2 = aggregate_label(ck2, key2, reps_j2)
            if agg2 is None or agg2["status"] == "parse_fail":
                j2_missing.append(p["pair_id"])
            else:
                r2 = agg2["result"]
                lm2, am2 = r2.get("diag_lawname_match"), r2.get("diag_article_match")
                rec.update({"judge2_label": agg2["label"], "judge2_status": agg2["status"],
                            "judge2_label_source": agg2["source"],
                            "judge2_votes": json.dumps(agg2["votes"]) if agg2["votes"] else "",
                            "judge2_reason": r2.get("reason"),
                            "judge2_lawname_match": lm2, "judge2_article_match": am2,
                            "judge2_model_id": j["judge2_model"],
                            "judge2_prompt_hash": p_hash, "judge2_config_hash": c2,
                            "judge2_diag_conflict": (lm2 is not None and am2 is not None and
                                                     int(agg2["label"]) != int(bool(lm2 and am2)))})
        recs.append(rec)

    require(not pf_pairs,
            f"★hard gate: 현행 구성 미채점/parse_fail {len(pf_pairs)}쌍 — manual 해소 전 export 차단(§7-5)")
    require(not j2_missing or skip_judge2,
            f"judge2 미완주 {len(j2_missing)}쌍 — 완주 후 export하거나 --skip-judge2 명시(C2-M9)")

    pair_labels = pd.DataFrame(recs)
    d = out_dir(cfg, live)

    raw, qb, ox_answers = gate["raw"], gate["qb"], gate["ox_answers"]
    rows = raw.copy()
    rows["pred_norm"] = rows["parsed_legal_basis"].astype(str).str.strip()
    rows["n_citations"] = rows["pred_norm"].map(count_citations)
    rows["is_no_citation"] = rows["pred_norm"].map(is_no_citation)
    gold_map = dict(zip(qb["number"], qb["gold_legal_basis"]))
    rows["gold_legal_basis"] = rows["number"].map(gold_map)

    lab = pair_labels.rename(columns={"pred": "pred_norm"})[
        ["number", "pred_norm", "judge1p_label", "judge1p_status", "label_source"]]
    before = len(rows)
    merged = rows.merge(lab, on=["number", "pred_norm"], how="left", validate="many_to_one")
    require(len(merged) == before, "조인 행수 불변 위반")
    unmatched = merged[(merged["valid"] == True) & merged["judge1p_label"].isna()]  # noqa: E712
    require(len(unmatched) == 0, f"unmatched 유효행 {len(unmatched)}건")

    qb_ans = dict(zip(qb["number"], qb["answer"]))
    merged["gold_answer"] = [
        ox_answers.get(n) if f == "ox" else qb_ans.get(n)
        for n, f in zip(merged["number"], merged["format"])]
    merged["is_correct"] = [
        grade_answer(a, g) if v else 0
        for a, g, v in zip(merged["parsed_answer"], merged["gold_answer"], merged["valid"])]
    merged["is_grounded"] = merged["judge1p_label"].where(merged["valid"] == True)  # noqa: E712
    merged["grading_status"] = [
        "invalid_response" if not v else ("no_citation" if nc else s)
        for v, nc, s in zip(merged["valid"], merged["is_no_citation"], merged["judge1p_status"])]
    merged["knowledge_state"] = [
        knowledge_state(c, (None if pd.isna(g) else int(g)), v)
        for c, g, v in zip(merged["is_correct"], merged["is_grounded"], merged["valid"])]
    merged["is_degenerate_stratum"] = merged["category"].astype(str).str.contains("안전표지")

    graded = merged.drop(columns=["pred_norm"])
    _atomic_csv(manifest, d / "pair_manifest.csv")
    _atomic_csv(pair_labels, d / "pair_labels.csv")
    _atomic_csv(graded, d / "graded_rows.csv")
    marker = {"generation": text_hash(f"{time.time_ns()}|{os.getpid()}"),
              "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "call_reps": call_reps,
              "skip_judge2": skip_judge2,
              "files": {n: file_sha(d / n) for n in
                        ("pair_manifest.csv", "pair_labels.csv", "graded_rows.csv")},
              "rows": {"pair_labels": len(pair_labels), "graded_rows": len(graded)},
              "config_hash_j1": cfg["_config_hash_j1"]}
    tmpm = d / "export_meta.tmp"
    tmpm.write_text(json.dumps(marker, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmpm, d / "export_meta.json")
    print(f"export: pair_labels {len(pair_labels):,} · graded_rows {len(graded):,} → {d} "
          f"(세대 {marker['generation']} 커밋)")


def _lock_payload(cfg: dict) -> dict:
    raw_dir = ROOT / cfg["input"]["raw_dir"]
    return {
        "config_hash_j1": cfg["_config_hash_j1"],
        "config_hash_j2": cfg["_config_hash_j2"],
        "prompts": {"original": prompt_hash(ORIGINAL_PROMPT),
                    "n5": prompt_hash(N5_AMENDED_PROMPT),
                    "extended": prompt_hash(SCHEMA_EXTENDED_PROMPT)},
        "raw_files": {f.name: file_sha(f) for f in sorted(raw_dir.glob("*_responses_sorted.csv"))},
        "questionbank": file_sha(ROOT / cfg["input"]["questionbank"]),
        "ox_mapping": file_sha(ROOT / cfg["input"]["ox_mapping"]),
        "pilot_graded": file_sha(ROOT / cfg["input"].get(
            "pilot_graded", "results/preliminary/final_analysis_output/full_graded_results.csv")),
    }


def write_lock(cfg: dict, live: bool, relock: bool = False):
    lock = _lock_payload(cfg)
    path = out_dir(cfg, live) / "lock_manifest.json"
    if path.exists() and not relock:
        prev = json.loads(path.read_text(encoding="utf-8"))
        prev.pop("_meta", None)
        require(prev == lock, "★lock 불일치 — 입력·프롬프트·config 변경 감지. 의도된 변경이면 --relock")
        return
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                         capture_output=True, text=True).stdout.strip()
    lock["_meta"] = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_commit": git}
    path.write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"lock 기록: {path}")


def check_lock(cfg: dict, live: bool):
    path = out_dir(cfg, live) / "lock_manifest.json"
    require(path.exists(), "lock_manifest.json 부재 — run이 선행돼야 verify/export 가능")
    prev = json.loads(path.read_text(encoding="utf-8"))
    prev.pop("_meta", None)
    require(prev == _lock_payload(cfg),
            "★lock 불일치 — 입력·프롬프트·config가 실행 시점과 다름(verify/export 차단)")


def _odd(v: str) -> int:
    n = int(v)
    if n < 1 or n % 2 == 0:
        raise argparse.ArgumentTypeError("양의 홀수만 허용")
    return n


def main():
    ap = argparse.ArgumentParser(description="EXP-M 채점 러너 (spec v1.0 · C1·C2 반영)")
    ap.add_argument("--config", default="expm_grading_config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gate")
    pr = sub.add_parser("run")
    pr.add_argument("--stage", required=True, choices=list(STAGE_PROMPTS))
    pr.add_argument("--judge", default="judge1p", choices=["judge1p", "judge2"])
    pr.add_argument("--mock", action="store_true")
    pr.add_argument("--live", action="store_true")
    pr.add_argument("--i-confirm-cost", action="store_true")
    pr.add_argument("--sample", type=int, default=0)
    pr.add_argument("--call-reps", type=_odd, default=1)
    pr.add_argument("--cost-cap", type=float, default=0.0)
    pr.add_argument("--relock", action="store_true")
    pr.add_argument("--force-unlock", action="store_true")
    pv = sub.add_parser("verify")
    pv.add_argument("--stage", required=True)
    pv.add_argument("--judge", default="judge1p")
    pv.add_argument("--live", action="store_true")
    pv.add_argument("--sample", type=int, default=0)
    pv.add_argument("--call-reps", type=_odd, default=None)
    pc = sub.add_parser("compare")
    pc.add_argument("--stage-a", required=True)
    pc.add_argument("--stage-b", required=True)
    pc.add_argument("--live", action="store_true")
    pc.add_argument("--allow-partial", action="store_true")
    pt = sub.add_parser("theta")
    pt.add_argument("--stage", required=True, choices=list(SAMPLED_STAGES))
    pt.add_argument("--live", action="store_true")
    pm = sub.add_parser("manual-list")
    pm.add_argument("--live", action="store_true")
    pm.add_argument("--worksheet", action="store_true")
    ps = sub.add_parser("manual-set")
    ps.add_argument("--live", action="store_true")
    ps.add_argument("--blind-id", type=str, required=True)
    ps.add_argument("--label", type=int, required=True, choices=[0, 1])
    ps.add_argument("--note", default="")
    pe = sub.add_parser("export")
    pe.add_argument("--live", action="store_true")
    pe.add_argument("--call-reps", type=_odd, default=None)
    pe.add_argument("--skip-judge2", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    live = getattr(args, "live", False)
    if args.cmd == "gate":
        print("입력 게이트 전건 통과:", input_gate(cfg)["summary"])
    elif args.cmd == "run":
        lock = RunLock(out_dir(cfg, live), force=args.force_unlock)
        try:
            write_lock(cfg, live, relock=args.relock)
            ok = asyncio.run(run_stage(cfg, args.stage, live, args.mock,
                                       args.i_confirm_cost, args.judge,
                                       args.sample, args.call_reps, args.cost_cap))
            sys.exit(0 if ok else 2)
        finally:
            lock.release()
    elif args.cmd == "verify":
        sys.exit(0 if verify_stage(cfg, args.stage, live, args.judge,
                                   args.sample, args.call_reps) else 1)
    elif args.cmd == "compare":
        compare_stages(cfg, args.stage_a, args.stage_b, live, args.allow_partial)
    elif args.cmd == "theta":
        stability_theta(cfg, args.stage, live)
    elif args.cmd == "manual-list":
        manual_list(cfg, live, args.worksheet)
    elif args.cmd == "manual-set":
        manual_set(cfg, live, args.blind_id, args.label, args.note)
    elif args.cmd == "export":
        export(cfg, live, args.call_reps, args.skip_judge2)


if __name__ == "__main__":
    main()
