# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from code_work.scripts.expm_citation_multiplicity_check import count_citations  # noqa: E402

KEY_FIELDS = ("pair_id", "judge_id", "stage", "call_idx",
              "model_id", "config_hash", "gold_hash", "prompt_hash")

NO_CITATION_TOKENS = {"없음", "없다", "none", "n/a", "해당없음", "해당 없음"}


def normalize_answer(answer_str: Any) -> str:
    if not isinstance(answer_str, str) or answer_str.strip() == "":
        return ""
    parts = sorted(part.strip() for part in answer_str.split(","))
    return ",".join(parts)


def grade_answer(pred: Any, gold: Any) -> int:
    p = normalize_answer(str(pred).upper() if pred is not None else "")
    g = normalize_answer(str(gold).upper() if gold is not None else "")
    return int(p != "" and p == g)


def is_no_citation(pred_basis: Any) -> bool:
    if not isinstance(pred_basis, str):
        return False
    s = pred_basis.strip().lower().rstrip(".")
    if s in NO_CITATION_TOKENS:
        return True
    return False


def validate_judgment(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value in (0, 1):
        return value
    if isinstance(value, str) and value.strip() in ("0", "1"):
        return int(value.strip())
    return None


def validate_diag(value: Any) -> Optional[int]:
    return validate_judgment(value)


@dataclass(frozen=True)
class CanonState:
    result: Optional[dict]
    superseded: tuple
    late_conflict: bool
    manual_conflict: bool
    cost_settled: float


def _is_success(ev: dict) -> bool:
    return ev.get("event") == "result" and validate_judgment(ev.get("label")) is not None \
        and ev.get("status") in ("judged", "majority")


def _is_manual(ev: dict) -> bool:
    return ev.get("event") == "result" and ev.get("status") == "manual" \
        and validate_judgment(ev.get("label")) is not None


def _is_parse_fail(ev: dict) -> bool:
    return ev.get("event") == "result" and ev.get("status") == "parse_fail"


def canon(events: Iterable[dict]) -> CanonState:
    evs = [e for e in events if e.get("event") == "result"]
    cost = sum(float(e.get("cost_settled") or 0.0) for e in evs)

    if not evs:
        return CanonState(result=None, superseded=(), late_conflict=False,
                          manual_conflict=False, cost_settled=cost)

    manuals = [e for e in evs if _is_manual(e)]
    successes = [e for e in evs if _is_success(e)]
    fails = [e for e in evs if _is_parse_fail(e)]

    if manuals:
        chosen = manuals[-1]
    elif successes:
        chosen = successes[0]
    elif fails:
        chosen = fails[-1]
    else:
        return CanonState(result=None, superseded=tuple(evs), late_conflict=False,
                          manual_conflict=False, cost_settled=cost)

    superseded = tuple(e for e in evs if e is not chosen)
    labels = {validate_judgment(e.get("label")) for e in successes}
    late_conflict = len(labels) > 1
    manual_conflict = bool(manuals and successes and
                           validate_judgment(manuals[-1].get("label")) not in
                           ({validate_judgment(successes[0].get("label"))}))
    return CanonState(result=chosen, superseded=superseded, late_conflict=late_conflict,
                      manual_conflict=manual_conflict, cost_settled=cost)


def is_complete(events: Iterable[dict]) -> bool:
    return canon(events).result is not None


def key_of(ev: dict) -> tuple:
    return tuple(ev.get(k) for k in KEY_FIELDS)


def build_pair_frame(valid_rows, gold_map: dict) -> list[dict]:
    groups: dict[tuple, dict] = {}
    for r in valid_rows:
        pred = str(r.get("parsed_legal_basis") or "").strip()
        k = (r["number"], pred)
        g = groups.setdefault(k, {"n_rows": 0, "models": set()})
        g["n_rows"] += 1
        g["models"].add(r.get("model"))

    pairs = []
    for (number, pred), g in sorted(groups.items(),
                                    key=lambda kv: (str(kv[0][0]), kv[0][1])):
        gold = gold_map.get(number, "")
        pairs.append({
            "pair_id": f"P{number}-{text_hash(pred)}",
            "number": number,
            "pred": pred,
            "gold_legal_basis": gold,
            "gold_hash": text_hash(str(gold)),
            "n_rows": g["n_rows"],
            "n_models": len(g["models"]),
            "n_citations": count_citations(pred),
            "is_no_citation": is_no_citation(pred),
        })
    return pairs


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def knowledge_state(is_correct: Optional[int], is_grounded: Optional[int],
                    valid: bool) -> str:
    if not valid:
        return "B2"
    c = 1 if is_correct == 1 else 0
    g = 1 if is_grounded == 1 else 0
    return {(1, 1): "A1", (1, 0): "A2", (0, 1): "B1", (0, 0): "B2"}[(c, g)]
