from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

GRADED_MAIN = ROOT / "results" / "expm_grading" / "live" / "graded_rows.csv"
OX_MAPPING = ROOT / "results" / "expm_prep" / "ox_resolved_mapping.csv"

ROB1_ARMS = {
    "arm1": ROOT / "results" / "expm_grading_rob1_arm1" / "live" / "graded_rows.csv",
    "arm2": ROOT / "results" / "expm_grading_rob1_arm2" / "live" / "graded_rows.csv",
    "armC": ROOT / "results" / "expm_grading_rob1_armC" / "live" / "graded_rows.csv",
    "armF": ROOT / "results" / "expm_grading_rob1_armF" / "live" / "graded_rows.csv",
}

ROB1_ARM_DESC = {
    "arm1": "no provision (internal knowledge only)",
    "arm2": "gold + 3 nearest same-chapter articles (high-precision provisioning)",
    "armC": "entire chapter containing gold (mean 26.4 articles)",
    "armF": "full statute body (192 articles)",
}

OUT_DIR = ROOT / "results" / "expm" / "analysis"
TABLE_DIR = OUT_DIR / "tables"

FRAME_MAIN = "main_eval_frame = 558 (choice)"
FRAME_PAIRED = "paired_frame = 356 (choice↔OX)"
FRAME_ROB1 = "rob1_frame = 233 (legal-gold items)"

LABEL_PLAN = "plan v1.1"
LABEL_EXTENSION = "plan-extension (pre-result, estimation-only)"
LABEL_EXPLORATORY = "exploratory"
LABEL_ROB1 = "ROB-1 pre-registration (items/ROB-1 §4·§7)"


def ensure_dirs() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
