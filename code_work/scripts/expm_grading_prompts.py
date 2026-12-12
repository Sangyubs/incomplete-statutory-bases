# -*- coding: utf-8 -*-
import hashlib
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from code_work.scripts.prompts import LEAGAL_BASIS_MATCHING_PROMPT

_ANCHOR_FINAL_RULE = "- **최종 판정**:"
_ANCHOR_TASK_START = "## [과제 시작]"
_ANCHOR_OUTPUT_FMT = "## [출력 형식]"
_ANCHOR_OUTPUT_END = "## [판정 예시]"

N5_CRITERION = """- **부분 집합 인용**: '정답 법규'가 단일이고 '모델 답변 법규'가 2개 이상인 경우,
  그중 하나가 '정답 법규'와 일치하면 '일치'로 판정합니다. 추가로 제시된 다른
  법규의 존재는 판정에 영향을 주지 않습니다.
"""

N5_EXAMPLE = """### 예시 4 (단일 정답 + 복수 제시)
- **정답 법규**: `도로교통법 제27조`
- **모델 답변 법규**: `도로교통법 제27조, 도로교통법 시행규칙 별표2`
- **올바른 JSON 출력**:
    ```json
    {{
      "reason": "정답 법규('제27조')가 모델 답변에 포함되어 있으므로 일치. 추가 제시된 법규는 판정에 영향을 주지 않음.",
      "judgment": 1
    }}
    ```
---

"""

_EXTENDED_OUTPUT_BLOCK = """## [출력 형식]
- `lawname_match` 필드: '법령명' 기준의 일치 여부를 숫자 `1`(일치) 또는 `0`(불일치)으로 표기합니다.
- `article_match` 필드: '조항 번호' 기준의 일치 여부를 숫자 `1`(일치) 또는 `0`(불일치)으로 표기합니다.
- `reason` 필드: 왜 그렇게 판단했는지, [채점 기준]에 근거한 핵심 이유를 간략히 서술합니다.
- `judgment` 필드: **최종 판정** 결과를 숫자 `1`(일치) 또는 `0`(불일치)으로 표기합니다.
- 최종 판정의 권위는 `judgment` 필드에만 있습니다. 4개 필드를 모두 포함해 출력하십시오.
- 아래 [판정 예시]의 JSON에는 `lawname_match`·`article_match`가 생략되어 있으나,
  실제 출력에는 반드시 두 필드를 포함해야 합니다.

"""


def _insert_before(base: str, anchor: str, insertion: str, label: str) -> str:
    n = base.count(anchor)
    if n != 1:
        raise ValueError(f"프롬프트 앵커 무결성 실패({label}): '{anchor}' {n}회 등장(기대 1회)")
    return base.replace(anchor, insertion + anchor)


def _replace_block(base: str, start: str, end: str, replacement: str, label: str) -> str:
    for a in (start, end):
        if base.count(a) != 1:
            raise ValueError(f"프롬프트 앵커 무결성 실패({label}): '{a}'")
    i, j = base.index(start), base.index(end)
    if not i < j:
        raise ValueError(f"프롬프트 앵커 순서 오류({label})")
    return base[:i] + replacement + base[j:]


def build_n5_amended() -> str:
    p = _insert_before(LEAGAL_BASIS_MATCHING_PROMPT, _ANCHOR_FINAL_RULE, N5_CRITERION, "N5 기준")
    p = _insert_before(p, _ANCHOR_TASK_START, N5_EXAMPLE, "N5 예시4")
    return p


def build_schema_extended() -> str:
    return _replace_block(build_n5_amended(), _ANCHOR_OUTPUT_FMT, _ANCHOR_OUTPUT_END,
                          _EXTENDED_OUTPUT_BLOCK, "스키마 확장")


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


ORIGINAL_PROMPT = LEAGAL_BASIS_MATCHING_PROMPT
N5_AMENDED_PROMPT = build_n5_amended()
SCHEMA_EXTENDED_PROMPT = build_schema_extended()

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for name, p in [("original", ORIGINAL_PROMPT), ("n5", N5_AMENDED_PROMPT),
                    ("ext", SCHEMA_EXTENDED_PROMPT)]:
        print(f"{name}: hash={prompt_hash(p)} len={len(p)}")
