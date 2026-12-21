"""Toàn bộ prompt của dự án (Appendix N của paper + phần bổ sung của đồ án).

| File                    | Nội dung                                                                   |
|-------------------------|----------------------------------------------------------------------------|
| agent_prompt.py         | N.1.1 system prompt, khối user N.1, OBSERVATION                            |
| tool_definitions.py     | N.1.2 định nghĩa 16 tool (+ crop/zoom), lọc theo họ biểu đồ                |
| metadata_prompt.py      | N.1.3 trích metadata, phân loại câu hỏi numeric/qualitative                |
| icl_examples.py         | N.1.4 ví dụ ICL theo loại biểu đồ + hướng dẫn tự kiểm chứng/fallback        |
| chart_types.py          | Danh mục loại biểu đồ: mô tả, chiến lược, chuẩn hóa tên (bổ sung)           |
| baseline_prompt.py      | N.2.1 zero-shot, N.2.2 CoT, N.2.4 tabular, prompt cho model chart-specific  |
| react_prompt.py         | N.2.3 ReAct cho ablation (không tool / crop-zoom)                           |
| evaluation_prompt.py    | N.3.1 chuẩn hóa, N.3.2 LLM-judge, N.4.1/N.4.2 độ phức tạp                   |
| answer_parsing.py       | Tách đáp án, code, thought, FALLBACK, JSON                                  |
| prompt_sets.py          | Gom theo ngôn ngữ: get_prompts("en" | "vi")                                 |

Usage:
    from src.prompts import get_prompts, extract_final_answer
    p = get_prompts("en"); print(p.system_prompt)
"""

from src.prompts.answer_parsing import (
    detect_fallback,
    extract_final_answer,
    extract_python_code,
    extract_thought,
    parse_json_object,
)
from src.prompts.chart_types import canonicalize_chart_type, chart_family, get_chart_type_info
from src.prompts.prompt_sets import PromptSet, get_prompts

__all__ = [
    "PromptSet",
    "canonicalize_chart_type",
    "chart_family",
    "detect_fallback",
    "extract_final_answer",
    "extract_python_code",
    "extract_thought",
    "get_chart_type_info",
    "get_prompts",
    "parse_json_object",
]
