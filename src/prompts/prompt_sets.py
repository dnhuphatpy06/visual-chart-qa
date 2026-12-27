"""Gom prompt theo ngôn ngữ (vi | en) thành một `PromptSet` dùng chung cho mọi hệ thống.

ChartAgent, ReAct (ablation), baseline và orchestrator đều lấy prompt qua `get_prompts(lang)` để
đảm bảo cùng một thí nghiệm dùng cùng một bộ prompt, và để notebook in ra đúng prompt đã dùng.

Usage:
    from src.prompts.prompt_sets import get_prompts
    p = get_prompts("en")
    print(p.system_prompt)
    print(p.metadata_extraction)
    print(p.baseline("cot").format(query="..."))
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from src.prompts import agent_prompt as ap
from src.prompts import metadata_prompt as mp
from src.prompts import react_prompt as rp
from src.prompts.baseline_prompt import get_baseline_prompt
from src.prompts.icl_examples import retrieve_icl_example


@dataclass(frozen=True)
class PromptSet:
    """Bộ prompt của một ngôn ngữ.

    Attributes:
        lang: "en" | "vi".
        system_prompt: System prompt của ChartAgent (N.1.1).
        metadata_extraction: Prompt trích metadata (N.1.3, có gợi ý tên loại biểu đồ).
        question_type: Mẫu prompt phân loại câu hỏi (chứa "{query}").
        obs_no_code: Quan sát khi phản hồi không có khối code.
        obs_truncated: Quan sát khi phản hồi bị cắt ở giới hạn token nên không chạy được gì.
        obs_truncated_note: Ghi thêm khi chỉ chạy được phần đầu của khối code bị cắt.
        obs_repeated: Ghi thêm khi model chạy lại code đã chạy ở một bước trước đó.
        force_answer: Yêu cầu chốt đáp án khi hết số bước hoặc không còn tiến triển.
        react_force_answer: Như trên cho ReAct (ablation).
        react_obs_no_action: Quan sát ReAct khi không có Action.
        chart_type_only: Prompt chỉ hỏi `chart_type` (gọi lại một lần khi JSON metadata thiếu trường này).
        classify: Prompt phân loại ngắn (chỉ `chart_type` + `annotation_type`), dùng khi bật tách lời gọi.
        metadata_given_class: Hàm `(chart_type, annotation_type) -> prompt` metadata cho lượt 2 của chế độ tách lời gọi.
        area_vs_stacked: Prompt lượt phân biệt area <-> bar_stacked (bật bằng `agent.disambiguate_area_stacked`).
        metadata_read: Prompt lượt 1 của chế độ hai lượt (đọc tiêu đề, chú giải, trục).
        metadata_type: Hàm `(thông tin lượt 1 | None) -> prompt` phân loại biểu đồ ở lượt 2.
        axis_repair: Hàm `(chart_type, issues, check_type) -> prompt` hỏi lại thông tin trục (bật bằng `agent.metadata_repair_rounds`).
    """

    lang: str
    system_prompt: str
    metadata_extraction: str
    question_type: str
    obs_no_code: str
    obs_truncated: str
    obs_truncated_note: str
    obs_repeated: str
    force_answer: str
    react_force_answer: str
    react_obs_no_action: str
    chart_type_only: str = ""
    classify: str = ""
    metadata_given_class: Callable[[str, str], str] | None = None
    area_vs_stacked: str = ""
    axis_repair: Callable[[str, list[dict[str, str]], bool], str] | None = None
    metadata_read: str = ""
    metadata_type: Callable[[dict | None], str] | None = None

    @property
    def baseline_zeroshot(self) -> str:
        """Prompt zero-shot (N.2.1)."""
        return get_baseline_prompt("zeroshot", self.lang)

    @property
    def baseline_cot(self) -> str:
        """Prompt CoT (N.2.2)."""
        return get_baseline_prompt("cot", self.lang)

    def baseline(self, style: str) -> str:
        """Prompt baseline theo kiểu.

        Args:
            style: "zeroshot" | "cot" | "chart_specific".

        Returns:
            Mẫu prompt chứa "{query}".
        """
        return get_baseline_prompt(style, self.lang)

    def retrieve_icl(self, chart_type: str | None) -> str:
        """Ví dụ ICL theo loại biểu đồ.

        Args:
            chart_type: Loại biểu đồ.

        Returns:
            Khối ICL (có thể rỗng).
        """
        return retrieve_icl_example(chart_type, self.lang)

    def agent_user_prompt(self, **kwargs) -> str:
        """Khối user đầu tiên của ChartAgent (xem `agent_prompt.build_agent_user_prompt`).

        Args:
            **kwargs: query, metadata_json, chart_type, toolset, tool_definitions, use_icl, include_chart_type_guide.

        Returns:
            Prompt.
        """
        return ap.build_agent_user_prompt(lang=self.lang, **kwargs)

    def observation(self, stdout: str, n_images: int, error: str | None, images_attached: bool = True) -> str:
        """OBSERVATION của ChartAgent.

        Args:
            stdout: Kết quả in.
            n_images: Số ảnh trung gian.
            error: Lỗi (None nếu thành công).
            images_attached: Ảnh có được gửi kèm không.

        Returns:
            Chuỗi quan sát.
        """
        return ap.build_observation(self.lang, stdout, n_images, error, images_attached)

    def react_user_prompt(self, query: str, toolset: str) -> str:
        """Khối user đầu tiên của ReAct ablation.

        Args:
            query: Câu hỏi.
            toolset: "none" | "basic".

        Returns:
            Prompt.
        """
        return rp.build_react_prompt(query, toolset, self.lang)

    def react_observation(self, stdout: str, n_images: int, error: str | None) -> str:
        """Observation của ReAct ablation.

        Args:
            stdout: Kết quả in.
            n_images: Số ảnh.
            error: Lỗi.

        Returns:
            Chuỗi quan sát.
        """
        return rp.react_observation(stdout, n_images, error, self.lang)


_PROMPT_SETS = {
    "en": PromptSet(
        lang="en",
        system_prompt=ap.SYSTEM_PROMPT_EN,
        metadata_extraction=mp.build_metadata_prompt("en"),
        metadata_read=mp.build_metadata_read_prompt("en"),
        metadata_type=lambda info: mp.build_metadata_type_prompt("en", info),
        question_type=mp.QUESTION_TYPE_PROMPT_TEMPLATE_EN,
        obs_no_code=ap.OBS_NO_CODE_EN,
        obs_truncated=ap.OBS_TRUNCATED_EN,
        obs_truncated_note=ap.OBS_TRUNCATED_NOTE_EN,
        obs_repeated=ap.OBS_REPEATED_EN,
        force_answer=ap.FORCE_ANSWER_EN,
        react_force_answer=rp.REACT_FORCE_ANSWER_EN,
        react_obs_no_action=rp.REACT_OBS_NO_ACTION_EN,
        chart_type_only=mp.build_chart_type_prompt("en"),
        classify=mp.build_classification_prompt("en"),
        metadata_given_class=lambda ct, an: mp.build_metadata_given_class_prompt("en", ct, an),
        area_vs_stacked=mp.build_area_stacked_prompt("en"),
        axis_repair=lambda ct, issues, check: mp.build_axis_repair_prompt("en", ct, issues, check),
    ),
    "vi": PromptSet(
        lang="vi",
        system_prompt=ap.SYSTEM_PROMPT_VI,
        metadata_extraction=mp.build_metadata_prompt("vi"),
        metadata_read=mp.build_metadata_read_prompt("vi"),
        metadata_type=lambda info: mp.build_metadata_type_prompt("vi", info),
        question_type=mp.QUESTION_TYPE_PROMPT_TEMPLATE_VI,
        obs_no_code=ap.OBS_NO_CODE_VI,
        obs_truncated=ap.OBS_TRUNCATED_VI,
        obs_truncated_note=ap.OBS_TRUNCATED_NOTE_VI,
        obs_repeated=ap.OBS_REPEATED_VI,
        force_answer=ap.FORCE_ANSWER_VI,
        react_force_answer=rp.REACT_FORCE_ANSWER_VI,
        react_obs_no_action=rp.REACT_OBS_NO_ACTION_VI,
        chart_type_only=mp.build_chart_type_prompt("vi"),
        classify=mp.build_classification_prompt("vi"),
        metadata_given_class=lambda ct, an: mp.build_metadata_given_class_prompt("vi", ct, an),
        area_vs_stacked=mp.build_area_stacked_prompt("vi"),
        axis_repair=lambda ct, issues, check: mp.build_axis_repair_prompt("vi", ct, issues, check),
    ),
}


def get_prompts(lang: str = "en") -> PromptSet:
    """Lấy bộ prompt theo ngôn ngữ.

    Args:
        lang: "en" (theo paper, cho ChartX/ChartBench) | "vi" (dữ liệu tiếng Việt).

    Returns:
        PromptSet.

    Raises:
        ValueError: Ngôn ngữ không hỗ trợ.
    """
    try:
        return _PROMPT_SETS[lang]
    except KeyError:
        raise ValueError(f"Ngôn ngữ prompt không hỗ trợ: {lang!r} (chọn: {sorted(_PROMPT_SETS)})") from None


__all__ = ["PromptSet", "get_prompts"]
