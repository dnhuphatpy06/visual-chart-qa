"""Prompt ReAct (Appendix N.2.3) cho hai ablation của paper (mục 5.4):

- E4 "ReAct không tool": model suy luận Thought/Action/Observation; Action là code Python thuần
  (tính toán số học trên giá trị model tự ước lượng từ ảnh), không có công cụ thị giác.
- E5 "ReAct + tool ảnh cơ bản": như trên nhưng có `crop` / `zoom` để model phóng to vùng ảnh và nhìn lại.

Paper chỉ in prompt N.2.3 dạng khái quát ("invoke actions (e.g., tool calls or code) when helpful");
đồ án cụ thể hóa: Action là MỘT khối ```python``` được thực thi thật, Observation do hệ thống trả về
(stdout + ảnh do display()), và kết thúc bằng "Final Answer: ...". Khác ChartAgent: KHÔNG có metadata,
smart routing, ICL theo loại biểu đồ, tool chuyên biệt hay fallback.

Usage:
    from src.prompts.react_prompt import build_react_prompt
    print(build_react_prompt("What is the value of A?", toolset="basic", lang="en"))
"""

from __future__ import annotations

from src.prompts.tool_definitions import render_tool_definitions

REACT_INSTRUCTION_EN = """Instruction:
You are a data analyst skilled at analyzing chart data. Your task is to analyze the provided chart and answer the user's question. Carefully examine the chart, reason step by step, and invoke actions (e.g., tool calls or code) when helpful. Follow this exact format:
Thought: ...
Action: ...
Observation: ...
(repeat Thought/Action/Observation as needed)
Final Answer: ...
If no action is needed, go directly to Final Answer."""

REACT_INSTRUCTION_VI = """Hướng dẫn:
Bạn là chuyên gia phân tích dữ liệu giỏi đọc biểu đồ. Nhiệm vụ của bạn là phân tích biểu đồ được cung cấp và trả lời câu hỏi của người dùng. Hãy quan sát kỹ biểu đồ, suy luận từng bước và thực hiện hành động (vd gọi tool hoặc chạy code) khi hữu ích. Tuân thủ đúng định dạng:
Thought: ...
Action: ...
Observation: ...
(lặp lại Thought/Action/Observation khi cần)
Final Answer: ...
Nếu không cần hành động, đi thẳng tới Final Answer."""

_ACTION_RULES_EN = {
    "none": """Action rules:
- An Action is ONE ```python``` code block that is executed for you; use it for arithmetic on values you read from the chart (no image-processing tools are available).
- Stop after the Action: the system returns the Observation (printed output). Do not write the Observation yourself.
- The final line must be: Final Answer: <single word, number or short phrase>""",
    "basic": """Action rules:
- An Action is ONE ```python``` code block that is executed for you. The chart is ALREADY loaded in the Python variable `chart_image` (PIL Image) — do NOT call `Image.open(...)`! Use `chart_image.size` if you need `(width, height)`.
- The image tools below are pre-loaded; call display(img) to look at a cropped/zoomed region (it is attached to the Observation).
- Stop after the Action: the system returns the Observation. Do not write the Observation yourself.
- The final line must be: Final Answer: <single word, number or short phrase>""",
}

_ACTION_RULES_VI = {
    "none": """Quy tắc Action:
- Mỗi Action là MỘT khối ```python``` sẽ được thực thi; dùng để tính toán trên các giá trị bạn đọc từ biểu đồ (không có tool xử lý ảnh).
- Dừng sau Action: hệ thống sẽ trả Observation (kết quả in ra). Không tự viết Observation.
- Dòng cuối phải là: Final Answer: <một từ, con số hoặc cụm từ ngắn>""",
    "basic": """Quy tắc Action:
- Mỗi Action là MỘT khối ```python``` sẽ được thực thi. Biểu đồ ĐÃ được nạp sẵn trong biến Python `chart_image` (ảnh PIL) — KHÔNG gọi `Image.open(...)`! Dùng `chart_image.size` nếu cần `(width, height)`.
- Các tool ảnh bên dưới đã được nạp sẵn; gọi display(img) để xem vùng đã cắt/phóng to (ảnh được gửi kèm Observation).
- Dừng sau Action: hệ thống sẽ trả Observation. Không tự viết Observation.
- Dòng cuối phải là: Final Answer: <một từ, con số hoặc cụm từ ngắn>""",
}

REACT_OBS_SUCCESS_EN = (
    "Observation: {stdout}{image_note}\n"
    "Continue with the next Thought and Action, or if you have the answer, reply ONLY with "
    "Final Answer: <answer> (without a code block)."
)
REACT_OBS_SUCCESS_VI = (
    "Observation: {stdout}{image_note}\n"
    "Tiếp tục Thought và Action tiếp theo, hoặc nếu đã có đáp án, chỉ trả lời "
    "Final Answer: <đáp án> (không kèm khối code)."
)
REACT_OBS_IMAGE_NOTE_EN = "\n({n} image(s) attached.)"
REACT_OBS_IMAGE_NOTE_VI = "\n(Đính kèm {n} ảnh.)"
REACT_OBS_ERROR_EN = "Observation: Error: {error}"
REACT_OBS_ERROR_VI = "Observation: Lỗi: {error}"
REACT_OBS_NO_ACTION_EN = "Observation: No ```python``` Action was found. Continue with Thought/Action, or give the Final Answer."
REACT_OBS_NO_ACTION_VI = "Observation: Không thấy Action ```python```. Hãy tiếp tục Thought/Action hoặc đưa ra Final Answer."
REACT_FORCE_ANSWER_EN = "You have reached the maximum number of steps. Do not write code. Based on everything above, reply SHORT: Thought: <at most one sentence> then, on a new line, Final Answer: <answer>"
REACT_FORCE_ANSWER_VI = "Đã hết số bước cho phép. Không viết code. Dựa trên mọi thông tin ở trên, trả lời NGẮN: Thought: <tối đa một câu> rồi xuống dòng, Final Answer: <đáp án>"


def build_react_prompt(query: str, toolset: str = "none", lang: str = "en") -> str:
    """Dựng tin nhắn user đầu tiên của vòng ReAct (ablation E4/E5).

    Args:
        query: Câu hỏi.
        toolset: "none" (E4) | "basic" (E5).
        lang: "en" | "vi".

    Returns:
        Prompt hoàn chỉnh.
    """
    vi = lang == "vi"
    key = "basic" if toolset == "basic" else "none"
    parts = [REACT_INSTRUCTION_VI if vi else REACT_INSTRUCTION_EN, (_ACTION_RULES_VI if vi else _ACTION_RULES_EN)[key]]
    tools = render_tool_definitions(lang=lang, toolset="basic") if key == "basic" else ""
    if tools:
        parts.append(tools)
    parts.append(f"Input:\n<chart image> (attached)\n<question> {query}")
    return "\n\n".join(parts)


def react_observation(stdout: str, n_images: int, error: str | None, lang: str = "en") -> str:
    """Dựng chuỗi Observation sau khi thực thi Action.

    Args:
        stdout: Kết quả in ra.
        n_images: Số ảnh đính kèm.
        error: Thông báo lỗi (None nếu thành công).
        lang: "en" | "vi".

    Returns:
        Chuỗi Observation.
    """
    vi = lang == "vi"
    if error:
        return (REACT_OBS_ERROR_VI if vi else REACT_OBS_ERROR_EN).format(error=error)
    note = (REACT_OBS_IMAGE_NOTE_VI if vi else REACT_OBS_IMAGE_NOTE_EN).format(n=n_images) if n_images else ""
    empty = (
        "(không có output — dùng print(...) để in giá trị)"
        if vi
        else "(no output — use print(...) to inspect values)"
    )
    out = stdout.strip() or (empty if not n_images else "(image displayed)")
    return (REACT_OBS_SUCCESS_VI if vi else REACT_OBS_SUCCESS_EN).format(stdout=out, image_note=note)
