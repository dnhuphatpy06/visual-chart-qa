"""Prompt của ChartAgent (Appendix N.1): system prompt (N.1.1), khối user đầu tiên ghép từ
tool definitions (N.1.2) + ICL (N.1.4) + metadata (N.1.3), và các chuỗi OBSERVATION của vòng ReAct.

Bản EN bám paper; các chỗ KHÁC paper (do môi trường chạy không phải AutoGen + tools.py thật):
- Tool đã nạp sẵn vào namespace nên bỏ `from tools import *`; ảnh nằm trong biến `chart_image`,
  metadata nằm trong dict `metadata`.
- System prompt có thêm phần "[MORE INSTRUCTIONS]" mà paper lược bỏ: quy tắc 1 khối code/lượt,
  dừng sau ACTION (không tự viết OBSERVATION), tự kiểm chứng ảnh trung gian, dòng `FALLBACK: <lý do>`
  và định dạng đáp án ngắn.
- System prompt có thêm quy tắc chung khi đọc kết quả tool (tọa độ là pixel, tool cho kết quả cố định, kiểm tra phép
  tính trước khi nghi tool) và yêu cầu viết ngắn; phần riêng của từng loại biểu đồ nằm ở chart_types.py.
- Có thể chèn thêm "CHART TYPE GUIDE" (src/prompts/chart_types.py) — phần bổ sung của đồ án,
  bật/tắt bằng `agent.include_chart_type_guide`.
- Ảnh trung gian được đính kèm vào OBSERVATION (visual self-verification); có thể tắt để ablation.

Usage:
    from src.prompts.agent_prompt import build_agent_user_prompt
    text = build_agent_user_prompt(lang="en", query="What is ...?", metadata_json="{...}",
                                   chart_type="bar chart", toolset="chart")
"""

from __future__ import annotations

from src.prompts.chart_types import chart_family, render_chart_type_guide
from src.prompts.icl_examples import retrieve_icl_example
from src.prompts.tool_definitions import render_tool_definitions, render_tool_summary

# ---------------------------------------------------------------------------
# System prompt (N.1.1)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_EN = """You are a helpful multimodal AI assistant for answering questions about chart images, including numeric QA, free-form QA, and multiple-choice QA.

You operate in a Python Jupyter notebook environment and can:
• Suggest Python code (in executable code blocks) to process images, text, or data.
• Use variables and states from previous cells.
• Provide complete code, not partial snippets.
• The notebook imports Image from the PIL package and display from the IPython.display package. Display all image outputs using display().

Additional instructions:
• Write exactly ONE ```python``` code block per turn, then STOP. Never write the OBSERVATION yourself: the notebook executes your code and returns the printed output and the displayed images.
• The chart image is stored in `chart_image` and the extracted chart metadata in the dict `metadata`.
• Tools display intermediate images (highlighted bars, segments, axis ticks, legend markers). Inspect them to verify that the tool picked the right element before using its numeric output (visual self-verification). If it did not, adjust the parameters or use another tool.
• Give the final answer as a single number, word or short phrase, without units unless the question asks for them.
• For a numeric answer computed from tool outputs, keep the computed value with its decimals; never round it to an integer.
• Keep each turn short: THOUGHT in at most 2 sentences, and no comments inside the code.

Reading tool outputs:
• Coordinates returned by tools are PIXELS (origin at the top-left corner, y grows downward), not data values: convert them with the axis before computing with them.
• Tools are deterministic: calling one again with the same arguments returns exactly the same result.
• If a result is negative or implausible, check your own calculation first, before blaming the tool.

Execution Instructions:
• Execute one tool at a time and wait for results.
• If an error occurs, fix it and re-run.
• If unsure about output, try different parameters or tools.
• If, after several attempts, the tool-based results remain unreliable, output a line: FALLBACK: <short reason>

For each turn, you should first do a "THOUGHT", based on the chart images and textual question you see.
If you think you get the answer to the initial user request, you can reply with: ANSWER: <your answer> and end with TERMINATE.
"""

SYSTEM_PROMPT_VI = """Bạn là trợ lý AI đa phương thức hữu ích, chuyên trả lời câu hỏi về ảnh biểu đồ (câu hỏi số, câu hỏi tự do và trắc nghiệm).

Bạn làm việc trong môi trường Python Jupyter notebook và có thể:
• Đề xuất mã Python (trong khối code thực thi được) để xử lý ảnh, văn bản hoặc dữ liệu.
• Dùng biến và trạng thái từ các ô trước.
• Viết mã hoàn chỉnh, không viết đoạn dở dang.
• Notebook đã import Image từ PIL và display từ IPython.display. Hiển thị mọi ảnh bằng display().

Hướng dẫn bổ sung:
• Mỗi lượt viết đúng MỘT khối ```python``` rồi DỪNG. Không tự viết OBSERVATION: notebook sẽ chạy mã và trả về kết quả in ra cùng các ảnh được hiển thị.
• Ảnh biểu đồ nằm trong biến `chart_image`, metadata nằm trong dict `metadata`.
• Câu hỏi có thể bằng tiếng Việt nhưng chữ trên biểu đồ có thể bằng tiếng Anh: khi gọi tool hãy dùng ĐÚNG chữ hiển thị trên ảnh (nhãn trục, chú giải).
• Các tool hiển thị ảnh trung gian (cột/đoạn được tô, mốc trục, ký hiệu chú giải). Hãy quan sát để kiểm chứng tool đã chọn đúng phần tử trước khi dùng kết quả số (tự kiểm chứng trực quan). Nếu sai, đổi tham số hoặc dùng tool khác.
• Đáp án cuối là một con số, một từ hoặc cụm từ ngắn, không kèm đơn vị trừ khi câu hỏi yêu cầu.
• Đáp án số tính từ kết quả tool: giữ nguyên số tính được kèm phần thập phân, không làm tròn thành số nguyên.
• Mỗi lượt viết ngắn: THOUGHT tối đa 2 câu, code không viết chú thích.

Đọc kết quả tool:
• Tọa độ do tool trả về là PIXEL (gốc ở góc trên-trái, y tăng xuống dưới), chưa phải giá trị: phải quy đổi qua trục rồi mới tính.
• Tool cho kết quả cố định: gọi lại với cùng tham số sẽ ra y như cũ.
• Nếu ra số âm hoặc vô lý, hãy kiểm tra phép tính của mình trước khi nghi ngờ tool.

Hướng dẫn thực thi:
• Thực thi từng tool một và chờ kết quả.
• Nếu lỗi, sửa và chạy lại.
• Nếu không chắc kết quả, thử tham số hoặc tool khác.
• Nếu sau nhiều lần thử kết quả tool vẫn không đáng tin cậy, xuất dòng: FALLBACK: <lý do ngắn>

Mỗi lượt, hãy viết "THOUGHT" trước, dựa trên ảnh biểu đồ và câu hỏi.
Khi đã có đáp án cho yêu cầu ban đầu, trả lời: ANSWER: <đáp án> và kết thúc bằng TERMINATE.
"""

# ---------------------------------------------------------------------------
# Khối user đầu tiên (N.1)
# ---------------------------------------------------------------------------
_INSTRUCTION_EN = """Instruction:
To support your analysis, several Python-based tools are available in tools.py and will be pre-imported for you.
• Bounding boxes follow the format [x, y, w, h], where x and y denote the horizontal and vertical coordinates of the upper-left corner, and w and h represent the width and height of the box.
• Use the provided tools for precise numeric analysis by extracting properties such as area, height, and other quantitative attributes of chart components.
• Execute one tool at a time, and wait for its output before proceeding. If the output seems uncertain, you may re-run the tool with adjusted parameters or switch to a different tool.
Below are the tools defined in tools.py:"""

_INSTRUCTION_VI = """Hướng dẫn:
Để hỗ trợ phân tích, một số công cụ Python có sẵn trong tools.py và đã được import sẵn.
• Hộp bao theo định dạng [x, y, w, h], trong đó x, y là tọa độ góc trên-trái, w và h là chiều rộng và chiều cao.
• Dùng các công cụ để phân tích số chính xác bằng cách trích xuất diện tích, chiều cao và các thuộc tính định lượng khác của thành phần biểu đồ.
• Thực thi từng công cụ một và chờ kết quả. Nếu kết quả không chắc chắn, chạy lại với tham số khác hoặc đổi công cụ.
Dưới đây là các công cụ trong tools.py:"""

_ICL_INTRO_EN = "Below are examples demonstrating how to use the tools to address user requests. You may refer to them for guidance."
_ICL_INTRO_VI = "Dưới đây là ví dụ minh họa cách dùng công cụ để giải quyết yêu cầu. Bạn có thể tham khảo."

_GOAL_EN = """GOAL:
Using the tools above, reason about how to solve # USER REQUEST # and generate step-by-step actions (each action is a Python Jupyter notebook code block) to solve the request.
• You may need to use the tools above to process chart images and numerical values, and to make decisions based on the visual and numerical outputs of previous code blocks.
• The Jupyter notebook has already executed the following code to import the necessary packages (all tools above are already in scope; the chart image is stored in `chart_image` and the chart metadata in `metadata`):
```python
from PIL import Image
from IPython.display import display
```
• The generated actions should fully resolve the user request # USER REQUEST #. Assume the request is reasonable and solvable; do your best to solve it.
• If you believe you have the answer, output ANSWER: <your answer> and end with TERMINATE."""

_GOAL_VI = """MỤC TIÊU:
Dùng các công cụ trên, suy luận cách giải # USER REQUEST # và sinh từng hành động (mỗi hành động là một khối code Jupyter) để giải quyết yêu cầu.
• Có thể cần dùng công cụ để xử lý ảnh biểu đồ và giá trị số, rồi quyết định dựa trên kết quả trực quan và số của các khối code trước.
• Notebook đã chạy sẵn đoạn code sau (mọi công cụ đã sẵn trong phạm vi; ảnh biểu đồ nằm trong `chart_image`, metadata trong `metadata`):
```python
from PIL import Image
from IPython.display import display
```
• Các hành động phải giải quyết trọn vẹn # USER REQUEST #. Giả định yêu cầu hợp lý và giải được; hãy cố gắng hết sức.
• Khi đã có đáp án, xuất ANSWER: <đáp án> và kết thúc bằng TERMINATE."""

_CONTINUED_EN = """Instruction (continued):
Now please generate only THOUGHT 0, and ACTION 0 in RESULT.
If no action needed, also reply with ANSWER: <your answer> and ends with TERMINATE in the RESULT.
# RESULT #:"""

_CONTINUED_VI = """Hướng dẫn (tiếp):
Bây giờ chỉ sinh THOUGHT 0 và ACTION 0 trong RESULT.
Nếu không cần hành động, trả lời ANSWER: <đáp án> và kết thúc bằng TERMINATE trong RESULT.
# RESULT #:"""

# ---------------------------------------------------------------------------
# OBSERVATION sau mỗi bước
# ---------------------------------------------------------------------------
OBS_SUCCESS_EN = (
    "OBSERVATION: Execution success. The output is as follows:\n{stdout}\n{image_note}"
    "If you have enough data, reply ANSWER: <your answer> now and end with TERMINATE; "
    "otherwise generate the next THOUGHT and ACTION."
)
OBS_SUCCESS_VI = (
    "OBSERVATION: Thực thi thành công. Kết quả như sau:\n{stdout}\n{image_note}"
    "Nếu đã đủ dữ liệu, trả lời ANSWER: <đáp án> ngay và kết thúc bằng TERMINATE; nếu chưa thì sinh THOUGHT và ACTION tiếp theo."
)
OBS_NO_STDOUT_EN = "(no printed output)"
OBS_NO_STDOUT_VI = "(không có kết quả in ra)"
OBS_IMAGE_NOTE_EN = "{n} intermediate image(s) produced by this step are attached: verify them visually before continuing.\n"
OBS_IMAGE_NOTE_VI = "Đính kèm {n} ảnh trung gian của bước này: hãy kiểm chứng trực quan trước khi đi tiếp.\n"
OBS_IMAGE_HIDDEN_EN = "{n} intermediate image(s) were produced (not shown).\n"
OBS_IMAGE_HIDDEN_VI = "Bước này tạo {n} ảnh trung gian (không hiển thị).\n"
OBS_ERROR_EN = (
    "OBSERVATION: Execution failed. The error is as follows:\n{error}\n"
    "Please fix the code or switch to a different tool, then generate the next THOUGHT and ACTION."
)
OBS_ERROR_VI = (
    "OBSERVATION: Thực thi lỗi. Lỗi như sau:\n{error}\n"
    "Hãy sửa mã hoặc đổi công cụ, rồi sinh THOUGHT và ACTION tiếp theo."
)
OBS_NO_CODE_EN = (
    "OBSERVATION: No ```python``` code block was found. Please write ONE code block that calls a tool, "
    "or finish with ANSWER: <your answer> and end with TERMINATE (or FALLBACK: <reason>)."
)
OBS_NO_CODE_VI = (
    "OBSERVATION: Không tìm thấy khối mã ```python```. Hãy viết MỘT khối code gọi công cụ, "
    "hoặc kết thúc bằng ANSWER: <đáp án> và TERMINATE (hoặc FALLBACK: <lý do>)."
)
OBS_TRUNCATED_EN = (
    "OBSERVATION: Your reply was cut off because it was too long, so nothing was executed. Rewrite it SHORT: THOUGHT in "
    "at most 2 sentences, ONE ```python``` block without long comments, and close the block."
)
OBS_TRUNCATED_VI = (
    "OBSERVATION: Phản hồi bị cắt vì quá dài nên chưa thực thi được gì. Hãy viết lại NGẮN GỌN: THOUGHT tối đa 2 câu, "
    "MỘT khối ```python``` không kèm chú thích dài, và nhớ đóng khối."
)
OBS_TRUNCATED_NOTE_EN = (
    "Note: your reply was cut off because it was too long; only the complete part of the code was executed. "
    "Keep the next reply short and do not write long comments."
)
OBS_TRUNCATED_NOTE_VI = (
    "Lưu ý: phản hồi của bạn bị cắt vì quá dài, chỉ phần code đã viết xong được thực thi. Lượt sau hãy viết ngắn, "
    "không viết chú thích dài."
)
OBS_REPEATED_EN = (
    "Note: you just ran exactly the same code as an earlier step. Tools are deterministic, so running it again changes "
    "nothing. If you are using pixel coordinates as values, call axis_localizer and interpolate_pixel_to_value; otherwise "
    "write different code or give the final ANSWER now."
)
OBS_REPEATED_VI = (
    "Lưu ý: bạn vừa chạy lại đúng code của một bước trước đó. Tool cho kết quả cố định nên chạy lại không thay đổi gì. Nếu đang "
    "lấy tọa độ pixel làm giá trị, hãy gọi axis_localizer và interpolate_pixel_to_value; nếu không, hãy viết code khác "
    "hoặc đưa ra ANSWER ngay."
)
FORCE_ANSWER_EN = (
    "No more steps are available, do NOT write any more code. Reply SHORT, exactly in this form:\n"
    "THOUGHT: <at most one sentence>\n"
    "ANSWER: <your answer>\n"
    "TERMINATE\n"
    "The answer must be of the type the question asks for (number, item name, time label, yes/no, ...). "
    "If the tool results are unreliable, write FALLBACK: <short reason> instead."
)
FORCE_ANSWER_VI = (
    "Không còn bước nào nữa, KHÔNG viết thêm code. Trả lời NGẮN, đúng theo mẫu:\n"
    "THOUGHT: <tối đa một câu>\n"
    "ANSWER: <đáp án>\n"
    "TERMINATE\n"
    "Đáp án đúng loại câu hỏi yêu cầu (số, tên mục, mốc thời gian, Có/Không, ...). "
    "Nếu kết quả tool không đáng tin thì viết FALLBACK: <lý do ngắn> thay cho ANSWER."
)


def build_agent_user_prompt(
    lang: str,
    query: str,
    metadata_json: str,
    chart_type: str | None = None,
    toolset: str = "chart",
    tool_definitions: str = "full",
    use_icl: bool = True,
    include_chart_type_guide: bool = True,
) -> str:
    """Ghép tin nhắn user đầu tiên của vòng ChartAgent theo cấu trúc N.1.

    Thứ tự: Instruction -> Tool definitions -> (ICL intro + ICL + guidelines) -> GOAL ->
    (Chart type guide) -> metadata -> Input -> Instruction (continued).

    Args:
        lang: "en" | "vi".
        query: Câu hỏi.
        metadata_json: Metadata đã trích (chuỗi JSON).
        chart_type: Loại biểu đồ (để chọn ICL/tool liên quan/guide).
        toolset: "chart" | "chart+basic".
        tool_definitions: "full" | "relevant" | "summary".
        use_icl: Có chèn ví dụ ICL theo loại biểu đồ không.
        include_chart_type_guide: Có chèn hướng dẫn theo loại biểu đồ không.

    Returns:
        Prompt hoàn chỉnh.
    """
    vi = lang == "vi"
    if tool_definitions == "summary":
        tools_text = render_tool_summary(lang, toolset, chart_family(chart_type))
    else:
        tools_text = render_tool_definitions(lang, toolset, chart_family(chart_type), mode=tool_definitions)
    parts = [_INSTRUCTION_VI if vi else _INSTRUCTION_EN, tools_text]
    icl = retrieve_icl_example(chart_type, lang) if use_icl else ""
    if icl:
        parts += [_ICL_INTRO_VI if vi else _ICL_INTRO_EN, icl]
    parts.append(_GOAL_VI if vi else _GOAL_EN)
    if include_chart_type_guide:
        guide = render_chart_type_guide(chart_type, lang)
        if guide:
            parts.append(guide)
    parts += [
        ("Metadata của biểu đồ:\n" if vi else "Here is the chart metadata:\n") + metadata_json,
        f"Input:\n<chart image> # USER IMAGE #: stored in chart_image (attached)\n<question> # USER REQUEST #: {query}",
        _CONTINUED_VI if vi else _CONTINUED_EN,
    ]
    return "\n\n".join(p for p in parts if p)


def build_observation(lang: str, stdout: str, n_images: int, error: str | None, images_attached: bool = True) -> str:
    """Dựng chuỗi OBSERVATION sau khi thực thi một ACTION.

    Args:
        lang: "en" | "vi".
        stdout: Kết quả in ra (đã cắt bớt).
        n_images: Số ảnh trung gian của bước.
        error: Thông báo lỗi (None nếu thành công).
        images_attached: Ảnh có được gửi kèm không (False khi tắt visual self-verification).

    Returns:
        Chuỗi OBSERVATION.
    """
    vi = lang == "vi"
    if error:
        obs = (OBS_ERROR_VI if vi else OBS_ERROR_EN).format(error=error)
        if stdout.strip():
            obs = obs.replace("\n", f"\n{stdout.strip()}\n", 1)
        return obs
    if n_images:
        tmpl = (OBS_IMAGE_NOTE_VI if vi else OBS_IMAGE_NOTE_EN) if images_attached else (OBS_IMAGE_HIDDEN_VI if vi else OBS_IMAGE_HIDDEN_EN)
        note = tmpl.format(n=n_images)
    else:
        note = ""
    out = stdout.strip() or (OBS_NO_STDOUT_VI if vi else OBS_NO_STDOUT_EN)
    return (OBS_SUCCESS_VI if vi else OBS_SUCCESS_EN).format(stdout=out, image_note=note)
