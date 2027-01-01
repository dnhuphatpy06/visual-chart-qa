"""Tách thông tin có cấu trúc từ phản hồi của MLLM (dùng chung cho baseline, ReAct và ChartAgent).

Các giao thức đầu ra được hỗ trợ:
- ChartAgent: "THOUGHT i: ... ACTION i: ```python ...``` " ... "ANSWER: ... TERMINATE" hoặc "FALLBACK: <lý do>".
- CoT (N.2.2): "My final answer is ...".
- ReAct (N.2.3): "Thought: ... Action: ... Final Answer: ...".

Quy tắc an toàn:
- Bỏ khối code trước khi tìm đáp án (tránh bắt nhầm `print("ANSWER: ...")`). Riêng khối code CHỈ in đáp án
  viết sẵn thì `extract_printed_answer` nhận làm đáp án cuối.
- Bỏ qua đáp án giữ chỗ như "<your answer>", "{answer here}".
- Lấy lần xuất hiện CUỐI CÙNG của đáp án.

Usage:
    from src.prompts.answer_parsing import extract_final_answer, extract_python_code, parse_json_object
    extract_final_answer("THOUGHT: ...\\nANSWER: 4.2\\nTERMINATE")    # "4.2"
    extract_python_code("ACTION 0:\\n```python\\nprint(1)\\n```")     # "print(1)"
    parse_json_object('```json\\n{"a": true}\\n```')                  # {"a": True}
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_OPEN_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n", re.IGNORECASE)
_ANSWER_PATTERNS = (
    re.compile(r"(?:^|\n)\s*\**\s*ANSWER\s*\**\s*:\s*(.+)", re.IGNORECASE),
    re.compile(r"Final\s+Answer\s*\**\s*:\s*(.+)", re.IGNORECASE),
    re.compile(r"My final answer is\s*:?\s*(.+)", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*Đáp án(?: cuối cùng)?\s*:\s*(.+)", re.IGNORECASE),
    # Bản dịch của "My final answer is ..." (CoT VI)
    re.compile(r"Đáp án cuối cùng của (?:tôi|mình) là\s*:?\s*(.+)", re.IGNORECASE),
)
# Đầu dòng, có thể đứng sau "ANSWER:" (model nhỏ hay viết "ANSWER: FALLBACK: ..." ở lượt chốt đáp án)
_FALLBACK_RE = re.compile(
    r"(?:^|\n)\s*(?:\**(?:ANSWER|Final Answer|Đáp án)\**\s*:\s*\**\s*)?\**FALLBACK\**\s*:\s*(.*)", re.IGNORECASE
)
_PLACEHOLDER_RE = re.compile(r"^[<{\[]?\s*(your answer|answer here|answer|câu trả lời[^>}\]]*|đáp án[^>}\]]*)\s*[>}\]]?$", re.IGNORECASE)
_THOUGHT_RE = re.compile(r"THOUGHT\s*\d*\s*:\s*(.*?)(?=\n\s*(?:ACTION|ANSWER|FALLBACK|Action|Final Answer)\b|\Z)", re.DOTALL | re.IGNORECASE)


def strip_code_blocks(text: str) -> str:
    """Bỏ mọi khối ```...``` khỏi văn bản (kể cả khối ```python bị cắt, chưa có dấu đóng).

    Args:
        text: Văn bản.

    Returns:
        Văn bản không còn khối code.
    """
    text = re.sub(r"```.*?```", " ", text or "", flags=re.DOTALL)
    return re.sub(r"```(?:python|py)[ \t]*\n.*\Z", " ", text, flags=re.DOTALL | re.IGNORECASE)


def _clean(ans: str) -> str:
    """Làm sạch chuỗi đáp án: bỏ TERMINATE, dấu nháy/ngoặc bao, markdown, dấu chấm cuối.

    Args:
        ans: Đáp án thô (phần sau "ANSWER:").

    Returns:
        Đáp án đã làm sạch.
    """
    ans = ans.strip().splitlines()[0] if ans.strip() else ""
    ans = re.sub(r"\s*TERMINATE.*$", "", ans, flags=re.IGNORECASE).strip()
    for _ in range(2):  # hai vòng để xử lý cả "{42}." lẫn "'{42}'."
        ans = ans.strip("*`'\"‘’ ").strip()
        if ans.endswith(".") and not ans.endswith(".."):
            ans = ans[:-1].strip()
        if (ans.startswith("{") and ans.endswith("}")) or (ans.startswith("<") and ans.endswith(">")):
            ans = ans[1:-1].strip()
    return ans


def extract_final_answer(text: str | None) -> str | None:
    """Tách đáp án cuối từ phản hồi.

    Args:
        text: Phản hồi của MLLM.

    Returns:
        Đáp án (chuỗi) hoặc None nếu không thấy.
    """
    body = strip_code_blocks(text or "")
    for pattern in _ANSWER_PATTERNS:
        for match in reversed(pattern.findall(body)):
            ans = _clean(match)
            if ans and not _PLACEHOLDER_RE.match(ans):
                return ans
    return None


def extract_printed_answer(code: str | None) -> str | None:
    """Đáp án mà model in ra TỪ TRONG khối code, vd `print("ANSWER: 16")` rồi `TERMINATE`.

    Chỉ nhận khi cả khối không làm gì khác ngoài in các chuỗi viết sẵn (và dòng `TERMINATE`): code có tính
    toán hay gọi tool thì model chưa thấy kết quả, phải chạy code trước.

    Args:
        code: Mã trong khối code của phản hồi.

    Returns:
        Đáp án hoặc None.
    """
    try:
        body = ast.parse(code or "").body
    except SyntaxError:
        return None
    printed: list[str] = []
    for node in body:
        value = node.value if isinstance(node, ast.Expr) else None
        if isinstance(value, ast.Name) and value.id == "TERMINATE":
            continue
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "print"
                and not value.keywords
                and all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in value.args)):
            return None
        printed.append(" ".join(a.value for a in value.args))
    return extract_final_answer("\n".join(printed))


def detect_fallback(text: str | None) -> str | None:
    """Phát hiện yêu cầu FALLBACK của agent.

    Args:
        text: Phản hồi.

    Returns:
        Lý do fallback (chuỗi, có thể rỗng) hoặc None nếu không có.
    """
    m = _FALLBACK_RE.search(strip_code_blocks(text or ""))
    if not m:
        return None
    reason = m.group(1).strip().splitlines()[0] if m.group(1).strip() else ""
    return "" if _PLACEHOLDER_RE.match(reason) or "<" in reason[:2] else reason


def has_terminate(text: str | None) -> bool:
    """Phản hồi có chứa TERMINATE (ngoài khối code) không.

    Args:
        text: Phản hồi.

    Returns:
        True nếu có.
    """
    return bool(re.search(r"\bTERMINATE\b", strip_code_blocks(text or "")))


def extract_thought(text: str | None) -> str:
    """Tách phần THOUGHT/Thought đầu tiên của phản hồi.

    Args:
        text: Phản hồi.

    Returns:
        Nội dung suy nghĩ (hoặc phần văn bản trước khối code nếu không có nhãn).
    """
    text = text or ""
    m = _THOUGHT_RE.search(text)
    if m:
        return m.group(1).strip()
    head = text.split("```", 1)[0]
    head = re.sub(r"ACTION\s*\d*\s*:?\s*$", "", head.strip(), flags=re.IGNORECASE)
    return head.strip()


def has_unclosed_fence(text: str | None) -> bool:
    """Phản hồi còn khối ``` mở mà chưa đóng (thường do bị cắt ở giới hạn token).

    Args:
        text: Phản hồi.

    Returns:
        True nếu số dấu ``` là lẻ.
    """
    return (text or "").count("```") % 2 == 1


def _complete_prefix(code: str) -> str | None:
    """Phần đầu dài nhất của đoạn code bị cắt mà vẫn là Python hợp lệ và có ít nhất một câu lệnh.

    Args:
        code: Mã bị cắt giữa chừng.

    Returns:
        Mã chạy được, hoặc None nếu không còn câu lệnh nào.
    """
    lines = code.rstrip().splitlines()
    while lines:
        source = "\n".join(lines).strip()
        try:
            if ast.parse(source).body:
                return source
        except SyntaxError:
            pass
        lines.pop()
    return None


def extract_python_code(text: str | None, drop_last_line: bool = False) -> str | None:
    """Tách khối code Python ĐẦU TIÊN (mỗi bước chỉ thực thi một hành động).

    Hỗ trợ cả trường hợp model quên rào ``` nhưng viết code ngay sau "ACTION i:" (như ví dụ N.1.4
    của paper ở bước 7): khi đó lấy các dòng sau ACTION tới OBSERVATION/ANSWER.

    Khối ```python bị cắt (chưa có dấu đóng) vẫn lấy được phần đầu gồm các câu lệnh đã viết xong.

    Args:
        text: Phản hồi.
        drop_last_line: Bỏ dòng cuối của khối chưa đóng (dùng khi biết phản hồi bị cắt ở giới hạn token, dòng cuối có
            thể dở dang mà vẫn đúng cú pháp, vd `x = 12` bị cắt còn `x = 1`).

    Returns:
        Mã nguồn hoặc None.
    """
    text = text or ""
    m = _CODE_BLOCK_RE.search(text)
    if m:
        code = m.group(1).strip()
        return code or None
    if has_unclosed_fence(text):
        fence = _OPEN_FENCE_RE.match(text, text.rfind("```"))
        if fence:
            code = text[fence.end():]
            if drop_last_line:
                code = "\n".join(code.rstrip().splitlines()[:-1])
            return _complete_prefix(code)
    m = re.search(r"(?:ACTION\s*\d*|Action)\s*:\s*\n(.*?)(?=\n\s*(?:OBSERVATION|Observation|ANSWER|Final Answer|THOUGHT|Thought)\b|\Z)", text, re.DOTALL)
    if m:
        code = m.group(1).strip().strip("`").strip()
        if code and re.search(r"[=(]", code):
            try:
                ast.parse(code)
                return code
            except SyntaxError:
                return None
    return None


def truncate_after_first_action(text: str | None) -> str:
    """Cắt phản hồi ngay sau khối code đầu tiên (bỏ OBSERVATION/ANSWER mà model tự bịa).

    Nếu không có khối code thì giữ nguyên.

    Args:
        text: Phản hồi.

    Returns:
        Phản hồi đã cắt.
    """
    text = text or ""
    m = _CODE_BLOCK_RE.search(text)
    if not m:
        return text
    return text[: m.end()]


def _balanced_json_candidates(text: str) -> list[str]:
    """Liệt kê các đoạn {...} cân bằng ngoặc trong văn bản.

    Args:
        text: Văn bản.

    Returns:
        Danh sách chuỗi ứng viên JSON (theo thứ tự xuất hiện).
    """
    out = []
    depth = 0
    start = None
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                out.append(text[start: i + 1])
    return out


def quote_bare_units(text: str) -> str:
    """Thêm ngoặc kép cho giá trị dạng `20%` / `10°` mà model ghi trần trong danh sách (JSON không hợp lệ).

    Args:
        text: Chuỗi JSON.

    Returns:
        Chuỗi đã thêm ngoặc kép.
    """
    return re.sub(r'(?<=[\[,:])(\s*)(-?\d[\d.]*\s?[%°])(?=\s*[,\]}])', r'\1"\2"', text)


def parse_json_object(text: str | None) -> dict[str, Any] | None:
    """Phân tích đối tượng JSON từ phản hồi (chịu được ```json```, dấu phẩy thừa, true/false kiểu Python, số `20%`/`10°`
    không có ngoặc kép).

    Args:
        text: Phản hồi.

    Returns:
        Dict hoặc None nếu không phân tích được.
    """
    text = text or ""
    fenced = re.findall(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    candidates = []
    for block in fenced + [text]:
        candidates.extend(_balanced_json_candidates(block))
    for cand in sorted(candidates, key=len, reverse=True):
        trimmed = re.sub(r",\s*([}\]])", r"\1", cand)
        for attempt in (cand, trimmed, quote_bare_units(trimmed)):
            try:
                obj = json.loads(attempt)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
            try:
                py = re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", re.sub(r"\bnull\b", "None", attempt)))
                obj = ast.literal_eval(py)
                if isinstance(obj, dict):
                    return obj
            except (ValueError, SyntaxError):
                pass
    return None


def salvage_json_object(text: str | None) -> dict[str, Any]:
    """Lấy mọi cặp `"khóa": giá trị` đã viết XONG từ JSON hỏng/bị cắt giữa chừng.

    Giá trị đang dở (vd danh sách mốc trục bị lặp đến hết max_tokens) bị bỏ, không ghi dữ liệu thiếu. Khóa của đối
    tượng lồng bên trong cũng được lấy, nên nơi gọi phải lọc theo tập khóa mình cần.

    Args:
        text: Phản hồi thô của model.

    Returns:
        Dict khóa -> giá trị (lấy lần xuất hiện đầu tiên).
    """
    text = quote_bare_units(text or "")
    decoder = json.JSONDecoder()
    out: dict[str, Any] = {}
    for match in re.finditer(r'"(\w+)"\s*:\s*', text):
        try:
            value, _ = decoder.raw_decode(text, match.end())
        except ValueError:
            continue
        out.setdefault(match.group(1), value)
    return out


def salvage_json_string_fields(text: str | None, keys: tuple[str, ...] = ("chart_type", "annotation_type")) -> dict[str, str]:
    """Vớt các trường chuỗi ngắn từ JSON hỏng/bị cắt giữa chừng (vd hết max_tokens ở phần legend).

    Chỉ nhận cặp `"khóa": "giá trị"` đã đóng nháy đầy đủ, nên một giá trị bị cắt dở sẽ không được lấy.

    Args:
        text: Phản hồi thô của model.
        keys: Các khóa cần vớt.

    Returns:
        Dict khóa -> giá trị (chỉ gồm khóa tìm thấy, giá trị khác rỗng).
    """
    out: dict[str, str] = {}
    for key in keys:
        m = re.search(rf'"{re.escape(key)}"\s*:\s*"([^"\n]{{1,80}})"', text or "")
        if m and m.group(1).strip():
            out[key] = m.group(1).strip()
    return out


def parse_free_answer(response: str | None, style: str = "cot") -> str:
    """Tách đáp án từ phản hồi trả lời trực tiếp (baseline, đường direct/fallback của ChartAgent).

    - Có mẫu "ANSWER:" / "Final Answer:" / "My final answer is" -> dùng mẫu đó.
    - Không có: bỏ khối code, lấy dòng CUỐI (CoT) hoặc dòng ĐẦU (zero-shot / chart-specific)
      không rỗng, bỏ tiền tố "Answer:" và dấu chấm cuối.

    Args:
        response: Phản hồi thô.
        style: "zeroshot" | "cot" | "chart_specific".

    Returns:
        Đáp án (chuỗi, có thể rỗng).
    """
    ans = extract_final_answer(response)
    if ans is not None:
        return ans
    text = strip_code_blocks(response or "").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not re.match(r"^(THOUGHT|ACTION)\s*\d*\s*:?\s*$", ln.strip(), re.I)]
    if not lines:
        return ""
    pick = lines[-1] if style == "cot" else lines[0]
    pick = re.sub(r"^(the\s+)?(final\s+)?answer\s*(is)?\s*[:：]?\s*", "", pick, flags=re.IGNORECASE)
    return pick.strip().strip("*`").rstrip(".").strip()
