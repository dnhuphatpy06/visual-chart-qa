"""Tầng agent: orchestrator, executor, vòng ReAct, ChartAgent, ReAct ablation và trace.

| File            | Vai trò                                                                      |
|-----------------|-------------------------------------------------------------------------------|
| orchestrator.py | Metadata (N.1.3), phân loại câu hỏi, Smart Routing                            |
| executor.py     | Phiên Python giữ trạng thái, display(), ghi lời gọi tool                      |
| react_loop.py   | Vòng ReAct chung (cắt phản hồi, thực thi, OBSERVATION + ảnh, hết bước)         |
| chart_agent.py  | ChartAgent đầy đủ + cờ ablation                                               |
| react_agent.py  | ReAct không tool (E4) / tool ảnh cơ bản (E5)                                   |
| trace.py        | TraceRecorder: ghi mọi giai đoạn, lượt gọi MLLM, bước, ảnh trung gian          |
| types.py        | SystemOutput: đầu ra chung của mọi hệ thống                                   |

Usage:
    from src.agent import ChartAgent, ChartAgentConfig, ReActAgent
"""

from src.agent.chart_agent import ChartAgent, ChartAgentConfig
from src.agent.executor import ExecutionResult, PythonToolExecutor
from src.agent.orchestrator import ChartOrchestrator, RoutingDecision, normalize_metadata, rule_classify_question
from src.agent.react_agent import ReActAgent
from src.agent.trace import TraceRecorder
from src.agent.types import SystemOutput

__all__ = [
    "ChartAgent",
    "ChartAgentConfig",
    "ChartOrchestrator",
    "ExecutionResult",
    "PythonToolExecutor",
    "ReActAgent",
    "RoutingDecision",
    "SystemOutput",
    "TraceRecorder",
    "normalize_metadata",
    "rule_classify_question",
]
