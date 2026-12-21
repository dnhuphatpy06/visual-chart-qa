"""Đăng ký thí nghiệm và dựng hệ thống trả lời tương ứng (baseline / ReAct / ChartAgent).

- `get_experiment(cfg, name)`: lấy định nghĩa từ configs/experiments.yaml.
- `experiment_config(cfg, exp, overrides)`: gộp `overrides` của thí nghiệm + của notebook vào cấu hình.
- `get_mllm(key, cfg)`: dựng MLLM và GIỮ trong bộ nhớ để các thí nghiệm sau trong cùng notebook dùng lại
  (tránh nạp lại 7B nhiều lần); `release_mllm()` giải phóng GPU.
- `build_system(exp, cfg, mllm)`: tạo đối tượng có phương thức `run(image, query, sample_id, ...)`.

Usage:
    from src.config import load_project_config
    from src.experiments.registry import get_experiment, experiment_config, get_mllm, build_system
    cfg = load_project_config()
    exp = get_experiment(cfg, "E6_chartagent")
    ecfg = experiment_config(cfg, exp)
    system = build_system(exp, ecfg, get_mllm(exp_model_key(exp, ecfg), ecfg))
"""

from __future__ import annotations

from typing import Any

from src.config import deep_update
from src.mllm.base import BaseMLLM, build_mllm

_MLLM_CACHE: dict[str, BaseMLLM] = {}


def list_experiments(cfg: dict[str, Any]) -> list[str]:
    """Tên các thí nghiệm đã định nghĩa.

    Args:
        cfg: Cấu hình dự án.

    Returns:
        Danh sách tên.
    """
    return list(cfg.get("experiments", {}))


def get_experiment(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    """Lấy định nghĩa thí nghiệm.

    Args:
        cfg: Cấu hình dự án.
        name: Tên (vd "E6_chartagent").

    Returns:
        Dict định nghĩa (có thêm khóa "name").

    Raises:
        KeyError: Không có thí nghiệm.
    """
    exps = cfg.get("experiments", {})
    if name not in exps:
        raise KeyError(f"Không có thí nghiệm '{name}'. Có: {list(exps)}")
    return {"name": name, **exps[name]}


def experiment_config(cfg: dict[str, Any], exp: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Cấu hình hiệu lực của một thí nghiệm.

    Args:
        cfg: Cấu hình dự án.
        exp: Định nghĩa thí nghiệm.
        overrides: Ghi đè thêm (từ notebook).

    Returns:
        Cấu hình đã gộp.
    """
    return deep_update(deep_update(cfg, exp.get("overrides")), overrides)


def exp_model_key(exp: dict[str, Any], cfg: dict[str, Any], model_override: str | None = None) -> str:
    """Khóa preset model dùng cho thí nghiệm.

    Args:
        exp: Định nghĩa thí nghiệm.
        cfg: Cấu hình hiệu lực.
        model_override: Ghi đè từ notebook (vd "qwen25_vl_3b_local"); bị bỏ qua với baseline chart_specific.

    Returns:
        Khóa preset.
    """
    if exp.get("system") == "baseline" and exp.get("style") == "chart_specific":
        return exp.get("model") or "chartinstruct_llama2_7b_local"
    return model_override or exp.get("model") or cfg.get("agent", {}).get("reasoning_model", "qwen25_vl_7b_local")


def get_mllm(key: str, cfg: dict[str, Any], **overrides: Any) -> BaseMLLM:
    """Dựng (hoặc lấy lại từ bộ nhớ) MLLM theo preset.

    Args:
        key: Khóa preset.
        cfg: Cấu hình (có "models").
        **overrides: Ghi đè preset (vd device="cuda:0").

    Returns:
        Adapter MLLM.
    """
    cache_key = key + repr(sorted(overrides.items()))
    if cache_key not in _MLLM_CACHE:
        _MLLM_CACHE[cache_key] = build_mllm(key, cfg, **overrides)
    return _MLLM_CACHE[cache_key]


def release_mllm(key: str | None = None) -> None:
    """Giải phóng MLLM khỏi bộ nhớ (None = tất cả).

    Args:
        key: Khóa preset cần giải phóng.
    """
    for ck in list(_MLLM_CACHE):
        if key is None or ck.startswith(key):
            m = _MLLM_CACHE.pop(ck)
            if hasattr(m, "unload"):
                m.unload()


def build_system(exp: dict[str, Any], cfg: dict[str, Any], mllm: BaseMLLM, lang: str = "en") -> Any:
    """Dựng hệ thống trả lời cho thí nghiệm.

    Args:
        exp: Định nghĩa thí nghiệm.
        cfg: Cấu hình hiệu lực.
        mllm: MLLM.
        lang: Ngôn ngữ prompt.

    Returns:
        DirectBaseline | ReActAgent | ChartAgent.

    Raises:
        ValueError: Loại hệ thống không hỗ trợ.
    """
    system = exp.get("system")
    agent_cfg = dict(cfg.get("agent", {}))
    if system == "baseline":
        from src.baselines.direct import DirectBaseline

        style = exp.get("style", "zeroshot")
        return DirectBaseline(mllm, style=style, lang="en" if style == "chart_specific" else lang)
    if system == "react":
        from src.agent.react_agent import ReActAgent

        return ReActAgent(mllm, toolset=exp.get("toolset", "none"), lang=lang, **agent_cfg)
    if system == "chartagent":
        from src.agent.chart_agent import ChartAgent, ChartAgentConfig

        agent_cfg["auto_display_tool_visuals"] = cfg.get("tools", {}).get("auto_display_tool_visuals", True)
        return ChartAgent(mllm, config=ChartAgentConfig.from_dict(agent_cfg, lang=lang))
    raise ValueError(f"system không hỗ trợ: {system}")
