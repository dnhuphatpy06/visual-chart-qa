"""Tải cấu hình YAML (default + models + experiments) và biến môi trường cho toàn bộ dự án.

- `configs/default.yaml`: cấu hình chung (agent, tools, evaluation, runtime).
- `configs/models.yaml`: preset MLLM -> `cfg["models"]`.
- `configs/experiments.yaml`: định nghĩa thí nghiệm E1..E7 -> `cfg["experiments"]`.
- `deep_update`: ghi đè lồng nhau (dùng cho `overrides` của từng thí nghiệm / notebook).

Usage:
    from src.config import load_project_config, deep_update
    cfg = load_project_config()
    cfg = deep_update(cfg, {"agent": {"max_steps": 8}})
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Đọc file YAML.

    Args:
        path: Đường dẫn.

    Returns:
        Dict (rỗng nếu file rỗng).
    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_update(base: dict[str, Any], updates: dict[str, Any] | None) -> dict[str, Any]:
    """Gộp lồng nhau (không sửa `base`).

    Args:
        base: Dict gốc.
        updates: Dict ghi đè (dict con được gộp đệ quy, giá trị khác thay thế).

    Returns:
        Dict mới.
    """
    out = copy.deepcopy(base)
    for k, v in (updates or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_project_config(
    default_cfg_path: str | Path | None = None,
    models_cfg_path: str | Path | None = None,
    experiments_cfg_path: str | Path | None = None,
) -> dict[str, Any]:
    """Tải cấu hình mặc định, preset model, định nghĩa thí nghiệm và file .env (nếu có python-dotenv).

    Args:
        default_cfg_path: File default.yaml (None = configs/default.yaml).
        models_cfg_path: File models.yaml.
        experiments_cfg_path: File experiments.yaml.

    Returns:
        Dict cấu hình đã gộp (khóa "models" và "experiments").
    """
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass
    default_path = Path(default_cfg_path) if default_cfg_path else PROJECT_ROOT / "configs" / "default.yaml"
    models_path = Path(models_cfg_path) if models_cfg_path else PROJECT_ROOT / "configs" / "models.yaml"
    exp_path = Path(experiments_cfg_path) if experiments_cfg_path else PROJECT_ROOT / "configs" / "experiments.yaml"
    cfg = load_yaml(default_path)
    cfg["models"] = load_yaml(models_path).get("models", {})
    cfg["experiments"] = load_yaml(exp_path).get("experiments", {}) if exp_path.exists() else {}
    return cfg


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Đổi đường dẫn tương đối (so với gốc project) thành tuyệt đối.

    Args:
        relative_or_abs: Đường dẫn.

    Returns:
        Path tuyệt đối.
    """
    p = Path(relative_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def get_env_var(name: str, required: bool = False) -> str | None:
    """Đọc biến môi trường.

    Args:
        name: Tên biến.
        required: Ném lỗi nếu thiếu.

    Returns:
        Giá trị hoặc None.

    Raises:
        EnvironmentError: Thiếu biến bắt buộc.
    """
    val = os.getenv(name)
    if required and not val:
        raise EnvironmentError(
            f"Thiếu biến môi trường '{name}'. Trên Kaggle: Add-ons > Secrets; trên máy: tạo .env từ .env.example."
        )
    return val
