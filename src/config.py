"""Tiện ích tải cấu hình YAML và biến môi trường cho toàn bộ dự án."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_project_config(
    default_cfg_path: str | Path | None = None,
    models_cfg_path: str | Path | None = None,
) -> dict[str, Any]:
    """Tải cấu hình mặc định, danh sách preset model và file .env."""
    load_dotenv(PROJECT_ROOT / ".env")
    default_path = Path(default_cfg_path) if default_cfg_path else PROJECT_ROOT / "configs" / "default.yaml"
    models_path = Path(models_cfg_path) if models_cfg_path else PROJECT_ROOT / "configs" / "models.yaml"

    cfg = load_yaml(default_path)
    models_cfg = load_yaml(models_path)
    cfg["models"] = models_cfg.get("models", {})
    return cfg


def resolve_path(relative_or_abs: str | Path) -> Path:
    p = Path(relative_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def get_env_var(name: str, required: bool = False) -> str | None:
    val = os.getenv(name)
    if required and not val:
        raise EnvironmentError(
            f"Thiếu biến môi trường '{name}'. Hãy tạo file .env từ .env.example và điền API key."
        )
    return val
