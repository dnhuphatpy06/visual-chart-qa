"""Chạy thí nghiệm: đăng ký thí nghiệm, runner (lưu trace/kết quả), môi trường Kaggle.

Usage:
    from src.experiments import run_experiment, finalize_run
"""

from src.experiments.registry import build_system, experiment_config, get_experiment, get_mllm, list_experiments, release_mllm
from src.experiments.runner import finalize_run, run_experiment

__all__ = [
    "build_system",
    "experiment_config",
    "finalize_run",
    "get_experiment",
    "get_mllm",
    "list_experiments",
    "release_mllm",
    "run_experiment",
]
