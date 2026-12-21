"""Baseline trả lời trực tiếp (E1 zero-shot, E2 CoT, E3 model chart-specific).

Usage:
    from src.baselines import DirectBaseline
"""

from src.baselines.direct import DirectBaseline, parse_direct_answer

__all__ = ["DirectBaseline", "parse_direct_answer"]
