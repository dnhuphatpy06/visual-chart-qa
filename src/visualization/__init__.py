"""Hiển thị trace suy luận và báo cáo kết quả (HTML).

Usage:
    from src.visualization import render_trace_html, write_run_report, show_trace
"""

from src.visualization.trace_viewer import render_trace_html, show_trace, write_run_report

__all__ = ["render_trace_html", "show_trace", "write_run_report"]
