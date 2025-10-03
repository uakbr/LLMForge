"""Profiler report generation helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from .core import PerformanceProfiler, ProfileReport


class ProfileReporter:
    """Serialize profiler output to various formats."""

    def __init__(self, profiler: PerformanceProfiler) -> None:
        self.profiler = profiler

    def export(self, path: Path, fmt: Literal["json", "text"] = "json") -> Path:
        report = self.profiler.generate_report()
        path.parent.mkdir(parents=True, exist_ok=True)
        if fmt == "json":
            payload = self._to_json(report)
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        else:
            path.write_text(self._to_text(report), encoding="utf-8")
        return path

    def _to_json(self, report: ProfileReport) -> dict:
        return {
            "step_count": report.step_count,
            "total_time": report.total_time,
            "average_step_time": report.average_step_time,
            "gpu_utilization": report.gpu_utilization,
            "memory_usage_mb": report.memory_usage_mb,
            "events": [
                {
                    "name": event.name,
                    "duration": event.duration,
                    "metadata": event.metadata,
                    "step": event.step,
                    "timestamp": event.timestamp,
                }
                for event in report.events
            ],
            "anomalies": [
                {
                    "kind": anomaly.kind,
                    "message": anomaly.message,
                    "step": anomaly.step,
                    "severity": anomaly.severity,
                }
                for anomaly in report.anomalies
            ],
        }

    def _to_text(self, report: ProfileReport) -> str:
        lines = [
            f"Steps: {report.step_count}",
            f"Total time: {report.total_time:.3f}s",
            f"Average step: {report.average_step_time:.3f}s",
            f"GPU util: {report.gpu_utilization}",
            f"Peak memory: {report.memory_usage_mb} MB",
            "Events:",
        ]
        for event in report.events[-20:]:
            lines.append(
                f"  step={event.step} name={event.name} duration={event.duration:.4f}s metadata={event.metadata}"
            )
        if report.anomalies:
            lines.append("Anomalies:")
            for anomaly in report.anomalies:
                lines.append(
                    f"  [{anomaly.severity}] step={anomaly.step} {anomaly.message}"
                )
        return "\n".join(lines)
