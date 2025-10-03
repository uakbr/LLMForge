"""Performance profiler for training loops."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from .anomaly import Anomaly, AnomalyDetector
from .gil_detector import GILMonitor


@dataclass(slots=True)
class ProfileEvent:
    """Represents a timed event."""

    name: str
    duration: float
    metadata: Dict[str, object]
    step: int
    timestamp: float


@dataclass(slots=True)
class ProfileReport:
    """Aggregated profile results."""

    step_count: int
    total_time: float
    average_step_time: float
    gpu_utilization: Optional[float]
    memory_usage_mb: Optional[float]
    events: List[ProfileEvent] = field(default_factory=list)
    anomalies: List[Anomaly] = field(default_factory=list)


class PerformanceProfiler:
    """Collects runtime metrics with minimal overhead."""

    def __init__(self, sampling_interval: float = 0.5) -> None:
        self.events: List[ProfileEvent] = []
        self._current_step: Optional[int] = None
        self._step_start_ts: Optional[float] = None
        self._detector = AnomalyDetector()
        self._gil_monitor = GILMonitor(interval=sampling_interval)
        self._gil_monitor.start()
        self._step_durations: List[float] = []

    def start_step(self, step_num: int) -> None:
        self._current_step = step_num
        self._step_start_ts = time.perf_counter()

    def end_step(self) -> None:
        if self._step_start_ts is None or self._current_step is None:
            return
        duration = time.perf_counter() - self._step_start_ts
        self._step_durations.append(duration)
        self.record_event(
            name="step-total",
            duration=duration,
            metadata={},
            step=self._current_step,
            auto_timestamp=False,
        )
        self._current_step = None
        self._step_start_ts = None

    def record_event(
        self,
        name: str,
        duration: float,
        metadata: Optional[Dict[str, object]] = None,
        step: Optional[int] = None,
        auto_timestamp: bool = True,
    ) -> None:
        event = ProfileEvent(
            name=name,
            duration=duration,
            metadata=metadata or {},
            step=step if step is not None else (self._current_step or -1),
            timestamp=time.time() if auto_timestamp else (self._step_start_ts or time.time()),
        )
        self.events.append(event)
        self._detector.observe(event)

    def detect_anomalies(self) -> List[Anomaly]:
        return self._detector.flush()

    def _gpu_metrics(self) -> tuple[Optional[float], Optional[float]]:
        if not torch.cuda.is_available():
            return None, None
        util = torch.cuda.utilization(device=torch.cuda.current_device()) if hasattr(torch.cuda, "utilization") else None
        mem = torch.cuda.max_memory_allocated() / (1024 * 1024)
        return util, mem

    def generate_report(self) -> ProfileReport:
        total_time = sum(self._step_durations)
        avg_step = statistics.fmean(self._step_durations) if self._step_durations else 0.0
        util, mem = self._gpu_metrics()
        report = ProfileReport(
            step_count=len(self._step_durations),
            total_time=total_time,
            average_step_time=avg_step,
            gpu_utilization=util,
            memory_usage_mb=mem,
            events=list(self.events),
            anomalies=self.detect_anomalies(),
        )
        return report

    def shutdown(self) -> None:
        self._gil_monitor.stop()
