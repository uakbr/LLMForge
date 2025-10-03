"""Detect performance anomalies in profiling streams."""

from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterable, List

from .core import ProfileEvent


@dataclass(slots=True)
class Anomaly:
    """Represents an anomalous pattern."""

    kind: str
    message: str
    step: int
    severity: str


class AnomalyDetector:
    """Simple streaming anomaly detection for profiler events."""

    def __init__(self, window: int = 50, stddev_threshold: float = 3.0) -> None:
        self.window = window
        self.stddev_threshold = stddev_threshold
        self._step_history: Deque[float] = deque(maxlen=window)
        self._events: List[Anomaly] = []

    def observe(self, event: ProfileEvent) -> None:
        if event.name != "step-total":
            return
        self._step_history.append(event.duration)
        if len(self._step_history) < 5:
            return

        avg = statistics.fmean(self._step_history)
        stdev = statistics.pstdev(self._step_history)
        if stdev == 0:
            return
        if event.duration > avg + self.stddev_threshold * stdev:
            self._events.append(
                Anomaly(
                    kind="spike",
                    message=f"Step duration spike: {event.duration:.3f}s (avg {avg:.3f}s)",
                    step=event.step,
                    severity="high",
                )
            )
        elif event.duration < avg - self.stddev_threshold * stdev:
            self._events.append(
                Anomaly(
                    kind="drop",
                    message=f"Step duration drop: {event.duration:.3f}s (avg {avg:.3f}s)",
                    step=event.step,
                    severity="medium",
                )
            )

    def flush(self) -> List[Anomaly]:
        anomalies = list(self._events)
        self._events.clear()
        return anomalies


def detect_gradual_degradation(series: Iterable[float], threshold: float = 0.2) -> bool:
    """Utility to detect monotonic increases greater than threshold."""

    series = list(series)
    if len(series) < 10:
        return False
    start = statistics.fmean(series[: len(series) // 3])
    end = statistics.fmean(series[-len(series) // 3 :])
    if start == 0:
        return False
    return (end - start) / start >= threshold
