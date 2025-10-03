from __future__ import annotations

from llmforge.profiler.core import PerformanceProfiler


def test_profiler_detects_spikes() -> None:
    profiler = PerformanceProfiler()
    for step in range(5):
        profiler.start_step(step)
        profiler.end_step()
    profiler.record_event("step-total", duration=10.0, metadata={}, step=6)
    anomalies = profiler.detect_anomalies()
    profiler.shutdown()
    assert anomalies, "Profiler should report anomalies for spikes"
