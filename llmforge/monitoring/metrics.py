"""Prometheus metrics exporters."""

from __future__ import annotations

import logging
from contextlib import suppress
from typing import Optional

from prometheus_client import Gauge, Histogram, Counter, CollectorRegistry, push_to_gateway

log = logging.getLogger(__name__)


class MetricsExporter:
    """Exports runtime metrics to Prometheus or Pushgateway."""

    def __init__(self, registry: Optional[CollectorRegistry] = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.training_loss = Gauge(
            "llmforge_training_loss",
            "Current training loss",
            registry=self.registry,
        )
        self.learning_rate = Gauge(
            "llmforge_learning_rate",
            "Current learning rate",
            registry=self.registry,
        )
        self.step_duration = Histogram(
            "llmforge_step_duration_seconds",
            "Distribution of step durations",
            registry=self.registry,
            buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10),
        )
        self.gpu_utilization = Gauge(
            "llmforge_gpu_utilization",
            "GPU utilization percent",
            registry=self.registry,
        )
        self.tokens_per_second = Gauge(
            "llmforge_tokens_per_second",
            "Training throughput (tokens/s)",
            registry=self.registry,
        )
        self.active_jobs = Gauge(
            "llmforge_active_jobs",
            "Number of active jobs",
            registry=self.registry,
        )
        self.queue_depth = Gauge(
            "llmforge_queue_depth",
            "Depth of scheduler queue",
            registry=self.registry,
        )
        self.step_counter = Counter(
            "llmforge_training_steps_total",
            "Number of training steps processed",
            registry=self.registry,
        )
        self.pushgateway: Optional[str] = None

    def observe_step(
        self,
        loss: float,
        learning_rate: float,
        duration_seconds: float,
        tokens_per_second: float,
        gpu_util: Optional[float] = None,
    ) -> None:
        self.training_loss.set(loss)
        self.learning_rate.set(learning_rate)
        self.step_duration.observe(duration_seconds)
        if gpu_util is not None:
            self.gpu_utilization.set(gpu_util)
        self.tokens_per_second.set(tokens_per_second)
        self.step_counter.inc()
        self._push()

    def update_active_jobs(self, count: int) -> None:
        self.active_jobs.set(count)
        self._push()

    def update_queue_depth(self, depth: int) -> None:
        self.queue_depth.set(depth)
        self._push()

    def configure_pushgateway(self, endpoint: str) -> None:
        self.pushgateway = endpoint

    def _push(self) -> None:
        if not self.pushgateway:
            return
        with suppress(Exception):  # pragma: no cover - network errors
            push_to_gateway(self.pushgateway, job="llmforge", registry=self.registry)
