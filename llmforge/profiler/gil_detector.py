"""Monitor Python GIL contention."""

from __future__ import annotations

import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque


@dataclass(slots=True)
class GILSample:
    timestamp: float
    wait_time: float


class GILMonitor:
    """Background sampler that estimates GIL contention."""

    def __init__(self, interval: float = 0.5, history: int = 120) -> None:
        self.interval = interval
        self._samples: Deque[GILSample] = deque(maxlen=history)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._running = False

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread.start()

    def stop(self) -> None:
        if not self._running:
            return
        self._stop_event.set()
        self._thread.join(timeout=1.0)
        self._running = False

    def _run(self) -> None:
        while not self._stop_event.is_set():
            before = time.perf_counter()
            time.sleep(self.interval)
            after = time.perf_counter()
            wait_time = max(0.0, after - before - self.interval)
            self._samples.append(GILSample(timestamp=after, wait_time=wait_time))

    def contention_ratio(self) -> float:
        if not self._samples:
            return 0.0
        waits = [sample.wait_time for sample in self._samples]
        return statistics.fmean(waits) / (self.interval + 1e-9)

    def snapshot(self) -> list[GILSample]:
        return list(self._samples)
