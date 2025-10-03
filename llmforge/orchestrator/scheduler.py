"""Priority scheduler for training jobs."""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(order=True)
class SchedulingRequest:
    """Information required for scheduling a job."""

    sort_index: Tuple[int, float] = field(init=False, repr=False)
    priority: int
    submit_time: float
    job_id: str = field(compare=False)
    resources: Dict[str, object] = field(compare=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.sort_index = (-self.priority, self.submit_time)


class Scheduler:
    """Basic priority queue scheduler with gang scheduling semantics."""

    def __init__(self) -> None:
        self._queue: List[SchedulingRequest] = []
        self._cancelled: set[str] = set()
        self._completed: List[Tuple[str, bool, str]] = []

    def enqueue(self, request: SchedulingRequest) -> None:
        heapq.heappush(self._queue, request)

    def cancel(self, job_id: str) -> None:
        self._cancelled.add(job_id)

    def mark_completed(self, job_id: str, success: bool, message: str = "") -> None:
        self._completed.append((job_id, success, message))

    def drain_ready(self, limit: Optional[int] = None) -> List[SchedulingRequest]:
        ready: List[SchedulingRequest] = []
        while self._queue and (limit is None or len(ready) < limit):
            request = heapq.heappop(self._queue)
            if request.job_id in self._cancelled:
                self._cancelled.remove(request.job_id)
                continue
            ready.append(request)
        return ready

    def drain_completed(self) -> List[Tuple[str, bool, str]]:
        completed = list(self._completed)
        self._completed.clear()
        return completed

    def peek(self) -> Optional[SchedulingRequest]:
        return self._queue[0] if self._queue else None

    def queue_depth(self) -> int:
        return len(self._queue)
