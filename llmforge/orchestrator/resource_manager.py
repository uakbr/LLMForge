"""Resource accounting for scheduling."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Mapping


class ResourceManager:
    """Simple resource tracker used by the scheduler."""

    def __init__(self, totals: Mapping[str, float] | None = None) -> None:
        self._totals = defaultdict(float, totals or {"gpus": 4.0, "cpus": 32.0, "memory": 256.0})
        self._used = defaultdict(float)

    def reserve(self, request: Mapping[str, object]) -> bool:
        if not request:
            return True
        if not self._has_capacity(request):
            return False
        for key, value in request.items():
            if isinstance(value, (int, float)):
                self._used[key] += float(value)
        return True

    def release(self, request: Mapping[str, object]) -> None:
        if not request:
            return
        for key, value in request.items():
            if isinstance(value, (int, float)):
                self._used[key] = max(0.0, self._used[key] - float(value))

    def _has_capacity(self, request: Mapping[str, object]) -> bool:
        for key, value in request.items():
            if not isinstance(value, (int, float)):
                continue
            if self._used[key] + float(value) > self._totals[key]:
                return False
        return True

    def utilization(self) -> Dict[str, float]:
        return {
            key: self._used[key] / self._totals[key] if self._totals[key] else 0.0
            for key in self._totals
        }
