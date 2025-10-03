"""Kubernetes operator built with Kopf."""

from __future__ import annotations

import logging
from typing import Any, Dict

from .reconciler import TrainingJobReconciler

try:
    import kopf  # type: ignore
except Exception:  # pragma: no cover - kopf optional
    kopf = None  # type: ignore

log = logging.getLogger(__name__)


class TrainingOperator:
    """Wraps Kopf handlers for the TrainingJob CRD."""

    def __init__(self, reconciler: TrainingJobReconciler | None = None) -> None:
        self.reconciler = reconciler or TrainingJobReconciler()

    def run(self) -> None:
        if not kopf:
            raise RuntimeError("kopf library is required to run the operator")

        @kopf.on.create("llmforge.io", "v1alpha1", "trainingjobs")
        def created(spec: Dict[str, Any], name: str, body: Dict[str, Any], **_: Any):  # type: ignore[misc]
            log.info("TrainingJob %s created", name)
            return self.reconciler.reconcile(body)

        @kopf.on.update("llmforge.io", "v1alpha1", "trainingjobs")
        def updated(spec: Dict[str, Any], name: str, body: Dict[str, Any], **_: Any):  # type: ignore[misc]
            log.info("TrainingJob %s updated", name)
            return self.reconciler.reconcile(body)

        @kopf.on.delete("llmforge.io", "v1alpha1", "trainingjobs")
        def deleted(spec: Dict[str, Any], name: str, **_: Any):  # type: ignore[misc]
            log.info("TrainingJob %s deleted", name)

        kopf.run()

    def process_event(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Allow unit tests to call reconciliation without Kopf."""

        return self.reconciler.reconcile(body)
