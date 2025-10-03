"""Reconciliation logic for TrainingJob resources."""

from __future__ import annotations

import logging
from typing import Dict, Optional

try:
    from kubernetes import client, utils  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    client = None  # type: ignore
    utils = None  # type: ignore

log = logging.getLogger(__name__)


class TrainingJobReconciler:
    """Reconciles TrainingJob custom resources into Kubernetes jobs."""

    def __init__(self, namespace: str = "default") -> None:
        self.namespace = namespace
        if client:
            self.batch_api = client.BatchV1Api()
        else:
            self.batch_api = None

    def reconcile(self, body: Dict[str, object]) -> Dict[str, object]:
        name = body.get("metadata", {}).get("name", "unknown")  # type: ignore[assignment]
        spec = body.get("spec", {})  # type: ignore[assignment]
        status: Dict[str, object] = {"conditions": []}

        if not self.batch_api:
            log.warning("Kubernetes client unavailable; skipping job creation for %s", name)
            status["conditions"].append({"type": "Pending", "reason": "NoClient"})
            return status

        job_manifest = self._build_job_manifest(name, spec)
        if self._job_exists(name):
            log.debug("Job %s already exists", name)
            status["conditions"].append({"type": "Running", "reason": "AlreadyExists"})
            return status

        try:
            self.batch_api.create_namespaced_job(self.namespace, job_manifest)
            status["conditions"].append({"type": "Running", "reason": "Submitted"})
        except Exception as exc:  # pragma: no cover
            log.exception("Failed to create job %s", name)
            status["conditions"].append({"type": "Failed", "reason": str(exc)})
        return status

    def _job_exists(self, name: str) -> bool:
        if not self.batch_api:
            return False
        jobs = self.batch_api.list_namespaced_job(self.namespace, label_selector=f"llmforge-job={name}")
        return any(job.metadata.name == f"llmforge-{name}" for job in jobs.items)

    def _build_job_manifest(self, name: str, spec: Dict[str, object]) -> object:
        container_args = ["llmforge", "train", "--config", "/config/job.yaml"]
        metadata = {"name": f"llmforge-{name}", "labels": {"llmforge-job": name}}
        template_metadata = {"labels": {"llmforge-job": name}}

        if client:
            env = [client.V1EnvVar(name="TORCH_DISTRIBUTED_DEBUG", value="DETAIL")]  # type: ignore[attr-defined]
            container = client.V1Container(
                name="trainer",
                image="ghcr.io/llmforge/trainer:latest",
                args=container_args,
                env=env,
            )
            spec_template = client.V1PodSpec(containers=[container], restart_policy="Never")
            template = client.V1PodTemplateSpec(metadata=client.V1ObjectMeta(labels=template_metadata), spec=spec_template)
            job_spec = client.V1JobSpec(template=template, backoff_limit=3)
            manifest = client.V1Job(metadata=client.V1ObjectMeta(**metadata), spec=job_spec)
            return manifest
        return {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": metadata,
            "spec": {
                "template": {
                    "metadata": {"labels": template_metadata},
                    "spec": {
                        "restartPolicy": "Never",
                        "containers": [
                            {
                                "name": "trainer",
                                "image": "ghcr.io/llmforge/trainer:latest",
                                "args": container_args,
                            }
                        ],
                    },
                },
                "backoffLimit": 3,
            },
        }
