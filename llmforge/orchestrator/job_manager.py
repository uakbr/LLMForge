"""Training job lifecycle management."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..core.config import TrainingJobConfig
from .resource_manager import ResourceManager
from .scheduler import Scheduler, SchedulingRequest

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class JobSpec:
    """Represents a submitted job specification."""

    config: TrainingJobConfig
    created_at: float = field(default_factory=time.time)


@dataclass
class Job:
    job_id: str
    spec: JobSpec
    status: "JobStatus" = field(default="pending")
    message: str = ""
    attempts: int = 0
    last_transition: float = field(default_factory=time.time)


JobStatus = str


@dataclass(frozen=True)
class JobHandle:
    job_id: str


class JobOrchestrator:
    """Coordinates training jobs between scheduler and cluster."""

    def __init__(
        self,
        scheduler: Optional[Scheduler] = None,
        resource_manager: Optional[ResourceManager] = None,
    ) -> None:
        self.scheduler = scheduler or Scheduler()
        self.resource_manager = resource_manager or ResourceManager()
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit_job(self, job_spec: JobSpec) -> JobHandle:
        job_id = str(uuid.uuid4())
        job = Job(job_id=job_id, spec=job_spec)
        with self._lock:
            self._jobs[job_id] = job
        request = SchedulingRequest(job_id=job_id, resources=job_spec.config.resources)
        self.scheduler.enqueue(request)
        log.info("Job %s submitted", job_id)
        return JobHandle(job_id=job_id)

    def get_job_status(self, job_id: str) -> JobStatus:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"Unknown job {job_id}")
            return job.status

    def cancel_job(self, job_id: str) -> None:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Unknown job {job_id}")
            self._jobs[job_id].status = "cancelled"
            self._jobs[job_id].last_transition = time.time()
        self.scheduler.cancel(job_id)
        log.info("Job %s cancelled", job_id)

    def list_jobs(self, filters: Optional[Dict[str, object]] = None) -> List[Job]:
        filters = filters or {}
        with self._lock:
            jobs = list(self._jobs.values())
        status_filter = filters.get("status")
        if status_filter:
            jobs = [job for job in jobs if job.status == status_filter]
        return jobs

    def reconcile(self) -> None:
        """Process scheduling results and update job state."""

        scheduled = self.scheduler.drain_ready()
        for item in scheduled:
            with self._lock:
                job = self._jobs.get(item.job_id)
                if not job:
                    continue
                can_run = self.resource_manager.reserve(item.resources)
                if not can_run:
                    job.status = "queued"
                    continue
                job.status = "running"
                job.last_transition = time.time()
        completed = self.scheduler.drain_completed()
        for job_id, success, message in completed:
            with self._lock:
                job = self._jobs.get(job_id)
                if not job:
                    continue
                job.status = "succeeded" if success else "failed"
                job.message = message
                job.last_transition = time.time()
                self.resource_manager.release(job.spec.config.resources)

    def heartbeat(self) -> None:
        """Periodic orchestrator tick; intended to be run in background."""

        while True:
            self.reconcile()
            time.sleep(1.0)
