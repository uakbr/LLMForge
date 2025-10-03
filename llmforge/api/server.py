"""FastAPI server exposing LLMForge functionality."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse

from ..core.config import build_training_job_config
from ..monitoring.metrics import MetricsExporter
from ..orchestrator.job_manager import JobOrchestrator, JobSpec
from .schemas import (
    JobListResponse,
    JobRequest,
    JobResponse,
    MetricsResponse,
    ProfileResponse,
    StatusResponse,
)


def create_app() -> FastAPI:
    app = FastAPI(title="LLMForge API", version="0.1.0")
    orchestrator = JobOrchestrator()
    metrics_exporter = MetricsExporter()

    @app.post("/api/v1/jobs", response_model=JobResponse)
    def submit_job(request: JobRequest) -> JobResponse:
        raw: Dict[str, object] = request.dict(by_alias=True)
        config = build_training_job_config(raw)
        handle = orchestrator.submit_job(JobSpec(config=config))
        job = next(job for job in orchestrator.list_jobs({}) if job.job_id == handle.job_id)
        return JobResponse(job_id=handle.job_id, status=job.status, config=raw)

    @app.get("/api/v1/jobs", response_model=JobListResponse)
    def list_jobs() -> JobListResponse:
        jobs = [
            JobResponse(job_id=job.job_id, status=job.status, config={})
            for job in orchestrator.list_jobs({})
        ]
        return JobListResponse(jobs=jobs)

    @app.get("/api/v1/jobs/{job_id}", response_model=JobResponse)
    def get_job(job_id: str) -> JobResponse:
        jobs = orchestrator.list_jobs({})
        job = next((job for job in jobs if job.job_id == job_id), None)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return JobResponse(job_id=job.job_id, status=job.status, config={})

    @app.delete("/api/v1/jobs/{job_id}", response_model=StatusResponse)
    def cancel_job(job_id: str) -> StatusResponse:
        try:
            orchestrator.cancel_job(job_id)
        except KeyError as exc:  # pragma: no cover - defensive
            raise HTTPException(status_code=404, detail=str(exc))
        return StatusResponse(status="cancelled")

    @app.get("/api/v1/jobs/{job_id}/metrics", response_model=MetricsResponse)
    def job_metrics(job_id: str) -> MetricsResponse:
        return MetricsResponse(
            metrics={
                "active_jobs": float(len(orchestrator.list_jobs({}))),
                "queue_depth": float(orchestrator.scheduler.queue_depth()),
            }
        )

    @app.get("/api/v1/jobs/{job_id}/profile", response_model=ProfileResponse)
    def job_profile(job_id: str) -> ProfileResponse:
        profile_path = Path("profiles") / f"{job_id}.json"
        if profile_path.exists():
            data = json.loads(profile_path.read_text(encoding="utf-8"))
            return ProfileResponse(report=data)
        raise HTTPException(status_code=404, detail="Profile not found")

    @app.get("/api/v1/jobs/{job_id}/logs")
    def job_logs(job_id: str) -> PlainTextResponse:
        return PlainTextResponse(f"Logs for job {job_id} are not implemented", status_code=200)

    @app.middleware("http")
    async def update_metrics(request, call_next):  # type: ignore
        response = await call_next(request)
        metrics_exporter.update_active_jobs(len(orchestrator.list_jobs({})))
        metrics_exporter.update_queue_depth(orchestrator.scheduler.queue_depth())
        return response

    return app


app = create_app()
