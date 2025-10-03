# API Reference

The FastAPI server (see `llmforge.api.server`) exposes REST endpoints under `/api/v1`.

## POST /api/v1/jobs

Submit a training job.

```json
{
  "algorithm": "sft",
  "model": {"name": "gpt2"},
  "dataset": {"name": "synthetic"},
  "training": {"epochs": 1}
}
```

Returns the job identifier and current status.

## GET /api/v1/jobs

List jobs managed by the orchestrator.

## GET /api/v1/jobs/{id}

Retrieve job details. Returns 404 if the job does not exist.

## DELETE /api/v1/jobs/{id}

Cancel a job. The orchestrator transitions the job to `cancelled` state and removes it from the queue.

## GET /api/v1/jobs/{id}/metrics

Get aggregated metrics for the job (active jobs, queue depth). Extend this endpoint to surface job-specific metrics.

## GET /api/v1/jobs/{id}/profile

Download a generated profiling report (JSON). Reports are stored in `profiles/{job_id}.json` by convention.

## GET /api/v1/jobs/{id}/logs

Placeholder endpoint for log streaming.

## Authentication

The current prototype exposes endpoints without authentication. Integrate with an API gateway or service mesh to apply RBAC and TLS in production.
