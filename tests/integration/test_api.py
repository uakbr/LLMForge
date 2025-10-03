from __future__ import annotations

from fastapi.testclient import TestClient

from llmforge.api.server import create_app


def test_create_job_via_api() -> None:
    app = create_app()
    client = TestClient(app)
    payload = {
        "algorithm": "sft",
        "model": {"name": "gpt2"},
        "dataset": {"name": "synthetic"},
        "training": {"epochs": 1},
    }
    response = client.post("/api/v1/jobs", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["job_id"]
