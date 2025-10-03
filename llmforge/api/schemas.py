"""Pydantic schemas for API payloads."""

from __future__ import annotations

from typing import Dict, Optional

from pydantic import BaseModel, Field


class ModelSpec(BaseModel):
    name: str
    revision: Optional[str] = None


class DatasetSpec(BaseModel):
    name: str
    split: str = "train"


class TrainingSpec(BaseModel):
    epochs: int = 3
    batchSize: int = Field(4, alias="batch_size")
    learningRate: float = Field(2e-5, alias="learning_rate")


class JobRequest(BaseModel):
    algorithm: str = "sft"
    model: ModelSpec
    dataset: DatasetSpec
    training: Dict[str, object] = Field(default_factory=dict)
    resources: Dict[str, object] = Field(default_factory=dict)
    metadata: Dict[str, object] = Field(default_factory=dict)


class JobResponse(BaseModel):
    job_id: str
    status: str
    config: Dict[str, object]


class JobListResponse(BaseModel):
    jobs: list[JobResponse]


class StatusResponse(BaseModel):
    status: str


class MetricsResponse(BaseModel):
    metrics: Dict[str, float]


class ProfileResponse(BaseModel):
    report: Dict[str, object]
