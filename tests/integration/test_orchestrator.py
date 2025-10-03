from __future__ import annotations

from llmforge.core.config import DatasetConfig, ModelConfig, TrainerConfig, TrainingJobConfig
from llmforge.orchestrator.job_manager import JobOrchestrator, JobSpec


def test_submit_and_list_job() -> None:
    orchestrator = JobOrchestrator()
    config = TrainingJobConfig(
        algorithm="sft",
        model=ModelConfig(name="gpt2"),
        dataset=DatasetConfig(name="synthetic"),
        trainer=TrainerConfig(),
    )
    handle = orchestrator.submit_job(JobSpec(config=config))
    jobs = orchestrator.list_jobs({})
    assert any(job.job_id == handle.job_id for job in jobs)
