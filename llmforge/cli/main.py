"""Typer-based CLI for LLMForge."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict

import torch
import typer
import yaml
from rich.console import Console
from rich.table import Table
from torch.utils.data import DataLoader

from ..algorithms import DPOAlgorithm, LoraAlgorithm, SFTAlgorithm
from ..core.config import TrainerConfig, build_training_job_config
from ..core.trainer import DistributedTrainer
from ..monitoring.metrics import MetricsExporter
from ..orchestrator.job_manager import JobOrchestrator, JobSpec
from ..profiler.core import PerformanceProfiler
from ..profiler.reporter import ProfileReporter
from ..testing.synthetic_data import SyntheticSequenceDataset

console = Console()
app = typer.Typer(help="LLMForge command line interface")
log = logging.getLogger(__name__)

_orchestrator = JobOrchestrator()


def _load_config(path: Path) -> Dict[str, object]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "spec" in data:
        return data["spec"]
    return data


@app.command()
def train(config: Path = typer.Argument(..., exists=True, readable=True)) -> None:
    """Submit a training job to the orchestrator."""

    spec_dict = _load_config(config)
    job_config = build_training_job_config(spec_dict)
    job_handle = _orchestrator.submit_job(JobSpec(config=job_config))
    console.print(f"Submitted job [bold]{job_handle.job_id}[/bold]")


@app.command()
def list(status: str = typer.Option(None, help="Filter by status")) -> None:
    """List jobs managed by the orchestrator."""

    filters = {"status": status} if status else None
    jobs = _orchestrator.list_jobs(filters)
    table = Table("Job ID", "Status", "Algorithm", "Created", title="Jobs")
    for job in jobs:
        table.add_row(job.job_id, job.status, job.spec.config.algorithm, f"{job.spec.created_at:.0f}")
    console.print(table)


@app.command()
def describe(job_id: str) -> None:
    """Show details of a job."""

    job = next((job for job in _orchestrator.list_jobs({}) if job.job_id == job_id), None)
    if not job:
        raise typer.BadParameter(f"Unknown job {job_id}")
    payload = {
        "job_id": job.job_id,
        "status": job.status,
        "config": job.spec.config,
    }
    console.print_json(json.dumps(payload, default=lambda o: o.__dict__))


@app.command()
def logs(job_id: str, follow: bool = typer.Option(False, "--follow", "-f")) -> None:
    """Stream logs for a job (placeholder)."""

    console.print(f"Logs for job {job_id} are not implemented in this prototype.")
    if follow:
        console.print("Following logs is currently unsupported.")


@app.command()
def checkpoint(
    job_id: str,
    step: int = typer.Option(..., help="Checkpoint step number"),
    output: Path = typer.Option(Path("./checkpoint"), help="Destination directory"),
) -> None:
    """Download a checkpoint (simulated)."""

    output.mkdir(parents=True, exist_ok=True)
    (output / f"{job_id}-step-{step}.txt").write_text("Checkpoint placeholder", encoding="utf-8")
    console.print(f"Checkpoint written to {output}")


@app.command("profile")
def profile_analyze(
    job_id: str,
    profile_path: Path = typer.Option(Path("./profile.json"), help="Profile file"),
    output: Path = typer.Option(Path("./report.json"), help="Analysis output"),
) -> None:
    """Analyze profile data and emit a report."""

    profiler = PerformanceProfiler()
    if profile_path.exists():
        for event in json.loads(profile_path.read_text(encoding="utf-8")).get("events", []):
            profiler.record_event(
                event["name"],
                event["duration"],
                metadata=event.get("metadata"),
                step=event.get("step"),
            )
    reporter = ProfileReporter(profiler)
    reporter.export(output, fmt="json")
    profiler.shutdown()
    console.print(f"Report generated at {output}")


def _resolve_algorithm(name: str):
    name = name.lower()
    if name == "sft":
        return SFTAlgorithm()
    if name == "lora":
        return LoraAlgorithm()
    if name == "dpo":
        return DPOAlgorithm()
    raise typer.BadParameter(f"Unknown algorithm {name}")


def _load_model(model_name: str):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_name)


def _prepare_dataloader(dataset_name: str, batch_size: int) -> DataLoader:
    if dataset_name == "synthetic":
        dataset = SyntheticSequenceDataset(length=32)
        return DataLoader(dataset, batch_size=batch_size)
    from datasets import load_dataset
    from transformers import AutoTokenizer, default_data_collator

    dataset = load_dataset(dataset_name, split="train[:64]")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    def preprocess(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=64)

    processed = dataset.map(preprocess, batched=True)
    processed.set_format(type="torch", columns=["input_ids", "attention_mask"])
    return DataLoader(processed, batch_size=batch_size, collate_fn=default_data_collator)


@app.command()
def train_local(
    algorithm: str = typer.Option("sft"),
    model: str = typer.Option("gpt2"),
    dataset: str = typer.Option("synthetic"),
    epochs: int = typer.Option(1),
    batch_size: int = typer.Option(2, min=1),
    learning_rate: float = typer.Option(5e-5),
    max_steps: int = typer.Option(10),
) -> None:
    """Run a local training job without Kubernetes."""

    trainer_cfg = TrainerConfig(epochs=epochs, batch_size=batch_size, max_steps=max_steps)
    trainer = DistributedTrainer(trainer_cfg, profiler=PerformanceProfiler())
    algo = _resolve_algorithm(algorithm)
    model_obj = _load_model(model)
    dataloader = _prepare_dataloader(dataset, batch_size)
    optimizer = torch.optim.AdamW(model_obj.parameters(), lr=learning_rate)

    trainer.train(algo, model_obj, optimizer, dataloader)
    reporter = ProfileReporter(trainer.profiler)
    report_path = Path("./profile-report.json")
    reporter.export(report_path)
    trainer.profiler.shutdown()
    console.print(f"Training finished. Report at {report_path}")


@app.command()
def metrics(pushgateway: str = typer.Option(None)) -> None:
    """Expose current orchestrator metrics."""

    exporter = MetricsExporter()
    if pushgateway:
        exporter.configure_pushgateway(pushgateway)
    exporter.update_active_jobs(len(_orchestrator.list_jobs({})))
    exporter.update_queue_depth(_orchestrator.scheduler.queue_depth())
    console.print("Metrics exported")


def main() -> None:
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
