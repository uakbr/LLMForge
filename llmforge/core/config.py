"""Configuration models for LLMForge training components."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Optional


class DistributedBackend(str, Enum):
    """Supported distributed backends."""

    NCCL = "nccl"
    GLOO = "gloo"
    MPI = "mpi"


@dataclass(slots=True)
class CheckpointConfig:
    """Configuration for checkpointing behavior."""

    interval_steps: int = 500
    output_path: Path = Path("./checkpoints")
    keep_last_n: int = 3


@dataclass(slots=True)
class ProfilingConfig:
    """Configuration for performance profiling."""

    enabled: bool = True
    interval_steps: int = 100
    anomaly_threshold: float = 3.0
    export_path: Optional[Path] = None


@dataclass(slots=True)
class DistributedConfig:
    """Configuration for distributed training."""

    world_size: int = 1
    rank: int = 0
    local_rank: int = 0
    backend: DistributedBackend = DistributedBackend.NCCL
    init_method: str = "env://"
    fsdp: bool = False
    gradient_accumulation_steps: int = 1


@dataclass(slots=True)
class OptimizerConfig:
    """Configuration for optimizer hyperparameters."""

    learning_rate: float = 2e-5
    weight_decay: float = 0.0
    betas: Optional[tuple[float, float]] = (0.9, 0.999)
    eps: float = 1e-8
    max_grad_norm: Optional[float] = 1.0


@dataclass(slots=True)
class TrainerConfig:
    """Top level configuration for the distributed trainer."""

    epochs: int = 3
    batch_size: int = 4
    max_steps: Optional[int] = None
    precision: str = "fp16"
    checkpointing: CheckpointConfig = field(default_factory=CheckpointConfig)
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    gradient_clipping: bool = True
    log_interval: int = 10
    seed: int = 42
    compile_model: bool = False
    extra_config: Dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class DatasetConfig:
    """Configuration for dataset loading."""

    name: str
    split: str = "train"
    streaming: bool = False
    cache_dir: Optional[Path] = None
    preprocessing_fn: Optional[str] = None
    tokenizer_name: Optional[str] = None
    max_length: Optional[int] = None


@dataclass(slots=True)
class ModelConfig:
    """Configuration for model loading."""

    name: str
    revision: Optional[str] = None
    trust_remote_code: bool = False
    use_auth_token: Optional[str] = None
    gradient_checkpointing: bool = True


@dataclass(slots=True)
class TrainingJobConfig:
    """Aggregate configuration used by job orchestrator and CLI."""

    algorithm: str
    model: ModelConfig
    dataset: DatasetConfig
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    resources: Dict[str, object] = field(default_factory=dict)
    metadata: Dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class TrainingState:
    """Serializable state for checkpointing and monitoring."""

    step: int
    epoch: int
    samples_seen: int
    best_metric: Optional[float]
    extra: Dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class SchedulerPolicy:
    """Policy definition for the scheduler."""

    priority: int = 0
    queue: str = "default"
    max_retry: int = 3
    preemptible: bool = False
    tags: List[str] = field(default_factory=list)


def build_training_job_config(raw: Dict[str, object]) -> TrainingJobConfig:
    """Construct a :class:`TrainingJobConfig` from raw dictionary input."""

    model_cfg = ModelConfig(**raw["model"])
    dataset_cfg = DatasetConfig(**raw["dataset"])

    trainer_dict = raw.get("training", {})
    trainer_cfg = TrainerConfig(
        epochs=trainer_dict.get("epochs", 3),
        batch_size=trainer_dict.get("batchSize", 4),
        max_steps=trainer_dict.get("maxSteps"),
        precision=trainer_dict.get("precision", "fp16"),
        checkpointing=CheckpointConfig(
            interval_steps=trainer_dict.get("checkpointing", {}).get("interval", 500),
            output_path=Path(trainer_dict.get("checkpointing", {}).get("path", "./checkpoints")),
            keep_last_n=trainer_dict.get("checkpointing", {}).get("keep", 3),
        ),
        profiling=ProfilingConfig(
            enabled=trainer_dict.get("profiling", {}).get("enabled", True),
            interval_steps=trainer_dict.get("profiling", {}).get("interval", 100),
            anomaly_threshold=trainer_dict.get("profiling", {}).get("threshold", 3.0),
            export_path=Path(trainer_dict.get("profiling", {}).get("path"))
            if trainer_dict.get("profiling", {}).get("path")
            else None,
        ),
        distributed=DistributedConfig(
            world_size=trainer_dict.get("distributed", {}).get("worldSize", 1),
            backend=DistributedBackend(trainer_dict.get("distributed", {}).get("backend", "nccl")),
            gradient_accumulation_steps=trainer_dict.get("distributed", {}).get("gradientAccumulation", 1),
        ),
        optimizer=OptimizerConfig(
            learning_rate=trainer_dict.get("learningRate", 2e-5),
            weight_decay=trainer_dict.get("weightDecay", 0.0),
        ),
        gradient_clipping=trainer_dict.get("gradientClipping", True),
        log_interval=trainer_dict.get("logInterval", 10),
        seed=trainer_dict.get("seed", 42),
        compile_model=trainer_dict.get("compileModel", False),
    )

    return TrainingJobConfig(
        algorithm=raw.get("algorithm", "sft"),
        model=model_cfg,
        dataset=dataset_cfg,
        trainer=trainer_cfg,
        resources=raw.get("resources", {}),
        metadata=raw.get("metadata", {}),
    )
