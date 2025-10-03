"""Distributed training loop implementation."""

from __future__ import annotations

import contextlib
import logging
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Iterable, Iterator, Optional

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from ..algorithms.base import FineTuningAlgorithm
from ..profiler.core import PerformanceProfiler
from .checkpointing import cleanup_checkpoints, load_checkpoint, save_checkpoint
from .config import TrainerConfig, TrainingState
from .distributed import ProcessGroupContext, distributed_context

log = logging.getLogger(__name__)


@dataclass(slots=True)
class TrainerRuntime:
    """Mutable runtime state used during training."""

    epoch: int = 0
    step: int = 0
    samples_seen: int = 0
    best_metric: Optional[float] = None


class DistributedTrainer:
    """Core training orchestrator supporting distributed execution."""

    def __init__(
        self,
        config: TrainerConfig,
        profiler: Optional[PerformanceProfiler] = None,
    ) -> None:
        self.config = config
        self.profiler = profiler or PerformanceProfiler()
        self.runtime = TrainerRuntime()
        self._process_context: Optional[ProcessGroupContext] = None
        self._history: Deque[float] = deque(maxlen=100)
        self._model: Optional[nn.Module] = None
        self._optimizer: Optional[Optimizer] = None
        self._alg: Optional[FineTuningAlgorithm] = None

    def setup_components(
        self,
        algorithm: FineTuningAlgorithm,
        base_model: nn.Module,
        optimizer: Optimizer,
    ) -> nn.Module:
        """Prepare model and optimizer for training."""

        log.info("Preparing model with algorithm %s", algorithm.__class__.__name__)
        model = algorithm.prepare_model(base_model)
        trainable = list(algorithm.get_trainable_parameters())
        if trainable:
            existing = {id(param) for group in optimizer.param_groups for param in group["params"]}
            missing = [param for param in trainable if id(param) not in existing]
            if missing:
                optimizer.add_param_group({"params": missing})

        if torch.cuda.is_available():
            model = model.cuda()

        if self.config.compile_model and hasattr(torch, "compile"):
            with contextlib.suppress(RuntimeError):
                model = torch.compile(model)  # type: ignore[attr-defined]

        if self.config.distributed.world_size > 1:
            if self.config.distributed.fsdp:
                from torch.distributed.fsdp import FullyShardedDataParallel

                model = FullyShardedDataParallel(model)
            else:
                model = nn.parallel.DistributedDataParallel(
                    model,
                    device_ids=[self.config.distributed.local_rank]
                    if torch.cuda.is_available()
                    else None,
                    broadcast_buffers=False,
                )
        self._model = model
        self._optimizer = optimizer
        self._alg = algorithm
        return model

    def _prepare_dataloader(self, dataset: Iterable) -> Iterator:
        if isinstance(dataset, DataLoader):
            return iter(dataset)
        return iter(dataset)

    def train(
        self,
        algorithm: FineTuningAlgorithm,
        model: nn.Module,
        optimizer: Optimizer,
        dataloader: DataLoader,
        epochs: Optional[int] = None,
    ) -> TrainingState:
        """Run the training loop."""

        epochs = epochs or self.config.epochs
        pg_config = self.config.distributed

        with distributed_context(pg_config) as ctx:
            self._process_context = ctx
            prepared_model = self.setup_components(algorithm, model, optimizer)
            scaler = torch.cuda.amp.GradScaler(enabled=self.config.precision == "fp16")
            self.runtime = TrainerRuntime()

            for epoch in range(epochs):
                self.runtime.epoch = epoch
                self._train_one_epoch(prepared_model, dataloader, scaler)
                if self.config.max_steps and self.runtime.step >= self.config.max_steps:
                    break

        return self.get_training_state()

    def _train_one_epoch(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        scaler: torch.cuda.amp.GradScaler,
    ) -> None:
        assert self._alg is not None
        assert self._optimizer is not None

        accumulation_steps = max(1, self.config.distributed.gradient_accumulation_steps)
        dataset_iter = self._prepare_dataloader(dataloader)
        model.train()

        for batch in dataset_iter:
            start_time = time.perf_counter()
            self.profiler.start_step(self.runtime.step)
            with torch.cuda.amp.autocast(enabled=self.config.precision == "fp16"):
                loss = self._alg.compute_loss(model, batch)

            loss = loss / accumulation_steps
            scaler.scale(loss).backward()

            if (self.runtime.step + 1) % accumulation_steps == 0:
                if self.config.gradient_clipping:
                    scaler.unscale_(self._optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        list(self._alg.get_trainable_parameters()),
                        self.config.optimizer.max_grad_norm or 1.0,
                    )
                scaler.step(self._optimizer)
                scaler.update()
                self._optimizer.zero_grad(set_to_none=True)

            step_duration = time.perf_counter() - start_time
            self.profiler.end_step()
            self.profiler.record_event(
                "step",
                duration=step_duration,
                metadata={"loss": float(loss.detach().cpu())},
            )
            self.runtime.step += 1
            self.runtime.samples_seen += self.config.batch_size
            self._history.append(float(loss.detach().cpu()))

            if self.runtime.step % self.config.checkpointing.interval_steps == 0:
                self._handle_checkpoint(model)

            if self.runtime.step % self.config.log_interval == 0:
                avg_loss = sum(self._history) / len(self._history)
                log.info(
                    "Epoch %s Step %s Loss %.4f Duration %.3fs",
                    self.runtime.epoch,
                    self.runtime.step,
                    avg_loss,
                    step_duration,
                )

            if self.config.max_steps and self.runtime.step >= self.config.max_steps:
                break

    def _handle_checkpoint(self, model: nn.Module) -> None:
        output_path = self.config.checkpointing.output_path
        optimizer_state = self._optimizer.state_dict() if self._optimizer else {}
        state = self.get_training_state()
        metadata = {"epoch": self.runtime.epoch}
        save_checkpoint(
            output_path,
            model.state_dict(),
            optimizer_state,
            state,
            metadata,
        )
        cleanup_checkpoints(self.config.checkpointing, state.step)

    def get_training_state(self) -> TrainingState:
        return TrainingState(
            step=self.runtime.step,
            epoch=self.runtime.epoch,
            samples_seen=self.runtime.samples_seen,
            best_metric=self.runtime.best_metric,
        )

    def save_checkpoint(self, path: str, metadata: Optional[dict] = None) -> Path:
        assert self._model is not None
        metadata = metadata or {}
        return save_checkpoint(
            Path(path),
            self._model.state_dict(),
            self._optimizer.state_dict() if self._optimizer else {},
            self.get_training_state(),
            metadata,
        )

    def load_checkpoint(self, path: str) -> None:
        payload = load_checkpoint(Path(path))
        if self._model is not None:
            self._model.load_state_dict(payload["model"])  # type: ignore[arg-type]
        if self._optimizer is not None:
            self._optimizer.load_state_dict(payload["optimizer"])  # type: ignore[arg-type]
        self.runtime = payload["state"]  # type: ignore[assignment]

    def set_best_metric(self, metric: float) -> None:
        if self.runtime.best_metric is None or metric < self.runtime.best_metric:
            self.runtime.best_metric = metric

    def get_process_context(self) -> Optional[ProcessGroupContext]:
        return self._process_context
