"""Distributed training helpers."""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .config import DistributedConfig

log = logging.getLogger(__name__)


@dataclass(slots=True)
class ProcessGroupContext:
    """Represents a distributed process group lifetime."""

    initialized: bool
    world_size: int
    rank: int
    local_rank: int

    def barrier(self) -> None:
        if self.initialized:
            dist.barrier()


def init_distributed(config: DistributedConfig) -> ProcessGroupContext:
    """Initialize torch distributed according to config."""

    if config.world_size <= 1 or dist.is_initialized():
        return ProcessGroupContext(
            initialized=dist.is_initialized(),
            world_size=config.world_size,
            rank=config.rank,
            local_rank=config.local_rank,
        )

    os.environ.setdefault("RANK", str(config.rank))
    os.environ.setdefault("WORLD_SIZE", str(config.world_size))
    os.environ.setdefault("LOCAL_RANK", str(config.local_rank))

    log.info(
        "Initializing process group backend=%s world_size=%s rank=%s",
        config.backend,
        config.world_size,
        config.rank,
    )

    dist.init_process_group(
        backend=config.backend.value,
        init_method=config.init_method,
        world_size=config.world_size,
        rank=config.rank,
    )

    if torch.cuda.is_available():
        torch.cuda.set_device(config.local_rank)

    return ProcessGroupContext(
        initialized=True,
        world_size=config.world_size,
        rank=config.rank,
        local_rank=config.local_rank,
    )


def cleanup_distributed() -> None:
    """Tear down torch distributed if initialized."""

    if dist.is_initialized():
        dist.destroy_process_group()


@contextmanager
def distributed_context(config: DistributedConfig):
    """Context manager that initializes and tears down distributed state."""

    ctx = init_distributed(config)
    try:
        yield ctx
    finally:
        cleanup_distributed()
