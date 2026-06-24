"""Tiny helpers for ``torchrun``-launched DistributedDataParallel runs.

The contract is the standard one:

* ``torchrun`` (or any launcher that follows the PyTorch env-var
  convention) sets ``RANK``, ``WORLD_SIZE``, ``LOCAL_RANK``,
  ``MASTER_ADDR`` and ``MASTER_PORT`` in every worker process.
* ``WORLD_SIZE`` absent (or equal to 1) means a single-process run, in
  which case ``setup()`` is a no-op and the rest of the helpers behave
  as if there were one rank.

This module is intentionally small so the rest of the trainer can stay
readable; nothing here is specific to this codebase.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist


def is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def get_rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


def get_world_size() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return int(os.environ.get("WORLD_SIZE", "1"))


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def is_main_process() -> bool:
    return get_rank() == 0


def setup() -> torch.device:
    """Initialise the process group (if needed) and return the local device."""
    if is_distributed():
        local_rank = get_local_rank()
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            backend = "nccl"
            device = torch.device("cuda", local_rank)
        else:
            backend = "gloo"
            device = torch.device("cpu")
        dist.init_process_group(backend=backend)
        return device

    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def cleanup() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    """Average ``tensor`` across ranks in-place when distributed; no-op otherwise."""
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor /= dist.get_world_size()
    return tensor
