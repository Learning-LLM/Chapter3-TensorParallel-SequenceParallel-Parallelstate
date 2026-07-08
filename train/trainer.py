"""Training loop with tensor + data parallelism (no DDP wrapper).

Megatron-style training does not wrap the model in ``DistributedDataParallel``
when tensor parallelism is enabled — TP layers already insert the correct
collectives in backward, and we manually average gradients across the **data
parallel** group after each step.

With ``tensor_model_parallel_size > 1``, each TP group processes the same
micro-batch but owns a shard of the weights (and, with sequence parallelism, a
shard of the sequence). Different DP ranks see different batch shards via
``DistributedSampler``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler

from model import parallel_state as mpu
from model.transformer import Transformer

from .distributed import (
    all_reduce_mean,
    get_data_parallel_rank,
    get_data_parallel_world_size,
    get_world_size,
    is_distributed,
    is_main_process,
    sync_gradients,
    verify_initial_parameter_consistency,
)


@dataclass
class TrainArgs:
    output_dir: str = "checkpoints"
    num_steps: int = 1000
    batch_size: int = 8
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    log_every: int = 20
    save_every: int = 500
    seed: int = 0
    use_amp: bool = True


def _lr_at(step: int, args: TrainArgs) -> float:
    if step < args.warmup_steps:
        return args.learning_rate * (step + 1) / max(1, args.warmup_steps)
    progress = (step - args.warmup_steps) / max(1, args.num_steps - args.warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    min_lr = args.learning_rate * args.min_lr_ratio
    return min_lr + 0.5 * (args.learning_rate - min_lr) * (1.0 + math.cos(math.pi * progress))


def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def _build_optimizer(model: torch.nn.Module, args: TrainArgs) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=args.learning_rate, betas=(args.beta1, args.beta2))


def _log(msg: str) -> None:
    if is_main_process():
        print(msg, flush=True)


def _save_checkpoint(model: Transformer, path: Path, step: int) -> None:
    """Write this rank's TP shard.

    Under tensor parallelism the "full" model is partitioned across the TP
    group: each rank's ``state_dict()`` holds only its slice of every
    column/row-parallel weight (plus identical copies of the replicated params
    like LayerNorm). Saving only global rank 0 would therefore persist an
    incomplete model. Instead every TP rank writes its own shard file, tagged
    with its TP rank, and the shards together reconstitute the model.
    """
    tp_rank = mpu.get_tensor_model_parallel_rank()
    tp_size = mpu.get_tensor_model_parallel_world_size()
    torch.save(
        {"model": model.state_dict(), "step": step, "tp_rank": tp_rank, "tp_size": tp_size},
        path,
    )


def train(
    model: Transformer,
    dataset: torch.utils.data.Dataset,
    args: TrainArgs,
    device: torch.device,
) -> None:
    dp_rank = get_data_parallel_rank()
    dp_world_size = get_data_parallel_world_size()
    world_size = get_world_size()
    # NOTE: RNG is seeded once at startup via model_parallel_manual_seed() (in
    # train.main, before the model is built). We deliberately do NOT call
    # torch.manual_seed() here: it would clobber the tracker's default stream and
    # desync replicated-region dropout across the TP group.

    # Always drive shuffling through DistributedSampler (valid with explicit
    # num_replicas/rank even when torch.distributed is not initialized: single-GPU
    # runs get num_replicas=1, rank=0). This makes a single-GPU run draw the *same*
    # batch stream as a DP=1 distributed run, so the single-GPU vs TP/SP loss
    # comparison is apples-to-apples (a plain DataLoader(shuffle=True) would use a
    # different permutation).
    sampler = DistributedSampler(
        dataset,
        num_replicas=dp_world_size,
        rank=dp_rank,
        shuffle=True,
        drop_last=True,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=2,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    model.to(device)
    model.train()

    # Seeding (model_parallel_manual_seed, in train.main) already makes init
    # consistent by construction; this *verifies* that contract rather than
    # repairing it, and raises on any mismatch. Runs after .to(device) because the
    # equality check broadcasts over the (NCCL) process group on-device.
    verify_initial_parameter_consistency(model)

    optimizer = _build_optimizer(model, args)

    amp_enabled = args.use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)

    output_dir = Path(args.output_dir)
    # One DP replica writes checkpoints, but *every* TP rank in that replica must
    # save — each owns a distinct shard of the model. DP replicas are identical,
    # so saving from dp_rank 0 alone avoids redundant writes.
    tp_rank = mpu.get_tensor_model_parallel_rank()
    save_this_rank = dp_rank == 0
    if save_this_rank:
        output_dir.mkdir(parents=True, exist_ok=True)

    step = 0
    epoch = 0
    t0 = time.time()
    running_loss = torch.zeros((), device=device)
    running_tokens = 0

    while step < args.num_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        for input_ids, labels in loader:
            if step >= args.num_steps:
                break

            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            lr = _lr_at(step, args)
            _set_lr(optimizer, lr)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                # input_ids: (B, S)  ->  logits: (B, S, V)
                # B = batch size, S = seq_len, V = vocab_size
                logits = model(input_ids)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),  # (B*S, V)
                    labels.reshape(-1),  # labels: (B, S) -> (B*S,)
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                sync_gradients(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                sync_gradients(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

            running_loss += loss.detach() * labels.numel()
            running_tokens += labels.numel()

            if (step + 1) % args.log_every == 0:
                global_loss = all_reduce_mean(running_loss.clone())
                global_tokens = running_tokens * dp_world_size
                avg_loss = (global_loss / max(1, running_tokens)).item()
                elapsed = time.time() - t0
                tok_per_sec = global_tokens / max(elapsed, 1e-6)
                _log(
                    f"step {step + 1:>6d}/{args.num_steps} | "
                    f"loss {avg_loss:.4f} | "
                    f"ppl {math.exp(min(avg_loss, 20)):.2f} | "
                    f"lr {lr:.2e} | "
                    f"{tok_per_sec:,.0f} tok/s (global, {dp_world_size} DP × "
                    f"{world_size // dp_world_size} TP = {world_size} ranks)"
                )
                running_loss.zero_()
                running_tokens = 0
                t0 = time.time()

            if (step + 1) % args.save_every == 0 and save_this_rank:
                ckpt = output_dir / f"step_{step + 1}_tp{tp_rank}.pt"
                _save_checkpoint(model, ckpt, step + 1)
                _log(f"  saved {mpu.get_tensor_model_parallel_world_size()} TP shard(s) at step {step + 1}")

            step += 1

    if save_this_rank:
        final = output_dir / f"final_tp{tp_rank}.pt"
        _save_checkpoint(model, final, step)
    _log("training done; final checkpoint shards written (one per TP rank)")
