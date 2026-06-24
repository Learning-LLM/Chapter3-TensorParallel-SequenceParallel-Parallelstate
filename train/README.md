# Training (V2 — DDP)

Same data pipeline and optimizer as chapter 1; the trainer now uses
**DistributedDataParallel** so the same script runs on 1 GPU or N GPUs
across one or more nodes.

## Layout

| File | What it contains |
| --- | --- |
| `dataset.py` | `PackedTextDataset` — downloads wikitext-2, tokenizes, packs into fixed-length chunks. |
| `distributed.py` | Helpers around `torch.distributed` (setup, ranks, all-reduce, cleanup). |
| `trainer.py` | `train()` — AdamW + warmup/cosine + grad clipping + AMP + DDP + checkpointing. |
| `train.py` | Argparse entry point that wires dataset → model → trainer. |

## Run locally (single process)

```bash
pip install -r requirements.txt
python -m train.train --num-steps 200 --batch-size 8 --seq-len 256
```

## Run on 1 node × 8 GPUs

```bash
torchrun --standalone --nproc_per_node=8 -m train.train \
    --num-steps 1000 --batch-size 8 --seq-len 256
```

Per-rank batch size stays at `--batch-size`. **Global batch** =
`batch-size × world_size` (so the above is a global batch of 64).
Adjust `--learning-rate` if you change the world size and want to keep
the effective learning rate the same per token.

## Run on N nodes × G GPUs

```bash
torchrun \
    --nnodes=$NNODES --node_rank=$NODE_RANK \
    --nproc_per_node=$GPUS_PER_NODE \
    --rdzv_id=$JOB_ID --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:29500 \
    -m train.train --num-steps 1000 --batch-size 8 --seq-len 256
```

Run the same command on each node with the appropriate `$NODE_RANK`.

## Run on cw-dfw via cog

```bash
cog submit \
  --repo /Users/shanmugamr/learning/Chapter2-DataParallel-RoPE \
  --cluster-name cw-dfw \
  --run-name transformer-v2-ddp \
  --command 'pip install -r requirements.txt && torchrun --standalone --nproc_per_node=8 -m train.train --num-steps 1000 --batch-size 8' \
  --gpus 8 \
  --time 01:00:00 \
  --partition interactive
```

Checkpoints land in `./checkpoints/` under the cog run root. Only rank
0 writes them.
