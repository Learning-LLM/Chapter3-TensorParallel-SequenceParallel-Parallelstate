# Chapter 2 — Rotary Position Embeddings and Data Parallelism

Chapter 1 left us with a working single-GPU decoder-only transformer.
Two things are missing for it to look like a modern training setup:

1. The positional embedding is the learned absolute table from the
   original GPT-2 paper. Almost every transformer trained after 2022
   uses **rotary positional embeddings (RoPE)** instead.
2. The trainer is single-process. Real runs spread the batch over
   many GPUs with **data parallelism**.

This chapter adds both. The model code changes are isolated to the
positional-embedding step (now applied inside attention); the trainer
gains a thin wrapper around `torch.distributed` and a few "rank 0
only" guards.

## Contents

- [What changed vs. chapter 1](#what-changed-vs-chapter-1)
- [Part 1 — Rotary positional embeddings](#part-1--rotary-positional-embeddings)
  - [Why move on from learned absolute PE](#why-move-on-from-learned-absolute-pe)
  - [The idea: rotate Q and K by the position angle](#the-idea-rotate-q-and-k-by-the-position-angle)
  - [Why this gives relative positional information](#why-this-gives-relative-positional-information)
  - [Frequencies, ranges, and the choice of theta](#frequencies-ranges-and-the-choice-of-theta)
  - [The rotate_half implementation trick](#the-rotate_half-implementation-trick)
  - [Where it lives in this codebase](#where-it-lives-in-this-codebase)
  - [Cost vs. learned absolute PE](#cost-vs-learned-absolute-pe)
- [Part 2 — Data parallelism (DDP)](#part-2--data-parallelism-ddp)
  - [Three flavors of parallelism (for context)](#three-flavors-of-parallelism-for-context)
  - [What DDP actually does](#what-ddp-actually-does)
  - [The DataLoader: DistributedSampler](#the-dataloader-distributedsampler)
  - [Loss reporting and "rank 0 only"](#loss-reporting-and-rank-0-only)
  - [Launch model: torchrun and the env-var contract](#launch-model-torchrun-and-the-env-var-contract)
  - [What the same code does single-process](#what-the-same-code-does-single-process)
  - [Throughput, communication, and scaling efficiency](#throughput-communication-and-scaling-efficiency)
- [Putting it together](#putting-it-together)

---

## What changed vs. chapter 1

| Area | Chapter 1 | Chapter 2 |
| --- | --- | --- |
| Positional embedding | Learned absolute, added to the residual stream once in `Transformer.forward` | RoPE, applied to Q and K inside each attention layer |
| `model/positional_embedding.py` | `LearnedPositionalEmbedding` | _removed_ — see `model/rotary_embedding.py` |
| `model/attention.py` forward signature | `(x, attn_mask=None)` | `(x, cos, sin, attn_mask=None)` |
| `model/transformer_block.py` forward signature | `(x, attn_mask=None)` | `(x, cos, sin, attn_mask=None)` |
| `model/transformer.py` | builds `(S, D)` PE table, sums into `x` | builds one `RotaryEmbedding` and threads `(cos, sin)` through the blocks |
| `model/config.py` | — | new `rope_theta: float = 10000.0` |
| Trainer | single process | DDP — replicates model on each rank, all-reduces grads in `backward()` |
| `train/trainer.py` | builds `DataLoader` with `shuffle=True` | uses `DistributedSampler` when distributed; only rank 0 prints/saves; loss is all-reduced before logging |
| `train/distributed.py` | — | new — small wrapper around `torch.distributed` |
| `train/train.py` | `python -m train.train ...` | same command for single-process; `torchrun --nproc_per_node=N -m train.train ...` for multi-GPU |
| Memory formula | `M ≈ 16 P + A_total` | unchanged per-rank — DDP replicates parameters, so each rank pays the full `16 P` |

The architecture's parameter formula (Section 3.2 of Chapter 1) loses
the `S_max · D` term from the absolute positional embedding table, but
gains a *non-trainable* `2 · S_max · d_head` buffer (the cached `cos`
and `sin` tables) which doesn't show up in `P` at all.

---

## Part 1 — Rotary positional embeddings

### Why move on from learned absolute PE

The chapter-1 setup has a `(S_max, D)` learnable matrix that adds
position information to the residual stream once, before block 0. Three
real problems with that:

1. **It learns positions, including unused ones.** Row `t` of the table
   is only updated when the training data actually produces a sequence
   that reaches position `t`. Long-context fine-tunes are full of dead
   rows.
2. **It generalizes poorly past `S_max`.** Going from a 1k pretrain
   context to a 4k fine-tune means inventing 3k new randomly initialised
   rows the model has never seen.
3. **It gives absolute information, not relative.** What the attention
   computation actually wants is "how far apart are these two tokens",
   not "what's the absolute index of each."

RoPE addresses all three at once. There are no learnable parameters
(the `cos`/`sin` tables are deterministic functions of position); the
function is defined for any position you can compute it for; and the
math is set up so that `q · k` after rotation depends on the *offset*
`m - n` between the two positions.

### The idea: rotate Q and K by the position angle

For a single feature pair `(x[2i], x[2i+1])` at position `m`, RoPE
applies a 2-D rotation by angle `m · θ_i`:

```
[ x'[2i]   ]   [ cos(m θ_i)   -sin(m θ_i) ] [ x[2i]   ]
[ x'[2i+1] ] = [ sin(m θ_i)    cos(m θ_i) ] [ x[2i+1] ]
```

The angle scales linearly with the position `m`, and each feature pair
`i ∈ {0, …, d_head/2 − 1}` gets its own frequency `θ_i`. So a `d_head`
vector gets split into `d_head/2` independent 2-D rotations, each at a
different frequency. Concatenating the rotated pairs back together
gives the rotated vector — same shape, same norm, just rotated in each
2-D subspace.

This rotation is applied to **Q and K only**, after the head split,
inside attention (see `model/attention.py`). V is left alone. Why only
Q and K? Because positional information enters attention through the
dot-product score — that's the only place the model gets to compare
positions.

### Why this gives relative positional information

Let `q_m` be the query at position `m` and `k_n` the key at position
`n`. After rotation, in each 2-D feature pair the rotated query is
`R(mθ_i) q_m^{(i)}` and the rotated key is `R(nθ_i) k_n^{(i)}`. Their
dot product per pair:

```
(R(mθ_i) q_m^{(i)}) · (R(nθ_i) k_n^{(i)})
    = q_m^{(i)} · R(mθ_i)^T R(nθ_i) k_n^{(i)}
    = q_m^{(i)} · R((n − m) θ_i) k_n^{(i)}
```

The rotation matrices are orthogonal, so the product
`R(mθ_i)^T R(nθ_i) = R((n − m) θ_i)` depends *only on the offset*
`n − m`. Sum over pairs to get the full `q · k` score:

```
score(q_m, k_n) = Σ_i q_m^{(i)} · R((n − m) θ_i) k_n^{(i)}
                = f(q_m, k_n, n − m)
```

That is the formal statement of "RoPE gives relative position info."
Same `(q, k)` content at different absolute positions but the same
offset → same score.

### Frequencies, ranges, and the choice of theta

The frequency for the i-th pair is

```
θ_i = theta^(-2i / d_head),   i = 0, 1, …, d_head/2 − 1
```

with `theta = 10000` by default (a convention inherited from the
original sinusoidal embedding paper).

- The smallest-i pair `(x[0], x[1])` rotates at frequency `θ_0 = 1` —
  fast rotations, sees fine-grained position differences.
- The largest-i pair rotates at frequency `theta^{-(d_head − 2)/d_head}`
  — extremely slow rotations, looks almost like a constant across the
  context.

The half-life of `θ_i` is `π / θ_i`. The fast pairs encode local
position (distinguishing offsets of 1, 2, 3 tokens); the slow pairs
encode coarse position (distinguishing offsets of hundreds or
thousands).

If you want to extend the context (e.g. pretrain at 4k, fine-tune at
32k) without retraining from scratch, the standard trick is
**RoPE scaling**: increase `theta` (e.g. to 500000) or apply NTK-aware
interpolation so that the slow pairs cover the new range without
"wrapping around." Models like LLaMA 3 and Mistral do exactly this.
The `rope_theta` knob in `model/config.py` is the entry point.

### The rotate_half implementation trick

Computing `d_head / 2` independent 2-D rotations as a literal loop or
as a `(d/2, 2, 2)` matmul would be slow and clumsy. The LLaMA / HF
trick is to:

1. Split `x` along the last dim into two halves: `x = [x1 | x2]`,
   each of size `d_head / 2`.
2. Build `cos` and `sin` tables of shape `(S, d_head)` where the same
   frequency angles are duplicated across the two halves
   (`emb = cat(angles, angles)` in code).
3. Compute `x · cos + rotate_half(x) · sin`, where
   `rotate_half([x1 | x2]) = [-x2 | x1]`.

This implements exactly the 2-D rotation, pair-by-pair, in a single
elementwise multiply per term — no loops, fully fusable on the GPU.
Concretely, in `model/rotary_embedding.py`:

```python
def _rotate_half(x):
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_emb(x, cos, sin):
    return x * cos + _rotate_half(x) * sin
```

Note that this "rotate the two halves against each other" convention
pairs `(x[i], x[i + d/2])`, not `(x[2i], x[2i+1])`. It is a permutation
of the per-pair convention from the original paper — equivalent up to a
fixed reordering of the feature axis, but more efficient on hardware.

The cached tables (built once in `RotaryEmbedding.__init__`) are:

```
inv_freq[i] = 1 / theta^(i / half)         i = 0, …, half − 1
angles[t, i] = t · inv_freq[i]             t = 0, …, max_seq_len − 1
emb         = concat(angles, angles)        shape (max_seq_len, d_head)
cos_cached  = cos(emb), sin_cached = sin(emb)
```

stored via `register_buffer(..., persistent=False)` so they:

- move with `model.to(device)`,
- are *not* saved into `state_dict` (they are recomputable),
- are *not* trainable parameters (`P` is unchanged by RoPE).

### Where it lives in this codebase

| Module | What it owns |
| --- | --- |
| `model/rotary_embedding.py` | `RotaryEmbedding` (cached `cos`, `sin`) and `apply_rotary_emb` |
| `model/transformer.py` | builds *one* `RotaryEmbedding` and calls `cos, sin = self.rotary(seq_len)` once per forward |
| `model/transformer_block.py` | threads `(cos, sin)` from the top model into attention |
| `model/attention.py` | applies `apply_rotary_emb` to Q and K *after* the head split, *before* the score matmul |

A single rotary module at the model level (rather than one per layer)
avoids duplicating the `(max_seq_len, d_head)` buffer `L` times. The
tables broadcast naturally over batch and heads:

```
q              : (B, H, S, d_head)
cos / sin      :       (S, d_head)        broadcasts → (1, 1, S, d_head)
rotated q      : (B, H, S, d_head)
```

### Cost vs. learned absolute PE

| Resource | Learned absolute PE | RoPE |
| --- | --- | --- |
| Trainable parameters | `+ S_max · D` | `0` |
| Non-trainable buffer | `0` | `2 · S_max · d_head` (cos, sin tables, fp32) |
| Forward FLOPs | one `(B, S, D)` add | two elementwise mul + add on `(B, H, S, d_head)` for Q and K |
| Activation memory saved | `(B, S, D)` add input | RoPE outputs (`q_rot`, `k_rot`) replace Q and K (same shape) |
| Generalises past `S_max`? | no (random new rows) | yes (deterministic, can be scaled) |
| Encodes | absolute position | relative offset in the dot product |

For the chapter-1 worked example (`D = 256`, `S = 256`, `H = 4`,
`d_head = 64`), the RoPE buffer is `2 · 256 · 64 · 4 B = 128 KiB` —
negligible.

---

## Part 2 — Data parallelism (DDP)

### Three flavors of parallelism (for context)

Before diving into DDP, the three things people mean when they say
"parallelism":

| Flavor | What's split across devices | What's replicated |
| --- | --- | --- |
| **Data parallel (DDP)** | the batch | the entire model + optimizer state |
| **Tensor / model parallel** | individual layers' weight tensors (rows/columns of matmuls) | the batch is replicated across the tensor-parallel group |
| **Pipeline parallel** | the sequence of layers (block 0 on GPU 0, block 1 on GPU 1, …) | each block is owned by exactly one rank |
| **FSDP / ZeRO-3** | optimizer state, gradients, and parameters are sharded across data-parallel ranks; reassembled on the fly per layer | nothing fully replicated |

This chapter implements only **DDP** — the simplest of the three, and
the one to reach for first whenever the model fits on a single device.
DDP is what you use to *scale throughput*, not what you use to make a
too-big model fit. (For that, you need tensor or pipeline parallelism,
or FSDP.)

### What DDP actually does

The PyTorch implementation, in three steps:

1. **Replicate** the model on every rank. After
   `DistributedDataParallel(model)`, every rank has its own complete
   copy of the parameters, gradients, and optimizer state. There is no
   parameter sharding.
2. **Shard the batch** across ranks via `DistributedSampler`. With
   `world_size = N`, rank `r` sees indices `r, r + N, r + 2N, …` (or
   a shuffled version per epoch). Each rank's local batch is the
   per-rank micro-batch; the **global batch** is the per-rank batch
   times `world_size`.
3. **All-reduce gradients** inside `backward()`. As soon as a
   parameter's gradient is computed on the local rank, DDP fires off a
   non-blocking `all_reduce(SUM, then divide by world_size)` for that
   gradient. By the time `backward()` returns, every rank has an
   identical, averaged copy of every gradient — so the subsequent
   `optimizer.step()` produces identical parameter updates on every
   rank, and the replicas stay in sync.

In code (`train/trainer.py`):

```python
ddp_model = DDP(model, device_ids=[device.index], output_device=device.index)
# ... forward / loss / backward as before; DDP fires the all-reduce
#     during backward() automatically.
```

Two important details to internalize:

- **Bucketing.** DDP doesn't all-reduce every parameter independently.
  Gradients are grouped into "buckets" (default 25 MB). When a bucket
  fills, its all-reduce fires asynchronously and overlaps with the
  ongoing backward computation. This is what makes scaling efficient —
  most of the comms is hidden behind compute.
- **The forward pass is local.** Each rank computes its own logits and
  loss on its own micro-batch independently. There is no comm during
  forward. Comm only happens in `backward()` (gradients), in any
  explicit `dist.all_reduce` calls you add (logging), and in DDP's
  initial parameter broadcast at construction time.

### The DataLoader: DistributedSampler

The default `DataLoader(shuffle=True)` would have every rank shuffle
*the entire dataset* independently — meaning ranks would see
overlapping batches, and the effective epoch would be much shorter than
intended. The fix:

```python
sampler = DistributedSampler(
    dataset, num_replicas=world_size, rank=rank,
    shuffle=True, drop_last=True,
)
loader = DataLoader(
    dataset, batch_size=args.batch_size,
    shuffle=False,       # the sampler handles shuffling
    sampler=sampler,
    drop_last=True,
)
```

Two contracts to honor:

1. Pass `shuffle=False` to `DataLoader` *when* you give it a sampler.
   They're mutually exclusive.
2. Call `sampler.set_epoch(epoch)` at the start of every epoch so the
   shuffle is different across epochs but consistent across ranks. We
   do this in `train/trainer.py` at the top of the outer `while` loop.

`drop_last=True` is the safe default: the last incomplete batch is
dropped, guaranteeing every rank sees the same number of steps. Without
it, ranks can desync (some finish early), which deadlocks the
`all_reduce` in the next step.

### Loss reporting and "rank 0 only"

Two patterns that show up everywhere:

1. **Only rank 0 prints, only rank 0 saves checkpoints.** Otherwise
   you get duplicate logs and races on the checkpoint file:

   ```python
   if is_main_process():
       print("step …", flush=True)
       torch.save({"model": ddp_model.module.state_dict(), …}, ckpt)
   ```

   Use `ddp_model.module` to get the unwrapped underlying model when
   saving — the DDP wrapper adds a `module.` prefix to the keys
   otherwise, which makes loading awkward.

2. **All-reduce the loss before logging it.** Each rank only has its
   own micro-batch's loss; if rank 0 prints its local loss, the number
   is noisy at small batch sizes. The fix is one `all_reduce`:

   ```python
   loss_for_log = loss.detach().clone()
   dist.all_reduce(loss_for_log, op=dist.ReduceOp.SUM)
   loss_for_log /= world_size
   ```

   This is what `all_reduce_mean` in `train/distributed.py` does.

### Launch model: torchrun and the env-var contract

PyTorch's distributed runtime communicates via a small set of
environment variables that **must** be set the same way in every
process:

| Env var | Meaning |
| --- | --- |
| `WORLD_SIZE` | total number of processes across all nodes |
| `RANK` | global rank of this process (`0 … WORLD_SIZE − 1`) |
| `LOCAL_RANK` | rank of this process on its own node (= the GPU index to use) |
| `MASTER_ADDR` | hostname / IP of rank 0 (the rendezvous point) |
| `MASTER_PORT` | TCP port on `MASTER_ADDR` used for rendezvous |

You almost never set these by hand. **`torchrun`** does it for you:

```bash
torchrun --standalone --nproc_per_node=8 -m train.train ...
```

`--standalone` means single-node (no rendezvous endpoint needed);
`--nproc_per_node=8` says spawn 8 processes, one per GPU. Each child
process gets the env vars above filled in, calls
`dist.init_process_group(backend="nccl")` (in `setup()`), and reads
`LOCAL_RANK` to pin itself to the right GPU.

For multi-node, set `--nnodes` / `--node_rank` / `--rdzv_endpoint`;
otherwise the script is unchanged. See `train/README.md` for the
exact command.

### What the same code does single-process

If you just run `python -m train.train`, none of the distributed env
vars are set. `is_distributed()` returns `False` (it reads
`WORLD_SIZE` from the environment, defaulting to `"1"`), and:

- `setup()` skips `init_process_group` and returns a normal `cuda` or
  `cpu` device.
- The `DataLoader` is built with `shuffle=True` and no sampler — the
  same code path as chapter 1.
- `DDP` is not applied (`ddp_model is model`).
- `is_main_process()` is `True`, so all logging and saving still work.
- `all_reduce_mean` is a no-op.

So the chapter-2 trainer is a strict superset of chapter 1: identical
behavior when you run it the same way, and DDP behavior the moment
`torchrun` is in front of it. This is the right way to write
distributed code — branch on `is_distributed()` in one or two helpers
and keep the training loop itself flat.

### Throughput, communication, and scaling efficiency

A rough cost model for DDP. Let `B_local` be the per-rank batch, `N`
be the world size, `T_step` the time of one local forward+backward
without comm, and `T_comm` the time to all-reduce one full set of
gradients.

```
T_step_DDP ≈ max(T_step, T_step + T_comm − T_overlap)
            ≈ T_step  +  max(0, T_comm − T_overlap)
```

`T_overlap` is the fraction of comm that fits behind compute thanks to
DDP's bucketed all-reduce. In practice on NVLink-connected GPUs this
is most of `T_comm`, and DDP scales near-linearly until you hit
inter-node bandwidth limits or small-batch overhead.

The communication volume per step is roughly `2 · 16 · P` bytes — a
factor of 2 because all-reduce is implemented as reduce-scatter +
all-gather, each of which moves `~P` bytes — times the gradient
element size (here `2 B` for bf16 grads, or `4 B` if you kept them
fp32; see Chapter 1 §5.1 for the dtype layout).

For very large models, this `2 · grad_bytes` overhead dominates and
you switch to **FSDP / ZeRO-3**, which shards parameters and grads
across ranks (so each rank only owns `P / N` of the optimizer state)
at the cost of an extra all-gather in forward and reduce-scatter in
backward. That's a topic for a later chapter.

---

## Putting it together

A representative single-node 8-GPU run:

```bash
cd Chapter2-DataParallel-RoPE
pip install -r requirements.txt

torchrun --standalone --nproc_per_node=8 -m train.train \
    --num-steps 2000 \
    --batch-size 8 \
    --seq-len 256 \
    --d-model 512 --num-heads 8 --num-layers 8 --d-ff 2048 \
    --rope-theta 10000
```

What this does:

1. Spawns 8 processes, one per GPU, each running `train.train.main`.
2. Each process initialises the process group, builds the dataset
   (`PackedTextDataset` is cheap to redo on every rank — alternatively
   you'd build it once and broadcast), constructs a `Transformer` with
   RoPE, wraps it in `DDP`, and starts looping.
3. Per step: each rank sees 8 sequences of length 256 (its own shard);
   global batch is `8 × 8 = 64`. Forward + loss are independent per
   rank. Backward fires all-reduce on bucketed gradients. AdamW step
   runs locally on the all-reduced grads — every rank's weights move
   in lockstep.
4. Every 20 steps rank 0 prints a log line with the all-reduced mean
   loss and the global tokens/sec.
5. Every 500 steps rank 0 writes a checkpoint of the *unwrapped*
   model's `state_dict()` to `./checkpoints/`.

The chapter-1 memory formulas still apply *per rank*: each rank pays
the full `16 P` parameter budget plus its own activation memory. DDP
is the right tool when scaling out throughput; the moment the model
itself stops fitting on one device, you escalate to FSDP, tensor
parallelism, or pipeline parallelism.
