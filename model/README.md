# Transformer (V2 — RoPE)

Decoder-only transformer with **rotary positional embeddings** instead
of the learned absolute embedding used in chapter 1. Everything else in
the architecture is unchanged.

## Layout

| File | What it contains |
| --- | --- |
| `config.py` | `TransformerConfig` dataclass with all hyperparameters (now includes `rope_theta`). |
| `rotary_embedding.py` | `RotaryEmbedding` (cached `cos`/`sin` tables) and `apply_rotary_emb` helper. |
| `attention.py` | Multi-head attention; applies RoPE to Q and K before the score matmul. |
| `mlp.py` | Two-layer position-wise feed-forward network (GELU). |
| `transformer_block.py` | One pre-norm block: attention + MLP + residuals, threads `cos`/`sin` through. |
| `transformer.py` | Full model: token embeddings → N blocks → LM head (weight-tied). |
| `example.py` | Tiny forward + generate sanity check. |

## Architecture notes

- **RoPE** is applied to Q and K after the head split, so each
  attention head sees position-rotated queries and keys. The dot
  product `q · k` then depends on the relative offset between the two
  positions, not their absolute indices.
- **No additive positional embedding** on the residual stream.
- **Pre-norm** residual structure (`y = x + sublayer(LN(x))`).
- **Causal mask** and optional padding mask are built exactly as in
  chapter 1.
- **Weight tying** between the input token embedding and the LM head.

See `../chapter2.md` for the why and the math.

## Install & run

```bash
pip install -r model/requirements.txt
python -m model.example
```
