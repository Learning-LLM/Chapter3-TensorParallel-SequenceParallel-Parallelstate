"""Multi-head scaled dot-product self-attention with rotary positional embeddings."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rotary_embedding import apply_rotary_emb


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=True)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, seq, d_model) -> (batch, num_heads, seq, d_head)
        batch, seq_len, _ = x.shape
        x = x.view(batch, seq_len, self.num_heads, self.d_head)
        return x.transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, num_heads, seq, d_head) -> (batch, seq, d_model)
        batch, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch, seq_len, self.d_model)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute multi-head self-attention with RoPE applied to Q and K.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model).
            cos: RoPE cosine table of shape (seq_len, d_head),
                broadcastable to (1, 1, seq_len, d_head).
            sin: RoPE sine table, same shape as ``cos``.
            attn_mask: Optional additive mask broadcastable to
                (batch, num_heads, seq_len, seq_len). Positions set to
                ``-inf`` are masked out.

        Returns:
            Tensor of shape (batch, seq_len, d_model).
        """
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if attn_mask is not None:
            scores = scores + attn_mask

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        context = torch.matmul(attn, v)
        out = self._merge_heads(context)
        out = self.out_proj(out)
        out = self.resid_dropout(out)
        return out
