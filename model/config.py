"""Configuration for the transformer model (V2: RoPE)."""

from dataclasses import dataclass


@dataclass
class TransformerConfig:
    vocab_size: int = 10000
    max_seq_len: int = 512
    d_model: int = 256
    num_heads: int = 8
    num_layers: int = 6
    d_ff: int = 1024
    dropout: float = 0.1
    pad_token_id: int = 0
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.d_head % 2 != 0:
            raise ValueError(
                f"RoPE requires even d_head; d_model/num_heads = {self.d_head}"
            )

    @property
    def d_head(self) -> int:
        return self.d_model // self.num_heads
