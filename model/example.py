"""Minimal forward + generate sanity check for the transformer.

Run from the repository root:
    python -m model.example
"""

import torch

from .config import TransformerConfig
from .transformer import Transformer


def main() -> None:
    torch.manual_seed(0)

    config = TransformerConfig(
        vocab_size=1000,
        max_seq_len=64,
        d_model=128,
        num_heads=4,
        num_layers=2,
        d_ff=512,
        dropout=0.1,
    )
    model = Transformer(config)
    print(f"Model parameters: {model.num_parameters():,}")

    batch, seq_len = 2, 16
    input_ids = torch.randint(1, config.vocab_size, (batch, seq_len))
    attention_mask = torch.ones_like(input_ids)

    logits = model(input_ids, attention_mask=attention_mask)
    print(f"Logits shape: {tuple(logits.shape)}")

    generated = model.generate(input_ids, max_new_tokens=8, top_k=10)
    print(f"Generated shape: {tuple(generated.shape)}")
    print(f"Sample sequence: {generated[0].tolist()}")


if __name__ == "__main__":
    main()
