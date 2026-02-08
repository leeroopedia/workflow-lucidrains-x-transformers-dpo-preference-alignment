"""Decoder model construction using x-transformers."""

import logging
from typing import Any

from x_transformers import TransformerWrapper, Decoder

logger = logging.getLogger(__name__)


def build_decoder_model(
    num_tokens: int = 256,
    max_seq_len: int = 512,
    dim: int = 512,
    depth: int = 6,
    heads: int = 8,
    rotary_pos_emb: bool = True,
    **kwargs: Any,
) -> TransformerWrapper:
    """Build a TransformerWrapper with causal Decoder attention layers.

    Args:
        num_tokens: Vocabulary size.
        max_seq_len: Maximum sequence length.
        dim: Model dimension.
        depth: Number of transformer layers.
        heads: Number of attention heads.
        rotary_pos_emb: Whether to use rotary positional embeddings.
        **kwargs: Additional keyword arguments passed to Decoder.

    Returns:
        A configured TransformerWrapper instance.
    """
    logger.info(
        "Building decoder model: dim=%d, depth=%d, heads=%d, "
        "num_tokens=%d, max_seq_len=%d",
        dim, depth, heads, num_tokens, max_seq_len,
    )

    model = TransformerWrapper(
        num_tokens=num_tokens,
        max_seq_len=max_seq_len,
        attn_layers=Decoder(
            dim=dim,
            depth=depth,
            heads=heads,
            rotary_pos_emb=rotary_pos_emb,
            **kwargs,
        ),
    )

    num_params = sum(p.numel() for p in model.parameters())
    logger.info("Model built with %.2fM parameters.", num_params / 1e6)

    return model
