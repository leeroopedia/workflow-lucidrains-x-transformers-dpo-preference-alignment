"""Pretraining loop for autoregressive language modeling."""

import logging
from pathlib import Path
from typing import Any

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader
from x_transformers.autoregressive_wrapper import AutoregressiveWrapper

from src.utils.helpers import cycle

logger = logging.getLogger(__name__)


def pretrain(
    model: AutoregressiveWrapper,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_batches: int = 10000,
    gradient_accumulate: int = 4,
    learning_rate: float = 1e-4,
    max_grad_norm: float = 0.5,
    validate_every: int = 100,
    checkpoint_dir: str = "checkpoints/pretrain",
    device: str = "cuda",
) -> AutoregressiveWrapper:
    """Run the autoregressive pretraining loop.

    Args:
        model: AutoregressiveWrapper wrapping a TransformerWrapper.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        num_batches: Total number of training steps.
        gradient_accumulate: Number of gradient accumulation steps.
        learning_rate: Optimizer learning rate.
        max_grad_norm: Maximum gradient norm for clipping.
        validate_every: Steps between validation checks.
        checkpoint_dir: Directory to save checkpoints.
        device: Device string ('cuda' or 'cpu').

    Returns:
        The trained AutoregressiveWrapper model.
    """
    checkpoint_path = Path(checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    model = model.to(device)
    optimizer = Adam(model.parameters(), lr=learning_rate)

    train_iter = cycle(train_loader)
    val_iter = cycle(val_loader)

    logger.info("Starting pretraining for %d steps.", num_batches)

    for step in range(num_batches):
        model.train()

        total_loss = 0.0
        for _ in range(gradient_accumulate):
            batch = next(train_iter).to(device)
            loss = model(batch)
            (loss / gradient_accumulate).backward()
            total_loss += loss.item()

        avg_loss = total_loss / gradient_accumulate

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()

        if step % 100 == 0:
            logger.info("Step %d/%d | train loss: %.4f", step, num_batches, avg_loss)

        if step % validate_every == 0 and step > 0:
            model.eval()
            with torch.no_grad():
                val_batch = next(val_iter).to(device)
                val_loss = model(val_batch)
            logger.info("Step %d/%d | val loss: %.4f", step, num_batches, val_loss.item())

    # Save final checkpoint
    save_path = checkpoint_path / "pretrained_model.pt"
    torch.save(model.net.state_dict(), save_path)
    logger.info("Pretrained model saved to %s", save_path)

    return model
