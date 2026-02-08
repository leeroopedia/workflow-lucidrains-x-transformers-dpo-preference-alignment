"""DPO (Direct Preference Optimization) training loop."""

import logging
from pathlib import Path

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader
from x_transformers.dpo import DPO

from src.utils.helpers import cycle

logger = logging.getLogger(__name__)


def train_dpo(
    dpo: DPO,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    num_steps: int = 2000,
    learning_rate: float = 1e-5,
    max_grad_norm: float = 1.0,
    log_every: int = 10,
    validate_every: int = 100,
    checkpoint_dir: str = "checkpoints/dpo",
    device: str = "cuda",
) -> DPO:
    """Run the DPO training loop.

    Optimizes the policy model to prefer chosen completions over rejected
    ones, relative to the frozen reference model.

    Args:
        dpo: DPO wrapper containing policy and reference models.
        train_loader: DataLoader yielding (preferred, unpreferred, prompt_mask).
        val_loader: Optional validation DataLoader.
        num_steps: Total number of DPO training steps.
        learning_rate: Optimizer learning rate.
        max_grad_norm: Maximum gradient norm for clipping.
        log_every: Steps between log messages.
        validate_every: Steps between validation checks.
        checkpoint_dir: Directory to save checkpoints.
        device: Device string ('cuda' or 'cpu').

    Returns:
        The DPO wrapper with the updated policy model.
    """
    checkpoint_path = Path(checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    dpo = dpo.to(device)
    optimizer = Adam(dpo.parameters(), lr=learning_rate)

    train_iter = cycle(train_loader)
    val_iter = cycle(val_loader) if val_loader is not None else None

    logger.info(
        "Starting DPO training for %d steps (beta=%.3f, lr=%.1e).",
        num_steps, dpo.beta, learning_rate,
    )

    best_val_loss = float("inf")

    for step in range(num_steps):
        dpo.train()

        preferred, unpreferred, prompt_mask = next(train_iter)
        preferred = preferred.to(device)
        unpreferred = unpreferred.to(device)
        prompt_mask = prompt_mask.to(device)

        loss = dpo(
            preferred_seq=preferred,
            unpreferred_seq=unpreferred,
            prompt_mask=prompt_mask,
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(dpo.parameters(), max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()

        if step % log_every == 0:
            logger.info("Step %d/%d | DPO loss: %.4f", step, num_steps, loss.item())

        if val_iter is not None and step % validate_every == 0 and step > 0:
            dpo.eval()
            with torch.no_grad():
                val_pref, val_unpref, val_mask = next(val_iter)
                val_loss = dpo(
                    preferred_seq=val_pref.to(device),
                    unpreferred_seq=val_unpref.to(device),
                    prompt_mask=val_mask.to(device),
                )
            logger.info(
                "Step %d/%d | val DPO loss: %.4f", step, num_steps, val_loss.item()
            )

            if val_loss.item() < best_val_loss:
                best_val_loss = val_loss.item()
                save_path = checkpoint_path / "best_policy_model.pt"
                torch.save(dpo.policy_model.state_dict(), save_path)
                logger.info("Best model saved to %s (loss=%.4f)", save_path, best_val_loss)

    # Save final checkpoint
    save_path = checkpoint_path / "final_policy_model.pt"
    torch.save(dpo.policy_model.state_dict(), save_path)
    logger.info("Final policy model saved to %s", save_path)

    return dpo
