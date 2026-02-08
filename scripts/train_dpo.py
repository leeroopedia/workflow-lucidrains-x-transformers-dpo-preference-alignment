#!/usr/bin/env python3
"""
Train a language model with Direct Preference Optimization (DPO).

Loads a pretrained TransformerWrapper checkpoint, wraps it in the x-transformers
DPO class, and fine-tunes on preference pairs to align the model with human
preferences.

Usage:
    python scripts/train_dpo.py --config config/default.yaml --checkpoint checkpoints/pretrain/pretrained_model.pt
    python scripts/train_dpo.py --config config/default.yaml --use-synthetic-data
    python scripts/train_dpo.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader, random_split
from x_transformers.dpo import DPO

from src.data.preference_dataset import PreferenceDataset, generate_synthetic_preferences
from src.models.decoder import build_decoder_model
from src.training.dpo_loop import train_dpo
from src.utils.helpers import load_config, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default="config/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to pretrained TransformerWrapper checkpoint (.pt file).",
    )
    parser.add_argument(
        "--use-synthetic-data", action="store_true",
        help="Generate synthetic preference data for demonstration.",
    )
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to train on (cuda/cpu).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    set_seed(args.seed)
    cfg = load_config(args.config)

    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    dpo_cfg = cfg["dpo"]

    # Build model
    base_model = build_decoder_model(
        num_tokens=model_cfg["num_tokens"],
        max_seq_len=model_cfg["max_seq_len"],
        dim=model_cfg["dim"],
        depth=model_cfg["depth"],
        heads=model_cfg["heads"],
        rotary_pos_emb=model_cfg.get("rotary_pos_emb", True),
    )

    # Load pretrained weights if checkpoint provided
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            logger.error("Checkpoint not found: %s", ckpt_path)
            sys.exit(1)
        logger.info("Loading pretrained weights from %s", ckpt_path)
        base_model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    else:
        logger.warning(
            "No checkpoint provided. Using randomly initialized model. "
            "For meaningful DPO training, pretrain a model first with scripts/pretrain.py."
        )

    # Initialize DPO wrapper
    dpo = DPO(
        model=base_model,
        beta=dpo_cfg["beta"],
    )
    logger.info("DPO wrapper initialized (beta=%.3f).", dpo_cfg["beta"])

    # Prepare preference data
    if args.use_synthetic_data:
        logger.info("Generating synthetic preference data for demonstration.")
        preferred, unpreferred, prompt_masks = generate_synthetic_preferences(
            model=base_model,
            num_samples=data_cfg["num_train_samples"] + data_cfg["num_val_samples"],
            seq_len=data_cfg["seq_len"],
            prompt_len=data_cfg["prompt_len"],
            num_tokens=model_cfg["num_tokens"],
            device="cpu",  # Keep on CPU, move to device in training loop
        )
        dataset = PreferenceDataset(preferred, unpreferred, prompt_masks)

        # Split into train/val
        train_size = data_cfg["num_train_samples"]
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    else:
        logger.error(
            "No preference data source specified. Use --use-synthetic-data for "
            "demonstration, or implement your own data loading."
        )
        sys.exit(1)

    train_loader = DataLoader(
        train_dataset, batch_size=data_cfg["batch_size"], shuffle=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=data_cfg["batch_size"], shuffle=False, drop_last=True,
    )

    # Train with DPO
    train_dpo(
        dpo=dpo,
        train_loader=train_loader,
        val_loader=val_loader,
        num_steps=dpo_cfg["num_steps"],
        learning_rate=dpo_cfg["learning_rate"],
        max_grad_norm=dpo_cfg["max_grad_norm"],
        log_every=dpo_cfg["log_every"],
        validate_every=dpo_cfg["validate_every"],
        checkpoint_dir=dpo_cfg["checkpoint_dir"],
        device=args.device,
    )

    logger.info("DPO training complete.")


if __name__ == "__main__":
    main()
