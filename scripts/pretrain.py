#!/usr/bin/env python3
"""
Pretrain a decoder-only language model using x-transformers.

This script trains a base autoregressive language model on byte-level text data
(enwik8). The pretrained model serves as the starting point for DPO alignment.

Usage:
    python scripts/pretrain.py --config config/default.yaml
    python scripts/pretrain.py --config config/default.yaml --data-path data/enwik8.gz
    python scripts/pretrain.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader
from x_transformers.autoregressive_wrapper import AutoregressiveWrapper

from src.data.pretrain_dataset import TextSamplerDataset, load_enwik8
from src.models.decoder import build_decoder_model
from src.training.pretrain_loop import pretrain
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
        "--data-path", type=str, default="data/enwik8.gz",
        help="Path to enwik8.gz data file.",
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
    train_cfg = cfg["pretrain"]

    # Build model
    base_model = build_decoder_model(
        num_tokens=model_cfg["num_tokens"],
        max_seq_len=model_cfg["max_seq_len"],
        dim=model_cfg["dim"],
        depth=model_cfg["depth"],
        heads=model_cfg["heads"],
        rotary_pos_emb=model_cfg.get("rotary_pos_emb", True),
    )
    model = AutoregressiveWrapper(base_model)

    # Load data
    logger.info("Loading enwik8 data from %s", args.data_path)
    train_data, val_data = load_enwik8(args.data_path)

    seq_len = model_cfg["max_seq_len"]
    train_dataset = TextSamplerDataset(train_data, seq_len)
    val_dataset = TextSamplerDataset(val_data, seq_len)

    train_loader = DataLoader(
        train_dataset, batch_size=train_cfg["batch_size"], drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=train_cfg["batch_size"], drop_last=True,
    )

    # Train
    pretrain(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_batches=train_cfg["num_batches"],
        gradient_accumulate=train_cfg["gradient_accumulate"],
        learning_rate=train_cfg["learning_rate"],
        max_grad_norm=train_cfg["max_grad_norm"],
        validate_every=train_cfg["validate_every"],
        checkpoint_dir=train_cfg["checkpoint_dir"],
        device=args.device,
    )

    logger.info("Pretraining complete.")


if __name__ == "__main__":
    main()
