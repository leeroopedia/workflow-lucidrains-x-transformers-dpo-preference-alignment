#!/usr/bin/env python3
"""
Evaluate an aligned model by comparing generations from the DPO-trained policy
model against the original pretrained model.

Loads both checkpoints, generates text from the same prompts, and displays
side-by-side comparisons.

Usage:
    python scripts/evaluate.py --config config/default.yaml \
        --policy-checkpoint checkpoints/dpo/final_policy_model.pt \
        --base-checkpoint checkpoints/pretrain/pretrained_model.pt
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from x_transformers.autoregressive_wrapper import AutoregressiveWrapper

from src.models.decoder import build_decoder_model
from src.utils.helpers import load_config, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def decode_tokens(tokens: torch.Tensor) -> str:
    """Convert byte-level token ids to a string."""
    return "".join(chr(max(32, t.item())) for t in tokens)


def generate_from_model(
    model: AutoregressiveWrapper,
    prompt: torch.Tensor,
    generate_length: int,
    temperature: float = 0.8,
    device: str = "cpu",
) -> torch.Tensor:
    """Generate tokens from a model given a prompt.

    Args:
        model: AutoregressiveWrapper model.
        prompt: 1-D tensor of prompt token ids.
        generate_length: Number of tokens to generate.
        temperature: Sampling temperature.
        device: Device string.

    Returns:
        1-D tensor of generated token ids.
    """
    model.eval()
    with torch.no_grad():
        output = model.generate(
            prompts=prompt.to(device),
            seq_len=generate_length,
            temperature=temperature,
            cache_kv=True,
        )
    return output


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
        "--policy-checkpoint", type=str, required=True,
        help="Path to the DPO-aligned policy model checkpoint.",
    )
    parser.add_argument(
        "--base-checkpoint", type=str, default=None,
        help="Path to the pretrained base model checkpoint (for comparison).",
    )
    parser.add_argument(
        "--num-prompts", type=int, default=None,
        help="Number of random prompts to evaluate.",
    )
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run on (cuda/cpu).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    set_seed(args.seed)
    cfg = load_config(args.config)

    model_cfg = cfg["model"]
    eval_cfg = cfg["evaluate"]
    num_prompts = args.num_prompts or eval_cfg["num_prompts"]
    generate_length = eval_cfg["generate_length"]
    temperature = eval_cfg["temperature"]

    # Build and load policy model
    policy_model = build_decoder_model(
        num_tokens=model_cfg["num_tokens"],
        max_seq_len=model_cfg["max_seq_len"],
        dim=model_cfg["dim"],
        depth=model_cfg["depth"],
        heads=model_cfg["heads"],
        rotary_pos_emb=model_cfg.get("rotary_pos_emb", True),
    )

    logger.info("Loading policy model from %s", args.policy_checkpoint)
    policy_model.load_state_dict(
        torch.load(args.policy_checkpoint, map_location="cpu")
    )
    policy_ar = AutoregressiveWrapper(policy_model).to(args.device)

    # Optionally load base model for comparison
    base_ar = None
    if args.base_checkpoint:
        base_model = build_decoder_model(
            num_tokens=model_cfg["num_tokens"],
            max_seq_len=model_cfg["max_seq_len"],
            dim=model_cfg["dim"],
            depth=model_cfg["depth"],
            heads=model_cfg["heads"],
            rotary_pos_emb=model_cfg.get("rotary_pos_emb", True),
        )
        logger.info("Loading base model from %s", args.base_checkpoint)
        base_model.load_state_dict(
            torch.load(args.base_checkpoint, map_location="cpu")
        )
        base_ar = AutoregressiveWrapper(base_model).to(args.device)

    # Generate random prompts and compare
    prompt_len = 32  # Short prompts for evaluation
    logger.info("Generating %d evaluation samples...", num_prompts)

    for i in range(num_prompts):
        prompt = torch.randint(1, model_cfg["num_tokens"], (prompt_len,))
        prompt_text = decode_tokens(prompt)

        print(f"\n{'='*80}")
        print(f"Prompt {i+1}/{num_prompts}:")
        print(f"  {prompt_text}")
        print(f"{'─'*80}")

        # Generate from aligned model
        policy_output = generate_from_model(
            policy_ar, prompt, generate_length, temperature, args.device,
        )
        print(f"Policy (DPO-aligned):")
        print(f"  {decode_tokens(policy_output.squeeze())}")

        # Generate from base model if available
        if base_ar is not None:
            base_output = generate_from_model(
                base_ar, prompt, generate_length, temperature, args.device,
            )
            print(f"Base (pretrained):")
            print(f"  {decode_tokens(base_output.squeeze())}")

        print(f"{'='*80}")

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
