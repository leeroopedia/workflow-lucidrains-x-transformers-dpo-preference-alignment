# DPO Preference Alignment with x-transformers

> Align a pretrained language model with human preferences using Direct Preference Optimization (DPO) via [lucidrains/x-transformers](https://github.com/lucidrains/x-transformers).

## Overview

### What is this?

This workflow implements Direct Preference Optimization (DPO) for aligning language models with human preferences. Instead of training a separate reward model and using reinforcement learning (like PPO-based RLHF), DPO directly optimizes the model on pairs of preferred and unpreferred responses, making alignment simpler and more stable.

### Why use this?

Traditional RLHF requires training a reward model, then running PPO—a multi-stage process that's complex and brittle. DPO collapses this into a single supervised fine-tuning step on preference pairs, producing comparable alignment quality with far less infrastructure. This implementation uses the `DPO` class built into x-transformers, which handles the reference model management and loss computation automatically.

### When to use this?

Use this workflow when you have a pretrained autoregressive language model (built with x-transformers) and a dataset of human preference pairs. It's the right choice when you want to improve output quality, safety, or helpfulness without the complexity of reward modeling.

**Example use cases:**

- Aligning a code generation model to prefer correct, well-documented solutions
- Tuning a chatbot to produce helpful, harmless responses
- Steering a summarization model toward more faithful and concise outputs

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- GPU recommended (CUDA-capable) for training; CPU works for small experiments

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-lucidrains-x-transformers-dpo-preference-alignment.git
cd workflow-lucidrains-x-transformers-dpo-preference-alignment
pip install -r requirements.txt
```

### Basic Usage

**Step 1: Pretrain a base model** (or bring your own checkpoint):

```bash
python scripts/pretrain.py --config config/default.yaml --data-path data/enwik8.gz
```

**Step 2: Run DPO alignment** (with synthetic data for demonstration):

```bash
python scripts/train_dpo.py --config config/default.yaml --use-synthetic-data
```

**Step 3: Evaluate the aligned model:**

```bash
python scripts/evaluate.py --config config/default.yaml \
    --policy-checkpoint checkpoints/dpo/final_policy_model.pt \
    --base-checkpoint checkpoints/pretrain/pretrained_model.pt
```

---

## Project Structure

```
workflow-lucidrains-x-transformers-dpo-preference-alignment/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Hyperparameters and training settings
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── pretrain_dataset.py  # Byte-level text dataset for pretraining
│   │   └── preference_dataset.py # Preference pairs for DPO training
│   ├── models/
│   │   ├── __init__.py
│   │   └── decoder.py           # TransformerWrapper + Decoder construction
│   ├── training/
│   │   ├── __init__.py
│   │   ├── pretrain_loop.py     # Autoregressive pretraining loop
│   │   └── dpo_loop.py          # DPO alignment training loop
│   └── utils/
│       ├── __init__.py
│       └── helpers.py           # Config loading, seeding, data cycling
├── scripts/
│   ├── pretrain.py              # Entry point: pretrain base model
│   ├── train_dpo.py             # Entry point: DPO alignment
│   └── evaluate.py              # Entry point: compare aligned vs base model
└── tests/
    ├── __init__.py
    └── test_preference_dataset.py
```

**Why this structure?** This is an ML training workflow with two distinct training phases (pretraining and alignment), so the code is organized by responsibility: `data/` handles dataset construction, `models/` handles architecture, `training/` contains the training loops, and `scripts/` provides clear entry points for each phase. Configuration is externalized to YAML for easy experimentation.

---

## Configuration

All hyperparameters are centralized in `config/default.yaml`. Override at the command line or create new YAML files for different experiments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.dim` | Transformer model dimension | `512` |
| `model.depth` | Number of transformer layers | `6` |
| `model.heads` | Number of attention heads | `8` |
| `model.max_seq_len` | Maximum sequence length | `512` |
| `dpo.beta` | DPO temperature (KL penalty strength) | `0.1` |
| `dpo.learning_rate` | Learning rate for DPO fine-tuning | `1e-5` |
| `dpo.num_steps` | Total DPO training steps | `2000` |
| `data.prompt_len` | Prompt length within each sequence | `128` |
| `data.seq_len` | Total sequence length for preference pairs | `512` |

**Beta parameter guidance:**

- Higher `beta` (e.g., 0.5): Conservative updates, policy stays close to reference model
- Lower `beta` (e.g., 0.05): Aggressive updates, more deviation from reference allowed
- Default `beta` (0.1): Balanced starting point recommended by the original DPO paper

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Pretrain a Base Model

The DPO workflow requires a pretrained language model. The included pretraining script trains on byte-level text data (enwik8):

```bash
# Download enwik8 data first
mkdir -p data
wget -O data/enwik8.gz http://mattmahoney.net/dc/enwik8.gz

# Run pretraining
python scripts/pretrain.py --config config/default.yaml --data-path data/enwik8.gz
```

This saves a checkpoint to `checkpoints/pretrain/pretrained_model.pt`.

#### 2. Prepare Preference Data

For real applications, prepare a dataset of `(preferred, unpreferred, prompt_mask)` triplets:

- **preferred**: Token ids of the preferred completion (prompt + chosen response)
- **unpreferred**: Token ids of the unpreferred completion (prompt + rejected response)
- **prompt_mask**: Boolean mask where `True` marks prompt tokens (excluded from loss)

Both sequences must have the same shape and share the same prompt prefix.

For demonstration, use the `--use-synthetic-data` flag to generate random preference pairs.

#### 3. Run DPO Alignment

```bash
# With pretrained checkpoint and synthetic data
python scripts/train_dpo.py \
    --config config/default.yaml \
    --checkpoint checkpoints/pretrain/pretrained_model.pt \
    --use-synthetic-data

# Without checkpoint (random init, for testing the pipeline)
python scripts/train_dpo.py --config config/default.yaml --use-synthetic-data --device cpu
```

#### 4. Evaluate

Compare generations from the aligned model vs. the base model:

```bash
python scripts/evaluate.py \
    --config config/default.yaml \
    --policy-checkpoint checkpoints/dpo/final_policy_model.pt \
    --base-checkpoint checkpoints/pretrain/pretrained_model.pt
```

### How DPO Works

The DPO loss optimizes the policy model so that:

```
loss = -log_sigmoid(beta * (policy_log_ratio - reference_log_ratio))
```

Where `log_ratio = mean_log_prob(preferred) - mean_log_prob(unpreferred)`. The reference model is a frozen copy of the pretrained model, ensuring the policy doesn't deviate too far from its original behavior.

---

## Development

### Running Tests

```bash
python -m pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. Logging is used at appropriate levels (INFO for progress, WARNING for potential issues).

---

## References

- [x-transformers repository](https://github.com/lucidrains/x-transformers) — The underlying transformer library
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) — Rafailov et al. (2023), the original DPO paper
- [x-transformers DPO implementation](https://github.com/lucidrains/x-transformers/blob/main/x_transformers/dpo.py) — Source implementation used by this workflow

---

## License

MIT
