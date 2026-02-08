"""Tests for the preference dataset module."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.data.preference_dataset import PreferenceDataset


def test_preference_dataset_shapes():
    """Preference dataset should return correctly shaped triplets."""
    n, seq_len = 10, 64
    preferred = torch.randint(0, 256, (n, seq_len))
    unpreferred = torch.randint(0, 256, (n, seq_len))
    masks = torch.zeros(n, seq_len, dtype=torch.bool)
    masks[:, :16] = True

    ds = PreferenceDataset(preferred, unpreferred, masks)

    assert len(ds) == n
    pref, unpref, mask = ds[0]
    assert pref.shape == (seq_len,)
    assert unpref.shape == (seq_len,)
    assert mask.shape == (seq_len,)
    assert mask[:16].all()
    assert not mask[16:].any()


def test_preference_dataset_consistency():
    """Each sample should preserve the prompt across preferred and unpreferred."""
    n, seq_len, prompt_len = 5, 32, 8
    prompt = torch.randint(0, 256, (n, prompt_len))
    preferred = torch.cat([prompt, torch.randint(0, 256, (n, seq_len - prompt_len))], dim=1)
    unpreferred = torch.cat([prompt, torch.randint(0, 256, (n, seq_len - prompt_len))], dim=1)
    masks = torch.zeros(n, seq_len, dtype=torch.bool)
    masks[:, :prompt_len] = True

    ds = PreferenceDataset(preferred, unpreferred, masks)

    for i in range(n):
        pref, unpref, mask = ds[i]
        # Prompt portions should be identical
        assert torch.equal(pref[:prompt_len], unpref[:prompt_len])


if __name__ == "__main__":
    test_preference_dataset_shapes()
    test_preference_dataset_consistency()
    print("All tests passed.")
