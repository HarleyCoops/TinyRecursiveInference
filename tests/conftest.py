"""Pytest configuration and shared fixtures for TinyRecursiveInference tests."""

import pytest
import tempfile
import shutil
from pathlib import Path


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test outputs."""
    tmpdir = tempfile.mkdtemp()
    yield Path(tmpdir)
    shutil.rmtree(tmpdir)


@pytest.fixture
def mock_checkpoint_dir(temp_dir):
    """Create a mock checkpoint directory structure."""
    checkpoint_dir = temp_dir / "checkpoints" / "test_model"
    checkpoint_dir.mkdir(parents=True)

    # Create mock all_config.yaml
    config_content = """
arch:
  name: trm
  H_cycles: 3
  L_cycles: 4
  hidden_size: 128
  num_heads: 4
  expansion: 2.0
  L_layers: 2
  pos_encodings: rope
vocab_size: 512
max_seq_len: 2048
"""
    (checkpoint_dir / "all_config.yaml").write_text(config_content)

    return checkpoint_dir


@pytest.fixture
def mock_dataset_dir(temp_dir):
    """Create a mock dataset directory structure."""
    import numpy as np
    import json

    dataset_dir = temp_dir / "data" / "test_dataset"
    train_dir = dataset_dir / "train"
    train_dir.mkdir(parents=True)

    # Create mock dataset files
    num_samples = 10
    seq_len = 100
    vocab_size = 50

    inputs = np.random.randint(0, vocab_size, (num_samples, seq_len), dtype=np.int64)
    labels = np.random.randint(0, vocab_size, (num_samples, seq_len), dtype=np.int64)
    puzzle_ids = np.arange(num_samples, dtype=np.int64)

    np.save(train_dir / "train__inputs.npy", inputs)
    np.save(train_dir / "train__labels.npy", labels)
    np.save(train_dir / "train__puzzle_identifiers.npy", puzzle_ids)
    np.save(train_dir / "train__puzzle_indices.npy", np.arange(num_samples + 1, dtype=np.int64))
    np.save(train_dir / "train__group_indices.npy", np.arange(num_samples + 1, dtype=np.int64))

    # Create dataset metadata
    metadata = {
        "vocab_size": vocab_size,
        "max_seq_len": seq_len,
        "num_puzzles": num_samples,
        "splits": ["train"]
    }
    (dataset_dir / "dataset.json").write_text(json.dumps(metadata, indent=2))

    return dataset_dir
