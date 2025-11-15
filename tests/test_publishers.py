"""Tests for TinyRecursiveInference publishing functionality."""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from tiny_recursive_inference.publishers import (
    generate_dataset_card,
    generate_model_card,
)


def test_generate_dataset_card():
    """Test dataset card generation."""
    metadata = {
        "vocab_size": 512,
        "max_seq_len": 2048,
        "num_puzzles": 400,
        "splits": ["train", "test"]
    }

    card = generate_dataset_card("test-dataset", metadata)

    assert "test-dataset" in card
    assert "512" in card
    assert "2048" in card
    assert "400" in card


def test_generate_model_card_basic():
    """Test basic model card generation."""
    card = generate_model_card("test-model")

    assert "test-model" in card
    assert "TinyRecursiveInference" in card
    assert "TRM" in card.upper()


def test_generate_model_card_with_dataset():
    """Test model card generation with dataset reference."""
    card = generate_model_card("test-model", dataset_repo_id="user/dataset")

    assert "user/dataset" in card
    assert "test-model" in card


def test_generate_model_card_with_metrics():
    """Test model card generation with evaluation metrics."""
    metrics = {
        "accuracy": 0.45,
        "loss": 0.23
    }

    card = generate_model_card("test-model", eval_metrics=metrics)

    assert "accuracy" in card.lower()
    assert "0.45" in card or "45" in card


@pytest.mark.skipif(True, reason="Requires Hugging Face authentication")
class TestHuggingFacePublishing:
    """Tests that require HF authentication - skip by default."""

    def test_publish_dataset_integration(self, mock_dataset_dir):
        """Integration test for dataset publishing."""
        # This would require real HF credentials
        pass

    def test_publish_model_integration(self, mock_checkpoint_dir):
        """Integration test for model publishing."""
        # This would require real HF credentials
        pass
