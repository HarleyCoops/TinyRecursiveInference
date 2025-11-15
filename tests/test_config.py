"""Tests for TinyRecursiveInference configuration classes."""

import pytest
from tiny_recursive_inference.config import (
    DatasetPublishConfig,
    ModelPublishConfig,
    TrainingLaunchConfig,
    TinyRecursiveInferenceConfig,
)


def test_dataset_publish_config():
    """Test DatasetPublishConfig initialization and validation."""
    config = DatasetPublishConfig(
        local_path="data/test",
        repo_id="user/dataset",
        private=True
    )

    assert config.local_path == "data/test"
    assert config.repo_id == "user/dataset"
    assert config.private is True


def test_model_publish_config():
    """Test ModelPublishConfig initialization and validation."""
    config = ModelPublishConfig(
        checkpoint_dir="checkpoints/model",
        repo_id="user/model",
        private=False
    )

    assert config.checkpoint_dir == "checkpoints/model"
    assert config.repo_id == "user/model"
    assert config.private is False


def test_training_launch_config():
    """Test TrainingLaunchConfig initialization and defaults."""
    config = TrainingLaunchConfig(
        checkpoint_dir="checkpoints/run1"
    )

    assert config.checkpoint_dir == "checkpoints/run1"
    assert config.use_torchrun is False
    assert config.nproc_per_node == 1
    assert isinstance(config.overrides, list)


def test_tiny_recursive_inference_config():
    """Test TinyRecursiveInferenceConfig initialization."""
    config = TinyRecursiveInferenceConfig(
        project_root=".",
        dataset=DatasetPublishConfig(local_path="data/arc", repo_id="user/arc"),
        model=ModelPublishConfig(checkpoint_dir="checkpoints/model", repo_id="user/model"),
    )

    assert config.project_root == "."
    assert config.dataset is not None
    assert config.model is not None


def test_tiny_recursive_inference_config_optional_fields():
    """Test that optional fields work correctly."""
    config = TinyRecursiveInferenceConfig(project_root=".")

    assert config.dataset is None
    assert config.training is None
    assert config.model is None
