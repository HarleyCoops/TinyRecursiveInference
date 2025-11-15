"""Tests for TinyRecursiveInference pipeline orchestration."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

from tiny_recursive_inference.pipeline import TinyRecursiveInferencePipeline
from tiny_recursive_inference.config import (
    TinyRecursiveInferenceConfig,
    DatasetPublishConfig,
    TrainingLaunchConfig,
)


def test_pipeline_initialization():
    """Test pipeline initialization with config."""
    config = TinyRecursiveInferenceConfig(project_root=".")
    pipeline = TinyRecursiveInferencePipeline(config)

    assert pipeline.config == config
    assert pipeline.project_root.is_absolute()


def test_pipeline_path_resolution(temp_dir):
    """Test that relative paths are resolved correctly."""
    config = TinyRecursiveInferenceConfig(
        project_root=str(temp_dir),
        dataset=DatasetPublishConfig(
            local_path="data/test",
            repo_id="user/test"
        )
    )

    pipeline = TinyRecursiveInferencePipeline(config)

    # Paths should be resolved relative to project_root
    assert pipeline.project_root == temp_dir


@patch('tiny_recursive_inference.pipeline._publish_dataset')
def test_publish_dataset_called(mock_publish, temp_dir):
    """Test that publish_dataset calls the underlying function."""
    config = TinyRecursiveInferenceConfig(
        project_root=str(temp_dir),
        dataset=DatasetPublishConfig(
            local_path=str(temp_dir / "data"),
            repo_id="user/dataset"
        )
    )

    pipeline = TinyRecursiveInferencePipeline(config)
    mock_publish.return_value = "user/dataset"

    result = pipeline.publish_dataset()

    assert mock_publish.called
    assert result == "user/dataset"


@patch('tiny_recursive_inference.pipeline._publish_model')
def test_publish_model_called(mock_publish, temp_dir):
    """Test that publish_model calls the underlying function."""
    from tiny_recursive_inference.config import ModelPublishConfig

    config = TinyRecursiveInferenceConfig(
        project_root=str(temp_dir),
        model=ModelPublishConfig(
            checkpoint_dir=str(temp_dir / "checkpoints"),
            repo_id="user/model"
        )
    )

    pipeline = TinyRecursiveInferencePipeline(config)
    mock_publish.return_value = "user/model"

    result = pipeline.publish_model()

    assert mock_publish.called
    assert result == "user/model"


def test_pipeline_skip_none_dataset():
    """Test that pipeline skips dataset publishing if not configured."""
    config = TinyRecursiveInferenceConfig(project_root=".")
    pipeline = TinyRecursiveInferencePipeline(config)

    # Should return None without error
    result = pipeline.publish_dataset()
    assert result is None


def test_pipeline_skip_none_model():
    """Test that pipeline skips model publishing if not configured."""
    config = TinyRecursiveInferenceConfig(project_root=".")
    pipeline = TinyRecursiveInferencePipeline(config)

    # Should return None without error
    result = pipeline.publish_model()
    assert result is None
