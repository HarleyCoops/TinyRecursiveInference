#!/usr/bin/env python3
"""
Publish trained TinyRecursiveInference checkpoint to Hugging Face Model Hub.

Usage:
    python scripts/publish_checkpoint.py \
        --checkpoint-dir checkpoints/Arc1concept-aug-1000-ACT-torch/arc1-enhanced \
        --repo-id your-username/arc-trm-model \
        --private
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from tiny_recursive_inference import (
    TinyRecursiveInferencePipeline,
    TinyRecursiveInferenceConfig,
    ModelPublishConfig,
)


def main():
    parser = argparse.ArgumentParser(
        description='Publish TinyRecursiveInference checkpoint to Hugging Face'
    )
    parser.add_argument(
        '--checkpoint-dir',
        type=str,
        required=True,
        help='Path to checkpoint directory (contains step_*.pt files and all_config.yaml)'
    )
    parser.add_argument(
        '--repo-id',
        type=str,
        required=True,
        help='Hugging Face model repo ID (e.g., username/model-name)'
    )
    parser.add_argument(
        '--private',
        action='store_true',
        help='Create private repository'
    )
    parser.add_argument(
        '--readme-path',
        type=str,
        default=None,
        help='Optional custom README.md to upload (auto-generated if not provided)'
    )
    parser.add_argument(
        '--commit-message',
        type=str,
        default='Upload TinyRecursiveInference checkpoint',
        help='Commit message for upload'
    )

    args = parser.parse_args()

    # Validate checkpoint directory exists
    checkpoint_dir = Path(args.checkpoint_dir)
    if not checkpoint_dir.exists():
        print(f"ERROR: Checkpoint directory not found: {checkpoint_dir}")
        sys.exit(1)

    # Check for all_config.yaml
    config_file = checkpoint_dir / 'all_config.yaml'
    if not config_file.exists():
        print(f"WARNING: all_config.yaml not found in {checkpoint_dir}")
        print("         The checkpoint may not load correctly without configuration.")

    # Check for at least one checkpoint file
    checkpoints = list(checkpoint_dir.glob('step_*.pt')) + list(checkpoint_dir.glob('checkpoint_*.pt'))
    if not checkpoints:
        print(f"WARNING: No checkpoint files (step_*.pt or checkpoint_*.pt) found in {checkpoint_dir}")

    print(f"Publishing checkpoint to Hugging Face...")
    print(f"  Checkpoint dir: {checkpoint_dir}")
    print(f"  Repo ID: {args.repo_id}")
    print(f"  Private: {args.private}")

    # Create config for model publishing
    config = TinyRecursiveInferenceConfig(
        model=ModelPublishConfig(
            checkpoint_dir=str(checkpoint_dir),
            repo_id=args.repo_id,
            private=args.private,
            readme_path=args.readme_path,
            commit_message=args.commit_message,
        )
    )

    # Initialize pipeline and publish
    pipeline = TinyRecursiveInferencePipeline(config)

    try:
        repo_id = pipeline.publish_model()
        print(f"\n✓ Successfully published to: https://huggingface.co/{repo_id}")
        print(f"\nLoad the model with:")
        print(f"  from tiny_recursive_inference import load_trm_checkpoint")
        print(f"  model, config = load_trm_checkpoint('{repo_id}')")
    except Exception as e:
        print(f"\n✗ Failed to publish checkpoint: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
