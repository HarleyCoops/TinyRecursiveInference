#!/usr/bin/env python3
"""
Run the full TinyRecursiveInference pipeline end-to-end.

This orchestrates:
1. Dataset publishing to Hugging Face Hub (optional)
2. Training with distributed PyTorch DDP
3. Model checkpoint publishing to Hugging Face Hub (optional)

Usage:
    python scripts/run_full_pipeline.py --config config/inference_config.yaml

    Or with command-line overrides:
    python scripts/run_full_pipeline.py \
        --config config/inference_config.yaml \
        --skip-dataset-publish \
        --skip-model-publish
"""

import argparse
import sys
import yaml
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from tiny_recursive_inference import (
    TinyRecursiveInferencePipeline,
    TinyRecursiveInferenceConfig,
)


def load_config(config_path):
    """Load YAML configuration file"""
    with open(config_path) as f:
        config_dict = yaml.safe_load(f)
    return TinyRecursiveInferenceConfig(**config_dict)


def main():
    parser = argparse.ArgumentParser(
        description='Run full TinyRecursiveInference pipeline'
    )
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to pipeline configuration YAML file'
    )
    parser.add_argument(
        '--skip-dataset-publish',
        action='store_true',
        help='Skip dataset publishing step'
    )
    parser.add_argument(
        '--skip-training',
        action='store_true',
        help='Skip training step (e.g., if checkpoint already exists)'
    )
    parser.add_argument(
        '--skip-model-publish',
        action='store_true',
        help='Skip model publishing step'
    )
    parser.add_argument(
        '--dataset-only',
        action='store_true',
        help='Only publish dataset, skip training and model publishing'
    )
    parser.add_argument(
        '--training-only',
        action='store_true',
        help='Only run training, skip dataset and model publishing'
    )
    parser.add_argument(
        '--publish-only',
        action='store_true',
        help='Only publish model, skip dataset publishing and training'
    )

    args = parser.parse_args()

    # Load configuration
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"ERROR: Configuration file not found: {config_path}")
        sys.exit(1)

    print(f"Loading configuration from: {config_path}")
    config = load_config(config_path)

    # Initialize pipeline
    pipeline = TinyRecursiveInferencePipeline(config)

    # Handle "only" flags
    if args.dataset_only:
        args.skip_training = True
        args.skip_model_publish = True
    elif args.training_only:
        args.skip_dataset_publish = True
        args.skip_model_publish = True
    elif args.publish_only:
        args.skip_dataset_publish = True
        args.skip_training = True

    print("\n" + "="*60)
    print("TinyRecursiveInference Full Pipeline")
    print("="*60)

    # Step 1: Publish dataset (optional)
    if not args.skip_dataset_publish and config.dataset and config.dataset.local_path:
        print("\n[1/3] Publishing dataset to Hugging Face Hub...")
        try:
            dataset_repo = pipeline.publish_dataset()
            if dataset_repo:
                print(f"✓ Dataset published: https://huggingface.co/datasets/{dataset_repo}")
            else:
                print("⊘ Dataset publishing skipped (no configuration)")
        except Exception as e:
            print(f"✗ Dataset publishing failed: {e}")
            print("  Continuing with pipeline...")
    else:
        print("\n[1/3] Skipping dataset publishing")

    # Step 2: Run training (optional)
    if not args.skip_training and config.training:
        print("\n[2/3] Launching training...")
        try:
            pipeline.launch_training()
            print("✓ Training completed")
        except Exception as e:
            print(f"✗ Training failed: {e}")
            sys.exit(1)
    else:
        print("\n[2/3] Skipping training")

    # Step 3: Publish model (optional)
    if not args.skip_model_publish and config.model and config.model.checkpoint_dir:
        print("\n[3/3] Publishing model to Hugging Face Hub...")
        try:
            model_repo = pipeline.publish_model()
            if model_repo:
                print(f"✓ Model published: https://huggingface.co/{model_repo}")
            else:
                print("⊘ Model publishing skipped (no configuration)")
        except Exception as e:
            print(f"✗ Model publishing failed: {e}")
            print("  Model may need to be published manually")
    else:
        print("\n[3/3] Skipping model publishing")

    print("\n" + "="*60)
    print("Pipeline complete!")
    print("="*60)


if __name__ == '__main__':
    main()
