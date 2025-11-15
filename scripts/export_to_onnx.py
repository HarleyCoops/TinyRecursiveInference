#!/usr/bin/env python3
"""
Export trained TinyRecursiveInference model to ONNX format.

Usage:
    python export_to_onnx.py \
        --checkpoint checkpoints/trm/my_model/checkpoint_best.pt \
        --output models_onnx/trm_inference.onnx \
        --H_cycles 3 \
        --L_cycles 4 \
        --unroll
"""

import argparse
import torch
import torch.onnx
import numpy as np
from pathlib import Path
import json
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import model loading utilities
from pretrain import load_model_class, create_model
from omegaconf import OmegaConf


class ONNXInferenceWrapper(torch.nn.Module):
    """
    Wrapper that unrolls recursive reasoning for ONNX export.
    ONNX doesn't handle dynamic control flow well, so we unroll the loops.
    """

    def __init__(self, base_model, H_cycles, L_cycles, max_seq_len=2048):
        super().__init__()
        self.base_model = base_model
        self.H_cycles = H_cycles
        self.L_cycles = L_cycles
        self.max_seq_len = max_seq_len

    def forward(self, inputs, labels, puzzle_identifiers):
        """
        Forward pass with unrolled recursion.

        Args:
            inputs: [batch_size, seq_len] token IDs
            labels: [batch_size, seq_len] target token IDs
            puzzle_identifiers: [batch_size] puzzle IDs for embeddings

        Returns:
            logits: [batch_size, seq_len, vocab_size] output predictions
        """
        batch_size = inputs.shape[0]

        # Create initial batch dict
        batch = {
            'inputs': inputs,
            'labels': labels,
            'puzzle_identifiers': puzzle_identifiers,
        }

        # Initialize carry state
        carry = self.base_model.initial_carry(batch)

        # Unroll H and L cycles explicitly
        for h in range(self.H_cycles):
            for l in range(self.L_cycles):
                # Run one step of reasoning
                carry = self.base_model.forward(carry, batch)

        # Extract final logits from carry
        logits = carry['logits']  # [batch_size, seq_len, vocab_size]

        return logits


def load_checkpoint_for_export(checkpoint_path, device='cpu'):
    """
    Load trained checkpoint and prepare for export.

    Returns:
        model: Unwrapped base model (no ACT wrapper, no compile)
        config: Model configuration dict
        metadata: Checkpoint metadata
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Extract config
    if 'config' in checkpoint:
        config = OmegaConf.to_container(checkpoint['config'], resolve=True)
    else:
        raise ValueError("Checkpoint missing config. Cannot reconstruct model.")

    # Force inference settings
    config['arch']['training_mode'] = False
    config['compile'] = False  # Don't compile for ONNX export

    # Load model class
    model_class = load_model_class(config['arch']['model_name'])

    # Create base model without wrappers
    base_model = model_class(config['arch'])

    # Load state dict (handle EMA if present)
    if 'ema_state_dict' in checkpoint and checkpoint.get('used_ema', False):
        print("Using EMA weights for export")
        state_dict = checkpoint['ema_state_dict']
    else:
        state_dict = checkpoint['model_state_dict']

    # Remove wrapper prefixes if present
    cleaned_state_dict = {}
    for key, value in state_dict.items():
        # Remove 'module.' prefix from DDP
        if key.startswith('module.'):
            key = key[7:]
        # Remove '_orig_mod.' prefix from torch.compile
        if key.startswith('_orig_mod.'):
            key = key[10:]
        cleaned_state_dict[key] = value

    base_model.load_state_dict(cleaned_state_dict, strict=False)
    base_model.eval()
    base_model.to(device)

    metadata = {
        'epoch': checkpoint.get('epoch', -1),
        'vocab_size': config.get('vocab_size', 512),
        'max_seq_len': config.get('max_seq_len', 2048),
        'H_cycles': config['arch'].get('H_cycles', 3),
        'L_cycles': config['arch'].get('L_cycles', 4),
    }

    return base_model, config, metadata


def export_to_onnx(
    checkpoint_path,
    output_path,
    H_cycles=None,
    L_cycles=None,
    batch_size=1,
    seq_len=2048,
    dynamic_axes=True,
    opset_version=17,
):
    """
    Export model to ONNX format.

    Args:
        checkpoint_path: Path to trained checkpoint
        output_path: Where to save ONNX model
        H_cycles: Override H_cycles from checkpoint
        L_cycles: Override L_cycles from checkpoint
        batch_size: Batch size for dummy input (use 1 for dynamic)
        seq_len: Sequence length for dummy input
        dynamic_axes: Enable dynamic batch/sequence dimensions
        opset_version: ONNX opset version
    """
    print(f"Loading checkpoint: {checkpoint_path}")
    base_model, config, metadata = load_checkpoint_for_export(checkpoint_path)

    # Use override cycles if provided
    H_cycles = H_cycles or metadata['H_cycles']
    L_cycles = L_cycles or metadata['L_cycles']
    vocab_size = metadata['vocab_size']

    print(f"Wrapping model for ONNX export (H={H_cycles}, L={L_cycles})")
    onnx_model = ONNXInferenceWrapper(
        base_model=base_model,
        H_cycles=H_cycles,
        L_cycles=L_cycles,
        max_seq_len=seq_len,
    )
    onnx_model.eval()

    # Create dummy inputs
    dummy_inputs = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)
    dummy_labels = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)
    dummy_puzzle_ids = torch.randint(0, 100, (batch_size,), dtype=torch.long)

    # Define dynamic axes for variable batch/sequence
    if dynamic_axes:
        dynamic_axes_dict = {
            'inputs': {0: 'batch_size', 1: 'seq_len'},
            'labels': {0: 'batch_size', 1: 'seq_len'},
            'puzzle_identifiers': {0: 'batch_size'},
            'logits': {0: 'batch_size', 1: 'seq_len'},
        }
    else:
        dynamic_axes_dict = {}

    # Export to ONNX
    print(f"Exporting to ONNX: {output_path}")
    torch.onnx.export(
        onnx_model,
        (dummy_inputs, dummy_labels, dummy_puzzle_ids),
        output_path,
        input_names=['inputs', 'labels', 'puzzle_identifiers'],
        output_names=['logits'],
        dynamic_axes=dynamic_axes_dict,
        opset_version=opset_version,
        do_constant_folding=True,
        export_params=True,
    )

    # Save metadata alongside ONNX model
    metadata_path = Path(output_path).with_suffix('.json')
    export_metadata = {
        'checkpoint_source': str(checkpoint_path),
        'H_cycles': H_cycles,
        'L_cycles': L_cycles,
        'vocab_size': vocab_size,
        'max_seq_len': seq_len,
        'opset_version': opset_version,
        'config': config,
    }

    with open(metadata_path, 'w') as f:
        json.dump(export_metadata, f, indent=2)

    print(f"✓ ONNX export complete: {output_path}")
    print(f"✓ Metadata saved: {metadata_path}")

    # Verify ONNX model
    print("Verifying ONNX model...")
    try:
        import onnx
        onnx_model_check = onnx.load(output_path)
        onnx.checker.check_model(onnx_model_check)
        print("✓ ONNX model is valid")
    except ImportError:
        print("WARNING: onnx package not installed, skipping verification")

    return output_path, metadata_path


def main():
    parser = argparse.ArgumentParser(description='Export TRM model to ONNX')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to trained checkpoint')
    parser.add_argument('--output', type=str, required=True,
                        help='Output path for ONNX model')
    parser.add_argument('--H_cycles', type=int, default=None,
                        help='Override H_cycles')
    parser.add_argument('--L_cycles', type=int, default=None,
                        help='Override L_cycles')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for export')
    parser.add_argument('--seq_len', type=int, default=2048,
                        help='Sequence length for export')
    parser.add_argument('--static_shapes', action='store_true',
                        help='Disable dynamic axes (use static shapes)')
    parser.add_argument('--opset', type=int, default=17,
                        help='ONNX opset version')

    args = parser.parse_args()

    # Ensure output directory exists
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    export_to_onnx(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        H_cycles=args.H_cycles,
        L_cycles=args.L_cycles,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        dynamic_axes=not args.static_shapes,
        opset_version=args.opset,
    )


if __name__ == '__main__':
    main()
