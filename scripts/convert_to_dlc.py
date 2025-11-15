#!/usr/bin/env python3
"""
convert_to_dlc.py - Python wrapper for ONNX→DLC conversion

Usage:
    python convert_to_dlc.py \
        --onnx models_onnx/trm_inference.onnx \
        --output models_dlc/trm_int8.dlc \
        --quantization int8
"""

import argparse
import subprocess
import sys
from pathlib import Path
import numpy as np


def check_snpe_available():
    """Check if SNPE tools are in PATH"""
    try:
        subprocess.run(['snpe-onnx-to-dlc', '--help'],
                       capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def generate_calibration_data(output_dir, num_samples=100, vocab_size=512, seq_len=2048):
    """Generate dummy calibration data for quantization"""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    print(f"Generating {num_samples} calibration samples...")

    input_list = []
    for i in range(num_samples):
        # In production, use real validation data
        inputs = np.random.randint(0, vocab_size, (1, seq_len), dtype=np.int64)
        labels = np.random.randint(0, vocab_size, (1, seq_len), dtype=np.int64)
        puzzle_ids = np.random.randint(0, 100, (1,), dtype=np.int64)

        inputs.tofile(output_dir / f"inputs_{i}.raw")
        labels.tofile(output_dir / f"labels_{i}.raw")
        puzzle_ids.tofile(output_dir / f"puzzle_identifiers_{i}.raw")

        input_list.append(f"inputs_{i}.raw")

    # Create input list for SNPE
    with open(output_dir / "input_list.txt", 'w') as f:
        f.write('\n'.join(input_list))

    print(f"✓ Calibration data: {output_dir}/")
    return output_dir / "input_list.txt"


def convert_onnx_to_dlc(onnx_path, dlc_output, quantization='int8'):
    """
    Convert ONNX model to Qualcomm DLC format

    Args:
        onnx_path: Path to ONNX model
        dlc_output: Path for output DLC
        quantization: 'fp32', 'fp16', or 'int8'
    """
    if not check_snpe_available():
        print("ERROR: SNPE tools not found. Please source SNPE environment:")
        print("  source /path/to/snpe-x.y.z/bin/envsetup.sh")
        sys.exit(1)

    dlc_output = Path(dlc_output)
    dlc_output.parent.mkdir(exist_ok=True, parents=True)

    # Step 1: ONNX → DLC (FP32)
    print("\nStep 1: Converting ONNX to FP32 DLC...")
    fp32_dlc = dlc_output.with_name(dlc_output.stem + '_fp32.dlc')

    cmd = [
        'snpe-onnx-to-dlc',
        '--input_network', str(onnx_path),
        '--output_path', str(fp32_dlc),
        '--input_dim', 'inputs', '1,2048',
        '--input_dim', 'labels', '1,2048',
        '--input_dim', 'puzzle_identifiers', '1',
    ]

    subprocess.run(cmd, check=True)
    print(f"✓ FP32 DLC created: {fp32_dlc}")

    # Step 2: Quantization
    if quantization == 'int8':
        print("\nStep 2: Generating calibration data...")
        calib_dir = Path('calibration_data')
        input_list = generate_calibration_data(calib_dir)

        print("\nStep 3: Quantizing to INT8...")
        cmd = [
            'snpe-dlc-quantize',
            '--input_dlc', str(fp32_dlc),
            '--output_dlc', str(dlc_output),
            '--input_list', str(input_list),
            '--use_enhanced_quantizer',
            '--optimizations', 'cle',
            '--axis_quant',
        ]
        subprocess.run(cmd, check=True)
        print(f"✓ INT8 DLC created: {dlc_output}")

    elif quantization == 'fp16':
        print("\nStep 2: Quantizing to FP16...")
        cmd = [
            'snpe-dlc-quantize',
            '--input_dlc', str(fp32_dlc),
            '--output_dlc', str(dlc_output),
            '--float_fallback',
            '--use_enhanced_quantizer',
        ]
        subprocess.run(cmd, check=True)
        print(f"✓ FP16 DLC created: {dlc_output}")

    else:  # fp32
        fp32_dlc.rename(dlc_output)
        print(f"✓ FP32 DLC ready: {dlc_output}")

    # Verify
    print("\nVerifying DLC...")
    subprocess.run(['snpe-dlc-info', '--input_dlc', str(dlc_output)])

    print("\n" + "="*50)
    print(f"✓ Conversion complete: {dlc_output}")
    print("="*50)


def main():
    parser = argparse.ArgumentParser(description='Convert ONNX to Qualcomm DLC')
    parser.add_argument('--onnx', required=True, help='Input ONNX model')
    parser.add_argument('--output', required=True, help='Output DLC path')
    parser.add_argument('--quantization', choices=['fp32', 'fp16', 'int8'],
                        default='int8', help='Quantization mode')

    args = parser.parse_args()

    convert_onnx_to_dlc(args.onnx, args.output, args.quantization)


if __name__ == '__main__':
    main()
