#!/bin/bash
#
# Convert ONNX model to Qualcomm DLC format with quantization.
#
# Prerequisites:
#   - Qualcomm SNPE SDK installed and sourced
#   - SNPE Python environment activated
#
# Usage:
#   ./convert_to_dlc.sh models_onnx/trm_inference.onnx models_dlc/trm_int8.dlc

set -e

ONNX_MODEL=$1
OUTPUT_DLC=$2
QUANTIZATION=${3:-"int8"}  # Options: fp32, fp16, int8

if [ -z "$ONNX_MODEL" ] || [ -z "$OUTPUT_DLC" ]; then
    echo "Usage: $0 <onnx_model> <output_dlc> [quantization=int8]"
    exit 1
fi

# Check SNPE is available
if ! command -v snpe-onnx-to-dlc &> /dev/null; then
    echo "ERROR: SNPE tools not found. Please source SNPE SDK environment:"
    echo "  source /path/to/snpe-x.y.z/bin/envsetup.sh"
    exit 1
fi

echo "Converting ONNX to DLC..."
echo "  Input:  $ONNX_MODEL"
echo "  Output: $OUTPUT_DLC"
echo "  Quantization: $QUANTIZATION"

# Create output directory
mkdir -p "$(dirname "$OUTPUT_DLC")"

# Step 1: Convert ONNX to DLC (floating point)
echo ""
echo "Step 1: ONNX → DLC (FP32)..."
snpe-onnx-to-dlc \
    --input_network "$ONNX_MODEL" \
    --output_path "${OUTPUT_DLC%.dlc}_fp32.dlc" \
    --input_dim inputs "1,2048" \
    --input_dim labels "1,2048" \
    --input_dim puzzle_identifiers "1"

echo "✓ FP32 DLC created"

# Step 2: Generate quantization calibration data if doing INT8
if [ "$QUANTIZATION" == "int8" ]; then
    echo ""
    echo "Step 2: Generating quantization calibration data..."

    # Create calibration script
    cat > /tmp/generate_calibration_data.py << 'EOF'
import numpy as np
import sys
from pathlib import Path

output_dir = sys.argv[1] if len(sys.argv) > 1 else 'calibration_data'
num_samples = 100
vocab_size = 512
seq_len = 2048

Path(output_dir).mkdir(exist_ok=True)

print(f"Generating {num_samples} calibration samples...")

for i in range(num_samples):
    # Generate random inputs (in practice, use real validation data)
    inputs = np.random.randint(0, vocab_size, (1, seq_len), dtype=np.int64)
    labels = np.random.randint(0, vocab_size, (1, seq_len), dtype=np.int64)
    puzzle_ids = np.random.randint(0, 100, (1,), dtype=np.int64)

    # Save as raw binary files
    inputs.tofile(f"{output_dir}/inputs_{i}.raw")
    labels.tofile(f"{output_dir}/labels_{i}.raw")
    puzzle_ids.tofile(f"{output_dir}/puzzle_identifiers_{i}.raw")

print(f"✓ Calibration data saved to {output_dir}/")

# Create input list file for SNPE
with open(f"{output_dir}/input_list.txt", 'w') as f:
    for i in range(num_samples):
        f.write(f"inputs_{i}.raw\n")
EOF

    python3 /tmp/generate_calibration_data.py calibration_data

    echo ""
    echo "Step 3: Quantizing to INT8..."
    snpe-dlc-quantize \
        --input_dlc "${OUTPUT_DLC%.dlc}_fp32.dlc" \
        --output_dlc "$OUTPUT_DLC" \
        --input_list calibration_data/input_list.txt \
        --use_enhanced_quantizer \
        --optimizations cle \
        --axis_quant

    echo "✓ INT8 quantized DLC created"

elif [ "$QUANTIZATION" == "fp16" ]; then
    echo ""
    echo "Step 2: Quantizing to FP16..."
    snpe-dlc-quantize \
        --input_dlc "${OUTPUT_DLC%.dlc}_fp32.dlc" \
        --output_dlc "$OUTPUT_DLC" \
        --float_fallback \
        --use_enhanced_quantizer

    echo "✓ FP16 DLC created"

else
    # Just copy FP32 as final output
    cp "${OUTPUT_DLC%.dlc}_fp32.dlc" "$OUTPUT_DLC"
    echo "✓ FP32 DLC ready"
fi

# Step 3: Verify DLC
echo ""
echo "Step 4: Verifying DLC..."
snpe-dlc-info --input_dlc "$OUTPUT_DLC"

echo ""
echo "════════════════════════════════════════"
echo "✓ Conversion complete!"
echo "  DLC model: $OUTPUT_DLC"
echo "  Quantization: $QUANTIZATION"
echo "════════════════════════════════════════"
