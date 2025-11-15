#!/usr/bin/env python3
"""
Snapdragon NPU inference runtime for TinyRecursiveInference.

Runs DLC models on Qualcomm devices using SNPE runtime.

Usage:
    # On Snapdragon device or emulator:
    python snpe_inference.py \
        --dlc models_dlc/trm_int8.dlc \
        --input puzzle_input.npy \
        --output predictions.npy \
        --runtime dsp  # Options: cpu, gpu, dsp (NPU)
"""

import argparse
import numpy as np
import json
from pathlib import Path
import time

# SNPE Python API
try:
    import snpe
    from snpe import snpe_utils
    SNPE_AVAILABLE = True
except ImportError:
    SNPE_AVAILABLE = False
    print("WARNING: SNPE not available. Install SNPE Python package.")


class SNPEInferenceEngine:
    """
    Inference engine for SNPE models on Snapdragon NPU.
    """

    def __init__(self, dlc_path, runtime='dsp', performance_profile='high_performance'):
        """
        Initialize SNPE inference engine.

        Args:
            dlc_path: Path to DLC model file
            runtime: 'cpu', 'gpu', 'dsp' (NPU), or 'aip' (AI accelerator)
            performance_profile: 'default', 'high_performance', 'power_saver',
                                'balanced', 'sustained_high_performance'
        """
        if not SNPE_AVAILABLE:
            raise RuntimeError("SNPE not available. Cannot initialize engine.")

        self.dlc_path = Path(dlc_path)
        self.runtime = runtime
        self.performance_profile = performance_profile
        self.model = None

        # Load metadata if available
        metadata_path = self.dlc_path.with_suffix('.json')
        if metadata_path.exists():
            with open(metadata_path) as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {}

        self._load_model()

    def _load_model(self):
        """Load DLC model into SNPE runtime"""
        print(f"Loading DLC model: {self.dlc_path}")
        print(f"  Runtime: {self.runtime}")
        print(f"  Performance: {self.performance_profile}")

        # Map runtime strings to SNPE enums
        runtime_map = {
            'cpu': snpe.SNPE_RUNTIME_CPU,
            'gpu': snpe.SNPE_RUNTIME_GPU,
            'dsp': snpe.SNPE_RUNTIME_DSP,
            'aip': snpe.SNPE_RUNTIME_AIP_FIXED_TF,
        }

        # Configure SNPE
        runtime_config = snpe.SNPEConfig()
        runtime_config.runtime = runtime_map.get(self.runtime, snpe.SNPE_RUNTIME_DSP)
        runtime_config.performance_profile = self.performance_profile
        runtime_config.enable_init_caching = True

        # Load model
        self.model = snpe.SNPE(str(self.dlc_path), runtime_config)

        # Get input/output tensor names
        self.input_names = self.model.get_input_names()
        self.output_names = self.model.get_output_names()

        print(f"✓ Model loaded")
        print(f"  Inputs: {self.input_names}")
        print(f"  Outputs: {self.output_names}")

    def preprocess_puzzle(self, puzzle_data):
        """
        Preprocess puzzle data for model input.

        Args:
            puzzle_data: Dict with 'inputs', 'labels', 'puzzle_id'

        Returns:
            input_tensors: Dict of numpy arrays ready for SNPE
        """
        inputs = puzzle_data['inputs']
        labels = puzzle_data.get('labels', np.zeros_like(inputs))
        puzzle_id = puzzle_data.get('puzzle_id', 0)

        # Ensure correct shapes
        if inputs.ndim == 1:
            inputs = inputs[np.newaxis, :]  # Add batch dim
        if labels.ndim == 1:
            labels = labels[np.newaxis, :]
        if isinstance(puzzle_id, int):
            puzzle_id = np.array([puzzle_id], dtype=np.int64)

        return {
            'inputs': inputs.astype(np.int64),
            'labels': labels.astype(np.int64),
            'puzzle_identifiers': puzzle_id.astype(np.int64),
        }

    def run_inference(self, input_tensors, measure_time=False):
        """
        Run inference on Snapdragon NPU.

        Args:
            input_tensors: Dict of input arrays
            measure_time: Whether to measure inference time

        Returns:
            output_tensors: Dict of output arrays
            timing_info: Optional timing dict if measure_time=True
        """
        if measure_time:
            start_time = time.perf_counter()

        # Run inference
        output_tensors = self.model.execute(input_tensors)

        if measure_time:
            inference_time = time.perf_counter() - start_time
            timing_info = {
                'inference_time_ms': inference_time * 1000,
                'throughput_samples_per_sec': 1.0 / inference_time,
            }
        else:
            timing_info = None

        return output_tensors, timing_info

    def postprocess_outputs(self, output_tensors):
        """
        Convert model outputs to predictions.

        Args:
            output_tensors: Dict of output arrays from SNPE

        Returns:
            predictions: [batch_size, seq_len] predicted token IDs
            logits: [batch_size, seq_len, vocab_size] raw logits
        """
        logits = output_tensors['logits']  # [batch, seq_len, vocab]
        predictions = np.argmax(logits, axis=-1)  # [batch, seq_len]

        return predictions, logits

    def predict(self, puzzle_data, measure_time=False):
        """
        End-to-end prediction on puzzle.

        Args:
            puzzle_data: Dict with puzzle inputs
            measure_time: Whether to measure timing

        Returns:
            predictions: Predicted token IDs
            timing_info: Optional timing dict
        """
        # Preprocess
        input_tensors = self.preprocess_puzzle(puzzle_data)

        # Inference
        output_tensors, timing_info = self.run_inference(
            input_tensors, measure_time=measure_time
        )

        # Postprocess
        predictions, logits = self.postprocess_outputs(output_tensors)

        if measure_time:
            return predictions, timing_info
        else:
            return predictions

    def benchmark(self, puzzle_data, num_iterations=100):
        """
        Benchmark inference performance.

        Args:
            puzzle_data: Sample puzzle for benchmarking
            num_iterations: Number of inference runs

        Returns:
            stats: Dict with performance statistics
        """
        print(f"Benchmarking {num_iterations} iterations...")

        input_tensors = self.preprocess_puzzle(puzzle_data)
        times = []

        # Warmup
        for _ in range(10):
            self.model.execute(input_tensors)

        # Benchmark
        for i in range(num_iterations):
            start = time.perf_counter()
            self.model.execute(input_tensors)
            elapsed = time.perf_counter() - start
            times.append(elapsed * 1000)  # Convert to ms

        times = np.array(times)
        stats = {
            'mean_ms': np.mean(times),
            'median_ms': np.median(times),
            'std_ms': np.std(times),
            'min_ms': np.min(times),
            'max_ms': np.max(times),
            'p95_ms': np.percentile(times, 95),
            'p99_ms': np.percentile(times, 99),
            'throughput_samples_per_sec': 1000.0 / np.mean(times),
        }

        return stats


def load_puzzle_from_file(input_path):
    """Load puzzle data from numpy file or JSON"""
    input_path = Path(input_path)

    if input_path.suffix == '.npy':
        # Raw numpy array
        inputs = np.load(input_path)
        return {
            'inputs': inputs,
            'labels': np.zeros_like(inputs),
            'puzzle_id': 0,
        }

    elif input_path.suffix == '.json':
        # JSON format with metadata
        with open(input_path) as f:
            data = json.load(f)
        return {
            'inputs': np.array(data['inputs'], dtype=np.int64),
            'labels': np.array(data.get('labels', []), dtype=np.int64),
            'puzzle_id': data.get('puzzle_id', 0),
        }

    else:
        raise ValueError(f"Unsupported input format: {input_path.suffix}")


def save_predictions(predictions, output_path, metadata=None):
    """Save predictions to file"""
    output_path = Path(output_path)

    if output_path.suffix == '.npy':
        np.save(output_path, predictions)

    elif output_path.suffix == '.json':
        output_data = {
            'predictions': predictions.tolist(),
        }
        if metadata:
            output_data['metadata'] = metadata

        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)

    print(f"✓ Predictions saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='SNPE inference for TinyRecursiveInference')
    parser.add_argument('--dlc', required=True, help='Path to DLC model')
    parser.add_argument('--input', required=True, help='Input puzzle (.npy or .json)')
    parser.add_argument('--output', required=True, help='Output predictions path')
    parser.add_argument('--runtime', choices=['cpu', 'gpu', 'dsp', 'aip'],
                        default='dsp', help='SNPE runtime backend')
    parser.add_argument('--performance', default='high_performance',
                        help='Performance profile')
    parser.add_argument('--benchmark', type=int, default=0,
                        help='Run benchmark with N iterations')

    args = parser.parse_args()

    # Initialize engine
    print("Initializing SNPE inference engine...")
    engine = SNPEInferenceEngine(
        dlc_path=args.dlc,
        runtime=args.runtime,
        performance_profile=args.performance,
    )

    # Load input
    print(f"\nLoading input: {args.input}")
    puzzle_data = load_puzzle_from_file(args.input)
    print(f"  Input shape: {puzzle_data['inputs'].shape}")

    # Run inference
    if args.benchmark > 0:
        print(f"\nRunning benchmark...")
        stats = engine.benchmark(puzzle_data, num_iterations=args.benchmark)
        print("\nBenchmark Results:")
        print(f"  Mean:   {stats['mean_ms']:.2f} ms")
        print(f"  Median: {stats['median_ms']:.2f} ms")
        print(f"  Std:    {stats['std_ms']:.2f} ms")
        print(f"  P95:    {stats['p95_ms']:.2f} ms")
        print(f"  P99:    {stats['p99_ms']:.2f} ms")
        print(f"  Throughput: {stats['throughput_samples_per_sec']:.2f} samples/sec")

    print(f"\nRunning inference...")
    predictions, timing = engine.predict(puzzle_data, measure_time=True)

    print(f"✓ Inference complete")
    print(f"  Time: {timing['inference_time_ms']:.2f} ms")
    print(f"  Output shape: {predictions.shape}")

    # Save outputs
    save_predictions(
        predictions,
        args.output,
        metadata={
            'runtime': args.runtime,
            'inference_time_ms': timing['inference_time_ms'],
        }
    )


if __name__ == '__main__':
    main()
