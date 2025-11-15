# Frequently Asked Questions (FAQ)

## General Questions

### What is TinyRecursiveInference?

TinyRecursiveInference (TRI) is a complete end-to-end system for training, publishing, and deploying Tiny Recursion Models (TRM). It extends the core TRM training stack with:
- Dataset publishing to Hugging Face Hub
- Enhanced Weights & Biases telemetry
- Model checkpoint publishing
- Interactive Gradio inference UI
- Deployment automation scripts

### What is TRM (Tiny Recursion Model)?

TRM is a recursive reasoning architecture that achieves 45% accuracy on ARC-AGI-1 and 8% on ARC-AGI-2 using only 7M parameters. It demonstrates that small models can achieve competitive performance on hard reasoning tasks through recursive reasoning, without requiring massive foundational models.

### What are the system requirements?

**Minimum (Inference)**:
- Python 3.10+
- 8GB RAM
- CPU only

**Recommended (Training)**:
- Python 3.10+
- CUDA 12.6+
- 1+ NVIDIA GPU with 16GB+ VRAM
- 32GB+ RAM
- 100GB+ storage

## Setup and Installation

### How do I install TinyRecursiveInference?

```bash
# Clone repository
git clone https://github.com/HarleyCoops/TinyRecursiveInference.git
cd TinyRecursiveInference

# Install dependencies
pip install --upgrade pip wheel setuptools
pip install -r requirements.txt
pip install --no-build-isolation adam-atan2

# Optional: Install Gradio for inference UI
pip install gradio
```

### Do I need a GPU?

- **Training**: Yes, GPU highly recommended. Multi-GPU setup ideal for faster training.
- **Inference**: No, CPU is sufficient for inference, though GPU will be faster.

### How do I set up Weights & Biases?

```bash
# Install wandb (included in requirements.txt)
pip install wandb

# Login
wandb login YOUR_API_KEY

# Set project name
export WANDB_PROJECT=tiny-recursive-models
```

### How do I set up Hugging Face integration?

```bash
# Create .env file
cp .env.example .env

# Edit .env and add your token
HUGGINGFACE_TOKEN=your_token_here

# Or set environment variable
export HUGGINGFACE_TOKEN=your_token_here
```

## Training

### How long does training take?

- **ARC-AGI-1**: ~3 days on 4x H100 GPUs
- **ARC-AGI-2**: ~3 days on 4x H100 GPUs
- **Sudoku**: < 36 hours on 1x L40S GPU
- **Maze**: < 24 hours on 4x L40S GPUs

Times vary based on hardware, batch size, and architecture configuration.

### Can I train on a single GPU?

Yes! Adjust the batch size in your config:

```bash
python pretrain.py arch=trm \
  data_paths="[data/arc1concept-aug-1000]" \
  global_batch_size=192  # Reduce from default 768
```

### How do I resume training from a checkpoint?

```bash
python pretrain.py \
  load_checkpoint=checkpoints/model/step_10000.pt \
  arch=trm \
  data_paths="[data/arc1concept-aug-1000]"
```

### Training crashes with OOM (Out of Memory). What should I do?

1. **Reduce batch size**: `global_batch_size=384` or lower
2. **Reduce sequence length**: Modify dataset to use shorter sequences
3. **Reduce model size**: Try `arch.hidden_size=128` (default is usually higher)
4. **Enable gradient checkpointing**: Edit model code to use gradient checkpointing
5. **Use mixed precision**: Already enabled by default with bfloat16

### How do I monitor training progress?

- **Terminal**: Watch loss metrics printed during training
- **Weights & Biases**: Check your W&B dashboard for detailed metrics
- **Checkpoints**: Evaluation runs automatically at `eval_interval` epochs

## Data and Datasets

### Where do I get the ARC-AGI datasets?

ARC-AGI datasets are included in `kaggle/combined/`. To prepare them:

```bash
# ARC-AGI-1
python -m dataset.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir data/arc1concept-aug-1000 \
  --subsets training evaluation concept \
  --test-set-name evaluation
```

### Can I use my own custom dataset?

Yes! Follow the dataset format:
- `{split}__{set_name}__inputs.npy`: Input token sequences
- `{split}__{set_name}__labels.npy`: Target token sequences
- `{split}__{set_name}__puzzle_identifiers.npy`: Puzzle IDs
- `{split}__{set_name}__puzzle_indices.npy`: Puzzle boundaries
- `{split}__{set_name}__group_indices.npy`: Augmentation groups
- `dataset.json`: Metadata (vocab_size, seq_len, etc.)

See `dataset/build_arc_dataset.py` for an example.

### How much data augmentation should I use?

Recommended augmentations:
- **ARC-AGI**: 1000 augmentations per puzzle
- **Sudoku**: 1000 augmentations
- **Maze**: 8 augmentations

More augmentation = better generalization, but longer training time.

## Inference and Deployment

### How do I run inference on a trained model?

```bash
# Using Gradio UI
python -m tiny_recursive_inference.gradio_app checkpoints/my_model

# Programmatically
from tiny_recursive_inference import load_trm_checkpoint
model, config = load_trm_checkpoint('checkpoints/my_model')
```

### Can I deploy to edge devices?

Yes! See `SNAPDRAGON_NPU_DEPLOYMENT.md` for deploying to Qualcomm Snapdragon NPUs:

1. Export to ONNX
2. Convert to Qualcomm DLC format
3. Run on Snapdragon device

Performance: ~50-150ms inference on NPU (vs ~500-1000ms on CPU).

### How do I create a Hugging Face Space?

See the Hugging Face Space configuration in the repository root. Upload to HF Spaces with:

```bash
# Clone your space
git clone https://huggingface.co/spaces/username/trm-demo

# Copy configuration
cp -r huggingface_space/* /path/to/space/

# Push
cd /path/to/space
git add .
git commit -m "Add TRM inference app"
git push
```

## Troubleshooting

### Import Error: "No module named 'tiny_recursive_inference'"

Add the project root to your Python path:

```bash
export PYTHONPATH="${PYTHONPATH}:/path/to/TinyRecursiveInference"
```

Or install in development mode:

```bash
pip install -e .
```

### CUDA Out of Memory during evaluation

Evaluation uses full H_cycles and L_cycles. Solutions:
1. Reduce `global_batch_size`
2. Run evaluation less frequently: `eval_interval=20000`
3. Use smaller test set

### Training diverges (loss goes to NaN)

1. **Reduce learning rate**: `lr=5e-5` (default is 1e-4)
2. **Add gradient clipping**: Modify `pretrain.py` to clip gradients
3. **Check data**: Ensure dataset doesn't have NaN values
4. **Reduce weight decay**: `weight_decay=0.05`

### wandb.errors.CommError: Network connection failed

```bash
# Run in offline mode
export WANDB_MODE=offline

# Or disable W&B entirely
export WANDB_MODE=disabled
```

### Pre-commit hooks fail

```bash
# Auto-fix issues
pre-commit run --all-files

# Skip hooks temporarily (not recommended)
git commit --no-verify
```

## Performance

### How do I speed up training?

1. **Use multiple GPUs**: `torchrun --nproc-per-node=4`
2. **Increase batch size**: Higher batch size = better GPU utilization
3. **Use faster GPUs**: H100 > A100 > V100
4. **Enable torch.compile**: Already enabled by default
5. **Reduce eval frequency**: `eval_interval=20000`

### What's the expected accuracy?

**Published results (7M parameters)**:
- ARC-AGI-1: 45%
- ARC-AGI-2: 8%

Your results may vary based on:
- Training duration
- Hyperparameters
- Data augmentation
- Random seed

## Advanced Topics

### How do I modify the architecture?

1. Copy existing architecture config:
   ```bash
   cp config/arch/trm.yaml config/arch/my_arch.yaml
   ```

2. Edit parameters (H_cycles, L_cycles, hidden_size, etc.)

3. Train with your config:
   ```bash
   python pretrain.py arch=my_arch
   ```

### Can I use a different optimizer?

Edit `pretrain.py` to replace AdamATan2:

```python
from torch.optim import Adam

optimizer = Adam(
    model.parameters(),
    lr=config.lr,
    betas=(config.beta1, config.beta2),
    weight_decay=config.weight_decay
)
```

### How does Adaptive Computation Time (ACT) work?

ACT allows the model to dynamically decide when to stop reasoning:
- Q-network predicts halt/continue signals
- Training explores different halt times via `halt_exploration_prob`
- Evaluation uses `halt_max_steps` for consistent batching

## Contributing

### How can I contribute?

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines. Common contributions:
- Bug fixes
- New features
- Documentation improvements
- Test coverage
- Performance optimizations

### Where do I report bugs?

Open an issue on GitHub: https://github.com/HarleyCoops/TinyRecursiveInference/issues

Include:
- Python version
- CUDA version
- Error message and stack trace
- Minimal reproduction example

## References

### Where can I learn more?

- **Paper**: https://arxiv.org/abs/2510.04871
- **Repository**: https://github.com/HarleyCoops/TinyRecursiveInference
- **Documentation**: See README.md, CLAUDE.md, AGENTS.md

### How do I cite this work?

```bibtex
@misc{jolicoeurmartineau2025morerecursivereasoningtiny,
      title={Less is More: Recursive Reasoning with Tiny Networks},
      author={Alexia Jolicoeur-Martineau},
      year={2025},
      eprint={2510.04871},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
}
```
