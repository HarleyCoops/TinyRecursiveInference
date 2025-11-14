# Cloud GPU Training Guide

This guide provides comprehensive instructions for training TinyRecursiveInference models on various cloud GPU platforms. Whether you're running a quick experiment on Google Colab or scaling up on AWS/GCP/Azure, this guide has you covered.

## Table of Contents

- [Quick Start](#quick-start)
- [Platform-Specific Guides](#platform-specific-guides)
  - [Google Colab](#google-colab)
  - [AWS EC2](#aws-ec2)
  - [Google Cloud Platform (GCP)](#google-cloud-platform-gcp)
  - [Microsoft Azure](#microsoft-azure)
  - [Prime Intellect](#prime-intellect)
  - [HuggingFace Spaces](#huggingface-spaces)
- [GPU Configuration Guide](#gpu-configuration-guide)
- [Cost Estimates](#cost-estimates)
- [Troubleshooting](#troubleshooting)
- [Next Steps](#next-steps)

---

## Quick Start

The fastest way to get started is using Google Colab. Here's a minimal example:

```python
# Install dependencies
!pip install --upgrade pip wheel setuptools
!pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu121
!pip install -r requirements.txt
!pip install --no-cache-dir --no-build-isolation adam-atan2

# Clone repository (if not already done)
!git clone https://github.com/yourusername/TinyRecursiveInference.git
%cd TinyRecursiveInference

# Download and prepare dataset
!python -m dataset.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir data/arc1concept-aug-1000 \
  --subsets training evaluation concept \
  --test-set-name evaluation

# Start training
!python pretrain.py \
  arch=trm \
  data_paths="[data/arc1concept-aug-1000]" \
  arch.L_layers=2 \
  arch.H_cycles=3 \
  arch.L_cycles=4 \
  +run_name="colab_experiment"
```

For more control and better performance, see the platform-specific guides below.

---

## Platform-Specific Guides

### Google Colab

**Best for:** Quick experiments, prototyping, learning the codebase

**GPU Options:**
- Free tier: T4 (16GB VRAM) - limited runtime
- Colab Pro: V100 (16GB VRAM) or A100 (40GB VRAM)
- Colab Pro+: A100 (40GB VRAM) with longer runtimes

#### Setup Instructions

1. **Create a new Colab notebook** at [colab.research.google.com](https://colab.research.google.com)

2. **Enable GPU runtime:**
   - Runtime → Change runtime type → Hardware accelerator → GPU
   - For Colab Pro/Pro+, select "High-RAM" if available

3. **Clone the repository:**
```python
!git clone https://github.com/yourusername/TinyRecursiveInference.git
%cd TinyRecursiveInference
```

4. **Install dependencies:**
```python
!pip install --upgrade pip wheel setuptools
!pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu121
!pip install -r requirements.txt
!pip install --no-cache-dir --no-build-isolation adam-atan2
```

5. **Optional: Mount Google Drive for persistent storage:**
```python
from google.colab import drive
drive.mount('/content/drive')

# Create symlink to save checkpoints to Drive
!mkdir -p /content/drive/MyDrive/TinyRecursiveInference/checkpoints
!ln -s /content/drive/MyDrive/TinyRecursiveInference/checkpoints ./checkpoints
```

6. **Prepare dataset:**
```bash
# Download ARC-AGI data first (if not in Drive)
!mkdir -p kaggle/combined
# Upload arc-agi files to kaggle/combined/ or download from Kaggle

# Build dataset
!python -m dataset.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir data/arc1concept-aug-1000 \
  --subsets training evaluation concept \
  --test-set-name evaluation
```

7. **Start training with appropriate config for GPU memory:**

For T4 (16GB):
```bash
!python pretrain.py \
  arch=trm \
  data_paths="[data/arc1concept-aug-1000]" \
  arch.L_layers=2 \
  arch.H_cycles=2 \
  arch.L_cycles=3 \
  global_batch_size=32 \
  +run_name="t4_experiment"
```

For A100 (40GB):
```bash
!python pretrain.py \
  arch=trm \
  data_paths="[data/arc1concept-aug-1000]" \
  arch.L_layers=2 \
  arch.H_cycles=3 \
  arch.L_cycles=4 \
  global_batch_size=64 \
  +run_name="a100_experiment" \
  ema=True
```

#### Colab-Specific Tips

- **Session timeout:** Free Colab disconnects after ~12 hours. Pro/Pro+ extends this.
- **Save checkpoints frequently:** Use `checkpoint_every_eval=True` to save at each evaluation
- **Monitor GPU usage:** Add `!nvidia-smi` cells to check memory usage
- **Use wandb for tracking:** Even if session dies, wandb keeps your training logs
```python
import wandb
wandb.login()  # Enter your API key
# Training will automatically log to wandb if configured
```

---

### AWS EC2

**Best for:** Production training, multi-GPU setups, full control

**Recommended Instances:**
- `p3.2xlarge`: 1x V100 (16GB) - Good for experiments
- `p3.8xlarge`: 4x V100 (16GB) - Multi-GPU training
- `p4d.24xlarge`: 8x A100 (40GB) - Large-scale training
- `g5.xlarge`: 1x A10G (24GB) - Cost-effective option

#### Setup Instructions

1. **Launch EC2 instance:**

```bash
# Using AWS CLI
aws ec2 run-instances \
  --image-id ami-0c7217cdde317cfec \  # Deep Learning AMI (Ubuntu 20.04)
  --instance-type p3.2xlarge \
  --key-name your-key-pair \
  --security-group-ids sg-xxxxxxxxx \
  --subnet-id subnet-xxxxxxxxx \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":200}}]'
```

Or use the AWS Console:
- Navigate to EC2 → Launch Instance
- Choose "Deep Learning AMI (Ubuntu 20.04)" or "Deep Learning Base AMI"
- Select instance type (e.g., p3.2xlarge)
- Configure storage (recommend 200GB+ for datasets)
- Configure security group (allow SSH port 22)
- Launch and download key pair

2. **Connect to instance:**
```bash
ssh -i your-key.pem ubuntu@your-instance-ip
```

3. **Activate conda environment (if using Deep Learning AMI):**
```bash
source activate pytorch
# Or create new environment:
conda create -n trm python=3.10
conda activate trm
```

4. **Install dependencies:**
```bash
# Update CUDA toolkit if needed
sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-1

# Install PyTorch and dependencies
pip install --upgrade pip wheel setuptools
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu121
git clone https://github.com/yourusername/TinyRecursiveInference.git
cd TinyRecursiveInference
pip install -r requirements.txt
pip install --no-cache-dir --no-build-isolation adam-atan2
```

5. **Prepare dataset:**
```bash
# Download ARC-AGI data
mkdir -p kaggle/combined
cd kaggle/combined
# Upload or download arc-agi files here
cd ../..

# Build dataset
python -m dataset.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir data/arc1concept-aug-1000 \
  --subsets training evaluation concept \
  --test-set-name evaluation
```

6. **Single GPU training:**
```bash
python pretrain.py \
  arch=trm \
  data_paths="[data/arc1concept-aug-1000]" \
  arch.L_layers=2 \
  arch.H_cycles=3 \
  arch.L_cycles=4 \
  +run_name="aws_v100_run" \
  ema=True
```

7. **Multi-GPU training (e.g., on p3.8xlarge with 4 GPUs):**
```bash
torchrun --nproc-per-node 4 \
  --rdzv_backend=c10d \
  --rdzv_endpoint=localhost:0 \
  --nnodes=1 \
  pretrain.py \
  arch=trm \
  data_paths="[data/arc1concept-aug-1000]" \
  arch.L_layers=2 \
  arch.H_cycles=3 \
  arch.L_cycles=4 \
  global_batch_size=128 \
  +run_name="aws_4xv100_run" \
  ema=True
```

#### AWS-Specific Tips

- **Spot instances:** Save 70% cost using spot instances for interruptible training
```bash
aws ec2 request-spot-instances \
  --spot-price "1.50" \
  --instance-count 1 \
  --type "one-time" \
  --launch-specification file://specification.json
```

- **Auto-save to S3:** Sync checkpoints to S3 for durability
```bash
# Install AWS CLI
pip install awscli

# Sync checkpoints every hour (add to cron)
aws s3 sync ./checkpoints s3://your-bucket/trm-checkpoints/
```

- **Use tmux/screen:** Keep training running if SSH disconnects
```bash
tmux new -s training
# Start training
# Detach: Ctrl+B, then D
# Reattach: tmux attach -t training
```

- **Monitor costs:** Set up billing alerts in AWS Console

---

### Google Cloud Platform (GCP)

**Best for:** Academic research (free credits), integration with Google services

**Recommended Instances:**
- `n1-standard-8` + 1x T4 (16GB) - Budget option
- `n1-standard-16` + 1x V100 (16GB) - Balanced
- `a2-highgpu-1g` + 1x A100 (40GB) - High performance
- `a2-highgpu-8g` + 8x A100 (40GB) - Multi-GPU

#### Setup Instructions

1. **Create VM instance:**

Using gcloud CLI:
```bash
gcloud compute instances create trm-training \
  --zone=us-central1-a \
  --machine-type=n1-standard-16 \
  --accelerator=type=nvidia-tesla-v100,count=1 \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=200GB \
  --maintenance-policy=TERMINATE \
  --metadata="install-nvidia-driver=True"
```

Or use GCP Console:
- Navigate to Compute Engine → VM Instances → Create Instance
- Select machine type (e.g., n1-standard-16)
- Under "CPU platform and GPU", add GPU (e.g., 1x V100)
- Select "Deep Learning VM" image with PyTorch + CUDA
- Set boot disk to 200GB+
- Create

2. **Connect to instance:**
```bash
gcloud compute ssh trm-training --zone=us-central1-a
```

3. **Verify GPU:**
```bash
nvidia-smi
```

4. **Install dependencies:**
```bash
# Deep Learning VM comes with conda and CUDA pre-installed
conda activate base  # or create new env

pip install --upgrade pip wheel setuptools
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu121

git clone https://github.com/yourusername/TinyRecursiveInference.git
cd TinyRecursiveInference
pip install -r requirements.txt
pip install --no-cache-dir --no-build-isolation adam-atan2
```

5. **Prepare dataset and train:**
```bash
# Build dataset
python -m dataset.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir data/arc1concept-aug-1000 \
  --subsets training evaluation concept \
  --test-set-name evaluation

# Train
python pretrain.py \
  arch=trm \
  data_paths="[data/arc1concept-aug-1000]" \
  arch.L_layers=2 \
  arch.H_cycles=3 \
  arch.L_cycles=4 \
  +run_name="gcp_v100_run" \
  ema=True
```

#### GCP-Specific Tips

- **Preemptible VMs:** Save 80% using preemptible instances
```bash
gcloud compute instances create trm-training \
  --preemptible \
  --zone=us-central1-a \
  --machine-type=n1-standard-16 \
  --accelerator=type=nvidia-tesla-v100,count=1 \
  # ... other flags
```

- **Sync to Cloud Storage:**
```bash
# Install gsutil (usually pre-installed)
gsutil -m rsync -r ./checkpoints gs://your-bucket/trm-checkpoints/
```

- **Jupyter notebook access:**
Deep Learning VMs come with JupyterLab. Access via SSH tunnel:
```bash
gcloud compute ssh trm-training --zone=us-central1-a -- -L 8080:localhost:8080
# Open browser to localhost:8080
```

---

### Microsoft Azure

**Best for:** Enterprise users, Azure credits, Windows integration

**Recommended VMs:**
- `Standard_NC6s_v3`: 1x V100 (16GB)
- `Standard_NC24s_v3`: 4x V100 (16GB)
- `Standard_ND96asr_v4`: 8x A100 (40GB)

#### Setup Instructions

1. **Create VM:**

Using Azure CLI:
```bash
az vm create \
  --resource-group myResourceGroup \
  --name trm-training \
  --image microsoft-dsvm:ubuntu-2004:2004-gen2:latest \
  --size Standard_NC6s_v3 \
  --admin-username azureuser \
  --generate-ssh-keys \
  --os-disk-size-gb 200
```

Or use Azure Portal:
- Navigate to Virtual Machines → Create
- Select "Data Science Virtual Machine - Ubuntu 20.04"
- Choose VM size with GPU (e.g., NC6s_v3)
- Configure authentication (SSH key recommended)
- Set disk size to 200GB+
- Create

2. **Connect:**
```bash
ssh azureuser@your-vm-ip
```

3. **Activate conda and install:**
```bash
conda activate py38_default  # or create new env

pip install --upgrade pip wheel setuptools
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu121

git clone https://github.com/yourusername/TinyRecursiveInference.git
cd TinyRecursiveInference
pip install -r requirements.txt
pip install --no-cache-dir --no-build-isolation adam-atan2
```

4. **Train:**
```bash
python pretrain.py \
  arch=trm \
  data_paths="[data/arc1concept-aug-1000]" \
  arch.L_layers=2 \
  arch.H_cycles=3 \
  arch.L_cycles=4 \
  +run_name="azure_v100_run" \
  ema=True
```

#### Azure-Specific Tips

- **Low-priority VMs:** Save costs with low-priority VMs (can be evicted)
```bash
az vm create \
  --priority Low \
  --eviction-policy Deallocate \
  # ... other flags
```

- **Azure Blob Storage sync:**
```bash
pip install azure-storage-blob
# Use Azure Storage Explorer or az CLI to sync checkpoints
```

---

### Prime Intellect

**Best for:** Multi-node distributed training, accessing many GPUs

Prime Intellect provides distributed compute for ML training. Visit [primeintellect.ai](https://primeintellect.ai) for access.

#### Setup Instructions

1. **Request access** to Prime Intellect platform

2. **Create training job:**
```yaml
# prime_config.yaml
name: trm-training
gpu: A100  # or H100
gpu_count: 8
nodes: 2

setup:
  - git clone https://github.com/yourusername/TinyRecursiveInference.git
  - cd TinyRecursiveInference
  - pip install -r requirements.txt
  - pip install --no-cache-dir --no-build-isolation adam-atan2

command: |
  torchrun --nproc-per-node 8 \
    --nnodes 2 \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    pretrain.py \
    arch=trm \
    data_paths="[data/arc1concept-aug-1000]" \
    arch.L_layers=2 \
    arch.H_cycles=3 \
    arch.L_cycles=4 \
    global_batch_size=512 \
    +run_name="prime_16xA100" \
    ema=True
```

3. **Submit job:**
```bash
prime submit prime_config.yaml
```

For detailed multi-node training instructions, see [AGENTS.md](../AGENTS.md).

---

### HuggingFace Spaces

**Best for:** Interactive demos, sharing trained models

While HuggingFace Spaces is primarily for deployment, you can use it for light training or fine-tuning.

#### Setup Instructions

1. **Create a new Space** at [huggingface.co/spaces](https://huggingface.co/spaces)
   - Choose "Gradio" or "Streamlit" SDK
   - Select GPU hardware (T4 for upgrade tier)

2. **Upload code:**
```bash
git clone https://huggingface.co/spaces/your-username/your-space
cd your-space

# Copy TinyRecursiveInference code
cp -r /path/to/TinyRecursiveInference/* .

# Create app.py for Gradio interface
cat > app.py << 'EOF'
import gradio as gr
import torch

# Load model
from models.recursive_reasoning.trm import TinyRecursiveReasoningModel_ACTV1
# ... model loading code ...

def solve_puzzle(puzzle_input):
    # Inference code
    pass

demo = gr.Interface(fn=solve_puzzle, inputs="text", outputs="text")
demo.launch()
EOF

git add .
git commit -m "Add TinyRecursiveInference"
git push
```

**Note:** HuggingFace Spaces is better suited for inference than training. For serious training, use dedicated GPU compute.

---

## GPU Configuration Guide

### Recommended Configurations by GPU Memory

#### 16GB VRAM (T4, V100)

**Minimal config:**
```bash
python pretrain.py \
  arch=trm \
  data_paths="[data/arc1concept-aug-1000]" \
  arch.L_layers=2 \
  arch.H_cycles=2 \
  arch.L_cycles=3 \
  global_batch_size=32 \
  +run_name="16gb_minimal"
```

**Optimized config:**
```bash
python pretrain.py \
  arch=trm \
  data_paths="[data/arc1concept-aug-1000]" \
  arch.L_layers=2 \
  arch.H_cycles=3 \
  arch.L_cycles=4 \
  global_batch_size=48 \
  +run_name="16gb_optimized"
```

#### 24GB VRAM (A10G, RTX 3090/4090)

```bash
python pretrain.py \
  arch=trm \
  data_paths="[data/arc1concept-aug-1000]" \
  arch.L_layers=2 \
  arch.H_cycles=3 \
  arch.L_cycles=4 \
  global_batch_size=64 \
  +run_name="24gb_run" \
  ema=True
```

#### 40GB VRAM (A100)

**Single GPU:**
```bash
python pretrain.py \
  arch=trm \
  data_paths="[data/arc1concept-aug-1000]" \
  arch.L_layers=2 \
  arch.H_cycles=3 \
  arch.L_cycles=4 \
  global_batch_size=96 \
  +run_name="a100_single" \
  ema=True
```

**Multi-GPU (4x A100):**
```bash
torchrun --nproc-per-node 4 pretrain.py \
  arch=trm \
  data_paths="[data/arc1concept-aug-1000]" \
  arch.L_layers=2 \
  arch.H_cycles=3 \
  arch.L_cycles=4 \
  global_batch_size=256 \
  +run_name="4xa100_run" \
  ema=True
```

#### 80GB VRAM (A100 80GB, H100)

```bash
python pretrain.py \
  arch=trm \
  data_paths="[data/arc1concept-aug-1000]" \
  arch.L_layers=3 \
  arch.H_cycles=4 \
  arch.L_cycles=5 \
  global_batch_size=128 \
  +run_name="h100_run" \
  ema=True
```

### Memory Optimization Tips

If you encounter OOM (Out of Memory) errors:

1. **Reduce batch size:**
```bash
global_batch_size=24  # Start smaller
```

2. **Reduce cycles:**
```bash
arch.H_cycles=2
arch.L_cycles=3
```

3. **Reduce layers:**
```bash
arch.L_layers=1
```

4. **Disable EMA:**
```bash
ema=False
```

5. **Disable torch.compile:**
```bash
export DISABLE_COMPILE=1
python pretrain.py ...
```

6. **Use gradient accumulation:** (modify code to accumulate gradients)

---

## Cost Estimates

### Per-Hour Costs (Approximate)

| Platform | Instance | GPU | VRAM | On-Demand | Spot/Preemptible |
|----------|----------|-----|------|-----------|------------------|
| **AWS** | p3.2xlarge | 1x V100 | 16GB | $3.06/hr | $0.92/hr |
| **AWS** | p3.8xlarge | 4x V100 | 16GB | $12.24/hr | $3.67/hr |
| **AWS** | g5.xlarge | 1x A10G | 24GB | $1.006/hr | $0.30/hr |
| **AWS** | p4d.24xlarge | 8x A100 | 40GB | $32.77/hr | ~$10/hr |
| **GCP** | n1-std-8 + T4 | 1x T4 | 16GB | $0.95/hr | $0.29/hr |
| **GCP** | n1-std-16 + V100 | 1x V100 | 16GB | $2.48/hr | $0.74/hr |
| **GCP** | a2-highgpu-1g | 1x A100 | 40GB | $3.67/hr | $1.10/hr |
| **Azure** | NC6s_v3 | 1x V100 | 16GB | $3.06/hr | $0.61/hr |
| **Azure** | NC24s_v3 | 4x V100 | 16GB | $12.24/hr | $2.45/hr |
| **Colab** | Pro | V100/A100 | 16-40GB | $10/month | N/A |
| **Colab** | Pro+ | A100 | 40GB | $50/month | N/A |

### Training Time Estimates

**ARC-AGI-1 dataset (400 puzzles, 1000 augmentations):**

- **1x V100 (16GB):** ~12-24 hours for 100 epochs
- **1x A100 (40GB):** ~8-16 hours for 100 epochs
- **4x A100 (40GB):** ~3-5 hours for 100 epochs

**Total Cost Examples:**

- AWS p3.2xlarge (spot) for 20 hours: $18.40
- GCP a2-highgpu-1g (preemptible) for 12 hours: $13.20
- Colab Pro+ for 1 month: $50 (unlimited within limits)

### Cost Optimization Strategies

1. **Use spot/preemptible instances:** Save 70-80%
2. **Use Colab Pro+ for experimentation:** Fixed monthly cost
3. **Train during off-peak hours:** Some providers offer discounts
4. **Stop instances when not training:** Don't leave VMs running idle
5. **Use smaller models first:** Validate approach before scaling up
6. **Monitor training:** Stop early if not converging
7. **Share resources:** Collaborate with team to split costs

---

## Troubleshooting

### Out of Memory (OOM) Errors

**Symptom:** `RuntimeError: CUDA out of memory`

**Solutions:**
1. Reduce `global_batch_size`:
   ```bash
   global_batch_size=16  # or lower
   ```

2. Reduce model size:
   ```bash
   arch.H_cycles=2
   arch.L_cycles=3
   arch.L_layers=1
   ```

3. Disable EMA:
   ```bash
   ema=False
   ```

4. Clear CUDA cache in code (add to pretrain.py):
   ```python
   torch.cuda.empty_cache()
   ```

5. Check for memory leaks:
   ```bash
   nvidia-smi -l 1  # Monitor GPU memory usage
   ```

### CUDA Errors

**Symptom:** `RuntimeError: CUDA error: device-side assert triggered`

**Solutions:**
1. Run with CUDA_LAUNCH_BLOCKING for better error messages:
   ```bash
   CUDA_LAUNCH_BLOCKING=1 python pretrain.py ...
   ```

2. Check PyTorch and CUDA compatibility:
   ```python
   import torch
   print(torch.cuda.is_available())
   print(torch.version.cuda)
   ```

3. Update CUDA drivers:
   ```bash
   # Check current version
   nvidia-smi

   # Update (Ubuntu)
   sudo apt-get update
   sudo apt-get install --upgrade cuda-drivers
   ```

### Slow Training

**Symptom:** Training is significantly slower than expected

**Solutions:**
1. Check GPU utilization:
   ```bash
   nvidia-smi -l 1
   # Look for GPU-Util percentage
   ```

2. Enable torch.compile (should be default):
   ```bash
   # Make sure DISABLE_COMPILE is not set
   unset DISABLE_COMPILE
   ```

3. Check dataloader workers:
   ```bash
   # In cfg_pretrain.yaml, increase num_workers
   dataloader_num_workers: 4
   ```

4. Profile the code:
   ```python
   # Add to pretrain.py
   with torch.profiler.profile() as prof:
       # training code
   print(prof.key_averages().table())
   ```

5. Check for CPU bottlenecks:
   ```bash
   htop  # Monitor CPU usage
   ```

### Multi-GPU Issues

**Symptom:** Training crashes or hangs with multiple GPUs

**Solutions:**
1. Check NCCL settings:
   ```bash
   export NCCL_DEBUG=INFO
   export NCCL_IB_DISABLE=1  # Disable InfiniBand if not available
   ```

2. Verify all GPUs are visible:
   ```bash
   python -c "import torch; print(torch.cuda.device_count())"
   ```

3. Use correct torchrun command:
   ```bash
   torchrun --nproc-per-node <NUM_GPUS> \
     --rdzv_backend=c10d \
     --rdzv_endpoint=localhost:0 \
     --nnodes=1 \
     pretrain.py ...
   ```

4. Check for port conflicts:
   ```bash
   # Try different port
   --rdzv_endpoint=localhost:29500
   ```

### Dataset Issues

**Symptom:** `FileNotFoundError` or dataset loading errors

**Solutions:**
1. Verify dataset was built correctly:
   ```bash
   ls -lh data/arc1concept-aug-1000/train/
   # Should see .npy files
   ```

2. Check dataset.json:
   ```bash
   cat data/arc1concept-aug-1000/dataset.json
   ```

3. Rebuild dataset:
   ```bash
   rm -rf data/arc1concept-aug-1000
   python -m dataset.build_arc_dataset \
     --input-file-prefix kaggle/combined/arc-agi \
     --output-dir data/arc1concept-aug-1000 \
     --subsets training evaluation concept \
     --test-set-name evaluation
   ```

### Checkpoint Loading Issues

**Symptom:** `RuntimeError: Error(s) in loading state_dict`

**Solutions:**
1. Check architecture matches:
   ```bash
   # Use same arch config as when checkpoint was saved
   arch=trm
   ```

2. Allow puzzle embedding resize:
   ```python
   # This is automatic in the code, but verify
   # Model should resize puzzle embeddings for new data
   ```

3. Load with strict=False (modify code if needed):
   ```python
   model.load_state_dict(checkpoint['model'], strict=False)
   ```

### wandb Issues

**Symptom:** wandb login fails or doesn't log

**Solutions:**
1. Login manually:
   ```bash
   wandb login YOUR_API_KEY
   ```

2. Disable wandb:
   ```bash
   export WANDB_MODE=offline
   ```

3. Check wandb status:
   ```python
   import wandb
   print(wandb.run)
   ```

### SSH Disconnection

**Symptom:** Training stops when SSH session closes

**Solutions:**
1. Use tmux or screen:
   ```bash
   tmux new -s training
   python pretrain.py ...
   # Detach: Ctrl+B, then D
   # Reattach later: tmux attach -t training
   ```

2. Use nohup:
   ```bash
   nohup python pretrain.py ... > training.log 2>&1 &
   ```

3. Configure SSH keepalive in `~/.ssh/config`:
   ```
   Host *
     ServerAliveInterval 60
     ServerAliveCountMax 10
   ```

---

## Next Steps

After successfully training your model:

### 1. Evaluate Performance

Run evaluation on test set:
```bash
python pretrain.py \
  arch=trm \
  data_paths="[data/arc1concept-aug-1000]" \
  load_checkpoint="checkpoints/your_run/checkpoint_best.pt" \
  epochs=0  # Skip training, only evaluate
```

### 2. Analyze Results

Check wandb dashboard for:
- Training/validation loss curves
- Accuracy metrics
- Attention visualizations (if enabled)

### 3. Export Model

Save model for deployment:
```python
import torch

# Load checkpoint
checkpoint = torch.load("checkpoints/your_run/checkpoint_best.pt")
model = create_model(config)
model.load_state_dict(checkpoint['model'])

# Export to TorchScript
scripted_model = torch.jit.script(model)
scripted_model.save("model_scripted.pt")

# Or export to ONNX
dummy_input = torch.randn(1, 512)
torch.onnx.export(model, dummy_input, "model.onnx")
```

### 4. Deploy

See deployment guides:
- **Edge Deployment:** [SNAPDRAGON_DEPLOYMENT.md](SNAPDRAGON_DEPLOYMENT.md) for mobile/edge devices
- **Cloud Deployment:** Deploy as API service on cloud platforms
- **Interactive Demo:** Create Gradio/Streamlit app on HuggingFace Spaces

### 5. Fine-tune

Fine-tune on specific tasks:
```bash
python pretrain.py \
  arch=trm \
  data_paths="[data/sudoku-extreme-1k-aug-1000]" \
  load_checkpoint="checkpoints/your_run/checkpoint_best.pt" \
  lr=1e-5 \
  epochs=50 \
  +run_name="finetune_sudoku"
```

### 6. Experiment

Try different architectures:
```bash
# Hierarchical model
python pretrain.py arch=trm_hier6 ...

# Single-z variant
python pretrain.py arch=trm_singlez ...

# Baseline transformer
python pretrain.py arch=transformers_baseline ...
```

### 7. Scale Up

For production training:
- Use multi-node distributed training (see [AGENTS.md](../AGENTS.md))
- Train on larger datasets
- Experiment with larger models
- Use mixed-precision training for speed

### 8. Contribute

Share your results:
- Open issues/PRs on GitHub
- Share trained checkpoints
- Write blog posts about your experiments
- Contribute improvements to the codebase

---

## Additional Resources

- **Main README:** [../README.md](../README.md)
- **Multi-node Training:** [AGENTS.md](../AGENTS.md)
- **Edge Deployment:** [SNAPDRAGON_DEPLOYMENT.md](SNAPDRAGON_DEPLOYMENT.md)
- **Paper:** https://arxiv.org/abs/2510.04871
- **Discord/Community:** [Link to community if available]

## Getting Help

If you encounter issues not covered here:

1. Check GitHub Issues
2. Review CLAUDE.md for architecture details
3. Ask in community forums/Discord
4. Open a new GitHub issue with:
   - Platform and GPU type
   - Full error message
   - Training command used
   - Environment info (`nvidia-smi`, `python --version`, `torch.__version__`)

Happy training!
