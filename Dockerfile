# Multi-stage Dockerfile for TinyRecursiveInference
# Supports both training and inference workloads

# ============================================================================
# Base Stage: Common dependencies
# ============================================================================
FROM nvidia/cuda:12.6.0-cudnn-devel-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    python3-dev \
    git \
    wget \
    curl \
    build-essential \
    ninja-build \
    && rm -rf /var/lib/apt/lists/*

# Create symbolic link for python
RUN ln -sf /usr/bin/python3.10 /usr/bin/python

# Upgrade pip
RUN python -m pip install --no-cache-dir --upgrade pip wheel setuptools

# Set working directory
WORKDIR /workspace

# ============================================================================
# Training Stage: Full training environment
# ============================================================================
FROM base AS training

# Install PyTorch with CUDA support
RUN pip install --no-cache-dir \
    --pre --upgrade torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/nightly/cu126

# Copy requirements and install dependencies
COPY requirements.txt /workspace/
RUN pip install --no-cache-dir -r requirements.txt

# Install adam-atan2 optimizer
RUN pip install --no-cache-dir --no-build-isolation adam-atan2

# Copy project files
COPY . /workspace/

# Set environment variables for training
ENV WANDB_API_KEY=""
ENV HUGGINGFACE_TOKEN=""

# Default command for training
CMD ["python", "pretrain.py", "arch=trm", "data_paths=[data/arc1concept-aug-1000]"]

# ============================================================================
# Inference Stage: Lightweight inference-only environment
# ============================================================================
FROM base AS inference

# Install PyTorch CPU version for inference (lighter weight)
RUN pip install --no-cache-dir \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install minimal dependencies for inference
COPY requirements.txt /workspace/
RUN pip install --no-cache-dir \
    omegaconf \
    pydantic \
    numpy \
    einops \
    huggingface_hub \
    gradio

# Copy only necessary files for inference
COPY tiny_recursive_inference/ /workspace/tiny_recursive_inference/
COPY models/ /workspace/models/
COPY utils/ /workspace/utils/
COPY pretrain.py /workspace/
COPY puzzle_dataset.py /workspace/

# Expose Gradio port
EXPOSE 7860

# Default command for inference (Gradio app)
CMD ["python", "-m", "tiny_recursive_inference.gradio_app", "--server-name", "0.0.0.0", "--server-port", "7860"]

# ============================================================================
# Development Stage: Full development environment with testing tools
# ============================================================================
FROM training AS development

# Install development and testing dependencies
COPY tests/requirements.txt /workspace/tests/
RUN pip install --no-cache-dir \
    -r tests/requirements.txt \
    black \
    ruff \
    mypy \
    ipython \
    jupyter \
    jupyterlab

# Install pre-commit hooks
COPY .pre-commit-config.yaml /workspace/
RUN pip install --no-cache-dir pre-commit && \
    git init . && \
    pre-commit install --install-hooks || true

# Default command for development
CMD ["/bin/bash"]
