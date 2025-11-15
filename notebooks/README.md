# TinyRecursiveInference Notebooks

This directory contains example Jupyter notebooks demonstrating how to use TinyRecursiveInference.

## Available Notebooks

### Getting Started
- `01_quickstart_training.ipynb` - Quick start guide for training a TRM model
- `02_inference_demo.ipynb` - Running inference with trained models
- `03_dataset_preparation.ipynb` - Preparing custom datasets
- `04_publishing_workflow.ipynb` - Publishing datasets and models to Hugging Face

### Advanced
- `05_architecture_customization.ipynb` - Modifying and experimenting with architectures
- `06_distributed_training.ipynb` - Multi-GPU and multi-node training
- `07_deployment.ipynb` - Deploying models for production

## Running Notebooks

### Local Jupyter

```bash
# Install Jupyter
pip install jupyter jupyterlab

# Launch Jupyter Lab
jupyter lab

# Or Jupyter Notebook
jupyter notebook
```

### Docker

```bash
# Run development container with Jupyter
docker-compose up dev

# Access at http://localhost:8888
```

### Google Colab

Most notebooks can run on Google Colab with minor modifications:
1. Upload notebook to Google Drive
2. Open with Google Colab
3. Add GPU runtime: Runtime > Change runtime type > GPU

## Requirements

All notebooks assume you have:
- Installed all dependencies from `requirements.txt`
- Downloaded or prepared datasets
- Set up environment variables (WANDB_API_KEY, HUGGINGFACE_TOKEN if needed)

## Contributing

To add a new notebook:
1. Follow the naming convention: `##_descriptive_name.ipynb`
2. Include clear markdown cells explaining each step
3. Test on a clean environment
4. Add to this README under appropriate section
