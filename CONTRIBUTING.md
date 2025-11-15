# Contributing to TinyRecursiveInference

Thank you for your interest in contributing to TinyRecursiveInference! This document provides guidelines and instructions for contributing.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Making Changes](#making-changes)
- [Testing](#testing)
- [Code Style](#code-style)
- [Submitting Changes](#submitting-changes)
- [Reporting Issues](#reporting-issues)

## Code of Conduct

By participating in this project, you agree to maintain a respectful and collaborative environment. Be kind, constructive, and help others learn.

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/YOUR_USERNAME/TinyRecursiveInference.git
   cd TinyRecursiveInference
   ```

3. **Add upstream remote**:
   ```bash
   git remote add upstream https://github.com/HarleyCoops/TinyRecursiveInference.git
   ```

## Development Setup

### Prerequisites

- Python 3.10 or higher
- CUDA 12.6+ (for GPU training)
- Git

### Install Dependencies

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install --upgrade pip wheel setuptools
pip install -r requirements.txt
pip install -r tests/requirements.txt

# Install development tools
pip install black ruff mypy pre-commit
```

### Set Up Pre-commit Hooks

```bash
pre-commit install
```

This will automatically run code formatting and linting before each commit.

## Making Changes

### Creating a Branch

Always create a new branch for your changes:

```bash
git checkout -b feature/my-new-feature
# or
git checkout -b fix/issue-123
```

Branch naming conventions:
- `feature/` - New features
- `fix/` - Bug fixes
- `docs/` - Documentation updates
- `refactor/` - Code refactoring
- `test/` - Test improvements

### Code Changes

1. **Make your changes** following the code style guidelines below
2. **Add tests** for new functionality
3. **Update documentation** as needed
4. **Run tests** to ensure nothing breaks
5. **Commit your changes** with clear, descriptive messages

## Testing

### Running Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_config.py

# Run with coverage
pytest --cov=tiny_recursive_inference --cov-report=html

# Run only fast tests
pytest -m "not slow and not gpu"
```

### Writing Tests

- Place tests in the `tests/` directory
- Use descriptive test names: `test_function_name_should_do_something()`
- Use fixtures from `conftest.py` for common setup
- Mark slow or GPU tests appropriately:
  ```python
  @pytest.mark.slow
  @pytest.mark.gpu
  def test_training_loop():
      pass
  ```

## Code Style

### Python Style Guide

We follow [PEP 8](https://pep8.org/) with some modifications:

- **Line length**: 100 characters (enforced by Black)
- **Formatting**: Use Black for automatic formatting
- **Import order**: Enforced by Ruff
- **Type hints**: Encouraged but not required

### Automatic Formatting

Format your code before committing:

```bash
# Format all Python files
black .

# Check formatting without changes
black --check .

# Lint with ruff
ruff check --fix .
```

### Docstrings

Use Google-style docstrings:

```python
def my_function(arg1: str, arg2: int) -> bool:
    """Short description of function.

    Longer description if needed. Explain the purpose,
    behavior, and any important details.

    Args:
        arg1: Description of arg1
        arg2: Description of arg2

    Returns:
        Description of return value

    Raises:
        ValueError: When arg2 is negative
    """
    if arg2 < 0:
        raise ValueError("arg2 must be non-negative")
    return len(arg1) > arg2
```

## Submitting Changes

### Commit Messages

Write clear, concise commit messages:

```
Add feature X to improve Y

- Implement function foo() for handling Z
- Add tests for new functionality
- Update documentation in README.md

Fixes #123
```

Format:
- First line: Summary (50 chars or less)
- Blank line
- Detailed description (wrap at 72 chars)
- Reference related issues

### Pull Request Process

1. **Update your branch** with latest upstream changes:
   ```bash
   git fetch upstream
   git rebase upstream/main
   ```

2. **Push to your fork**:
   ```bash
   git push origin feature/my-new-feature
   ```

3. **Create Pull Request** on GitHub:
   - Use a clear, descriptive title
   - Describe what changes you made and why
   - Reference related issues
   - Include screenshots for UI changes
   - Ensure all CI checks pass

4. **Code Review**:
   - Address reviewer feedback
   - Push additional commits to your branch
   - Request re-review when ready

5. **Merge**:
   - Squash commits if requested
   - Maintainer will merge when approved

## Reporting Issues

### Bug Reports

Include:
- Clear, descriptive title
- Steps to reproduce
- Expected vs. actual behavior
- Environment details (OS, Python version, CUDA version)
- Error messages and stack traces
- Minimal code example if possible

### Feature Requests

Include:
- Clear description of the feature
- Use case / motivation
- Proposed implementation (if you have ideas)
- Any alternatives you've considered

## Development Tips

### Running Training Locally

```bash
# Small test run
python pretrain.py arch=trm data_paths="[data/test]" epochs=10

# Multi-GPU
torchrun --nproc-per-node=4 pretrain.py arch=trm data_paths="[data/arc1concept-aug-1000]"
```

### Using Docker

```bash
# Build and run development container
docker-compose up dev

# Run tests in container
docker-compose run --rm dev pytest
```

### Debugging

- Use `python -m pdb` for debugging
- Set `WANDB_MODE=offline` to disable W&B logging during development
- Use smaller datasets for faster iteration

## Questions?

- Open an issue for questions about contributing
- Check existing issues and PRs for similar discussions
- Refer to the main README.md for project overview

## License

By contributing, you agree that your contributions will be licensed under the same license as the project (MIT License).
