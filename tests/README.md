# TinyRecursiveInference Test Suite

This directory contains the test suite for TinyRecursiveInference.

## Running Tests

### Install test dependencies

```bash
pip install -r tests/requirements.txt
```

### Run all tests

```bash
pytest
```

### Run specific test categories

```bash
# Unit tests only (fast)
pytest -m unit

# Integration tests
pytest -m integration

# Skip slow tests
pytest -m "not slow"

# Skip tests requiring Hugging Face authentication
pytest -m "not hf"
```

### Run with coverage

```bash
pytest --cov=tiny_recursive_inference --cov-report=html
```

Then open `htmlcov/index.html` in your browser to view the coverage report.

## Test Organization

- `conftest.py` - Pytest configuration and shared fixtures
- `test_config.py` - Tests for configuration classes
- `test_publishers.py` - Tests for dataset/model publishing
- `test_pipeline.py` - Tests for pipeline orchestration
- `test_model_loader.py` - Tests for model loading utilities
- `test_inference.py` - Tests for inference functionality

## Writing Tests

### Example unit test

```python
def test_my_function():
    """Test description."""
    result = my_function(input_value)
    assert result == expected_value
```

### Example with fixtures

```python
def test_with_temp_dir(temp_dir):
    """Test using temporary directory fixture."""
    test_file = temp_dir / "test.txt"
    test_file.write_text("hello")
    assert test_file.read_text() == "hello"
```

### Example with markers

```python
@pytest.mark.slow
@pytest.mark.gpu
def test_training_loop():
    """Slow test requiring GPU."""
    # Test code here
    pass
```

## Continuous Integration

Tests are automatically run via GitHub Actions on:
- Every push to main branch
- Every pull request
- Nightly builds

See `.github/workflows/test.yml` for CI configuration.
