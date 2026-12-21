# Contributing to llmprogram

Thank you for your interest in contributing to `llmprogram`! This document provides guidelines and information for contributors.

## 🚀 Quick Start

### Development Setup

1. **Clone the repository:**
```bash
git clone https://github.com/your-username/llmprogram.git
cd llmprogram
```

2. **Install Poetry (if not already installed):**
```bash
curl -sSL https://install.python-poetry.org | python3 -
```

3. **Install dependencies:**
```bash
make dev-install
# or manually:
poetry install
poetry run pre-commit install
```

4. **Set up environment:**
```bash
export OPENAI_API_KEY='your-api-key'
```

5. **Run tests to verify setup:**
```bash
make test
```

## 🛠️ Development Workflow

### Available Commands

We use a Makefile for common development tasks:

```bash
# Development setup
make dev-install        # Install dev dependencies + pre-commit hooks

# Code quality
make lint              # Run linting (ruff)
make format            # Format code (black + ruff --fix)
make type-check        # Run type checking (mypy)
make quality           # Run all quality checks

# Testing
make test              # Run tests with coverage
make test-fast         # Run tests without coverage
make ci                # Run full CI pipeline (quality + test)

# Utilities
make clean             # Clean up generated files
make dev-server        # Run development web server
make examples          # Generate example programs
```

### Code Quality Standards

We maintain high code quality standards using:

- **Linting:** `ruff` for fast Python linting
- **Formatting:** `black` for consistent code formatting
- **Type Checking:** `mypy` for static type analysis
- **Testing:** `pytest` with coverage reporting
- **Pre-commit Hooks:** Automatic code quality checks

### Pre-commit Hooks

Pre-commit hooks run automatically on each commit:

```bash
# Install hooks (done by make dev-install)
poetry run pre-commit install

# Run hooks manually on all files
make pre-commit
```

## 🧪 Testing

### Test Structure

```
tests/
├── conftest.py           # Pytest fixtures and configuration
├── test_llm_program.py   # Core LLMProgram functionality tests
├── test_cli.py           # CLI interface tests
├── test_web.py           # Web API tests
└── test_analytics.py     # Analytics engine tests
```

### Writing Tests

#### Unit Tests
```python
import pytest
from llmprogram import LLMProgram

class TestMyFeature:
    def test_basic_functionality(self, sample_program_yaml):
        """Test basic functionality with descriptive name."""
        program = LLMProgram(str(sample_program_yaml))
        # Test implementation
        assert expected_result == actual_result

    @pytest.mark.asyncio
    async def test_async_functionality(self, llm_program_with_mocks):
        """Test async functionality."""
        result = await llm_program_with_mocks(text="test")
        assert "result" in result
```

#### Integration Tests
```python
@pytest.mark.integration
async def test_end_to_end_workflow(self, temp_dir):
    """Test complete workflow integration."""
    # Test implementation
```

#### Test Fixtures

Use existing fixtures from `conftest.py`:
- `temp_dir`: Temporary directory for test files
- `sample_program_config`: Sample YAML configuration
- `sample_program_yaml`: Sample YAML file path
- `llm_program_with_mocks`: LLMProgram with mocked dependencies
- `mock_openai_client`: Mocked OpenAI client
- `mock_analytics_engine`: Mocked analytics engine

### Running Tests

```bash
# Run all tests
make test

# Run specific test file
poetry run pytest tests/test_llm_program.py

# Run with specific markers
poetry run pytest -m "not integration"

# Run with coverage report
poetry run pytest --cov=llmprogram --cov-report=html
```

## 📝 Documentation

### Code Documentation

- Use docstrings for all public functions and classes
- Follow Google-style docstring format
- Include type hints for all function parameters and return values

```python
async def process_text(
    text: str,
    options: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Process text using the LLM program.

    Args:
        text: The input text to process
        options: Optional processing parameters

    Returns:
        Dictionary containing the processed results

    Raises:
        LLMValidationError: If input validation fails
        LLMProgramError: If program execution fails
    """
```

### README Updates

When adding new features:
1. Update the main README.md with usage examples
2. Update examples/README.md if adding examples
3. Add docstring documentation to new functions

## 🐛 Bug Reports

### Before Submitting

1. Check existing issues to avoid duplicates
2. Test with the latest version
3. Prepare a minimal reproduction case

### Bug Report Template

```markdown
**Describe the bug**
A clear description of what the bug is.

**To Reproduce**
Steps to reproduce the behavior:
1. Run command '...'
2. With input '...'
3. See error

**Expected behavior**
What you expected to happen.

**Environment:**
- Python version: [e.g. 3.9]
- llmprogram version: [e.g. 0.1.2]
- OS: [e.g. Ubuntu 20.04]

**Additional context**
Error messages, logs, or other relevant information.
```

## ✨ Feature Requests

### Feature Request Template

```markdown
**Is your feature request related to a problem?**
A clear description of the problem.

**Describe the solution you'd like**
A clear description of what you want to happen.

**Describe alternatives you've considered**
Alternative solutions or features you've considered.

**Additional context**
Any other context about the feature request.
```

## 🔧 Code Contributions

### Contribution Process

1. **Fork the repository**
2. **Create a feature branch:**
   ```bash
   git checkout -b feature/amazing-feature
   ```
3. **Make your changes:**
   - Write code following our style guidelines
   - Add tests for new functionality
   - Update documentation as needed
4. **Run quality checks:**
   ```bash
   make ci
   ```
5. **Commit your changes:**
   ```bash
   git commit -m "Add amazing feature"
   ```
6. **Push to your fork:**
   ```bash
   git push origin feature/amazing-feature
   ```
7. **Open a Pull Request**

### Pull Request Guidelines

#### PR Title Format
- Use descriptive titles
- Include type prefix: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`
- Examples:
  - `feat: add streaming support for batch processing`
  - `fix: resolve cache key generation when cache disabled`
  - `docs: update installation instructions`

#### PR Description Template
```markdown
## Description
Brief description of changes.

## Type of Change
- [ ] Bug fix (non-breaking change that fixes an issue)
- [ ] New feature (non-breaking change that adds functionality)
- [ ] Breaking change (fix or feature that would cause existing functionality to not work as expected)
- [ ] Documentation update

## Testing
- [ ] Added tests for new functionality
- [ ] All tests pass locally
- [ ] Updated relevant documentation

## Checklist
- [ ] Code follows style guidelines
- [ ] Self-review completed
- [ ] Documentation updated
- [ ] No breaking changes (or clearly documented)
```

### Code Style Guidelines

#### Python Code Style

1. **Follow PEP 8** (enforced by `black` and `ruff`)
2. **Use type hints** for all function signatures
3. **Write descriptive variable names**
4. **Keep functions focused and small**
5. **Use async/await** for I/O operations

#### Example:
```python
from typing import Dict, Any, Optional

async def validate_and_process_input(
    input_data: Dict[str, Any],
    schema: Dict[str, Any],
    options: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Validate input against schema and process it.

    Args:
        input_data: The data to validate and process
        schema: JSON schema for validation
        options: Optional processing parameters

    Returns:
        Processed and validated data

    Raises:
        LLMValidationError: If validation fails
    """
    # Implementation here
```

### Commit Message Guidelines

Follow conventional commit format:

```
<type>[optional scope]: <description>

[optional body]

[optional footer(s)]
```

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, etc)
- `refactor`: Code refactoring
- `test`: Adding or updating tests
- `chore`: Maintenance tasks

Examples:
```
feat(cli): add streaming support for batch processing

fix(cache): resolve key generation when cache disabled

docs(examples): add comprehensive usage examples

test(analytics): add integration tests for DuckDB operations
```

## 🏗️ Architecture Guidelines

### Core Principles

1. **Modularity:** Keep components loosely coupled
2. **Async-first:** Use async/await for I/O operations
3. **Type Safety:** Leverage Python's type system
4. **Error Handling:** Provide clear, actionable error messages
5. **Testing:** Maintain high test coverage

### Adding New Features

#### 1. Core LLMProgram Features
- Add functionality to `llmprogram/LLMProgram.py`
- Update type hints and docstrings
- Add comprehensive tests
- Update examples if applicable

#### 2. CLI Features
- Add commands to `llmprogram/cli.py`
- Follow existing command patterns
- Add integration tests
- Update help documentation

#### 3. Web API Features
- Add endpoints to `llmprogram/web.py`
- Follow FastAPI best practices
- Add Pydantic models for validation
- Add API tests

#### 4. Analytics Features
- Update `llmprogram/analytics.py`
- Ensure DuckDB compatibility
- Add proper error handling
- Add analytics tests

### Performance Considerations

1. **Async Operations:** Use async/await for all I/O
2. **Caching:** Implement appropriate caching strategies
3. **Batch Processing:** Support efficient batch operations
4. **Memory Management:** Avoid memory leaks in long-running processes

## 🚀 Release Process

### Version Numbering

We follow [Semantic Versioning](https://semver.org/):
- `MAJOR.MINOR.PATCH`
- MAJOR: Breaking changes
- MINOR: New features (backward compatible)
- PATCH: Bug fixes (backward compatible)

### Release Checklist

1. Update version in `pyproject.toml`
2. Update CHANGELOG.md: move the `## [Unreleased]` entries into a new `## [X.Y.Z] - YYYY-MM-DD` section
3. Run full test suite
4. Create release PR
5. After merge, tag and push: `git tag vX.Y.Z && git push origin vX.Y.Z`
6. The release workflow creates a **draft** GitHub Release with that changelog section as its notes (it fails if the section is missing)
7. Review the draft and click **Publish release**; publishing starts the PyPI workflow

## 🤝 Community Guidelines

### Code of Conduct

- Be respectful and inclusive
- Focus on constructive feedback
- Help others learn and grow
- Maintain a professional tone

### Getting Help

- **GitHub Issues:** Bug reports and feature requests
- **GitHub Discussions:** Questions and general discussion
- **Documentation:** Check README and examples first

### Recognition

Contributors are recognized in:
- CONTRIBUTORS.md file
- GitHub contributors graph
- Release notes for significant contributions

Thank you for contributing to `llmprogram`! 🎉