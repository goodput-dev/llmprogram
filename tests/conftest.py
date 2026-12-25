"""Pytest configuration and fixtures for llmprogram tests."""

import socket
import tempfile
import threading
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.completion_usage import CompletionUsage

from llmprogram import analytics
from llmprogram.analytics import AnalyticsEngine
from llmprogram.LLMProgram import LLMProgram

_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_socketpair = socket.socketpair
_making_socketpair = threading.local()


def _is_network_socket(sock: socket.socket) -> bool:
    return sock.family in (socket.AF_INET, socket.AF_INET6)


def _guarded_connect(self: socket.socket, address: object) -> None:
    if _is_network_socket(self) and not getattr(_making_socketpair, "active", False):
        raise OSError(f"Network access is disabled in tests (tried {address!r})")
    _real_connect(self, address)


def _guarded_connect_ex(self: socket.socket, address: object) -> int:
    if _is_network_socket(self):
        raise OSError(f"Network access is disabled in tests (tried {address!r})")
    return _real_connect_ex(self, address)


def _allowed_socketpair(*args, **kwargs):
    """Make a socket pair although connections are blocked.

    On Windows a socket pair is two connected TCP sockets on localhost, and
    asyncio needs one for every event loop.
    """
    _making_socketpair.active = True
    try:
        return _real_socketpair(*args, **kwargs)
    finally:
        _making_socketpair.active = False


@pytest.fixture(autouse=True)
async def hermetic_environment(monkeypatch, tmp_path):
    """Keep every test offline and away from the real working directory.

    - A dummy OpenAI key, so clients can be constructed; any real request fails
      because outbound TCP connections are refused.
    - The working directory is a temporary directory, so default database files
      (analytics DuckDB, SQLite logs) never land in the repository.
    - The global analytics engine starts empty and is closed afterwards.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _guarded_connect_ex)
    monkeypatch.setattr(socket, "socketpair", _allowed_socketpair)
    monkeypatch.setattr(analytics, "_analytics_engine", None)
    yield
    engine = analytics._analytics_engine
    if isinstance(engine, AnalyticsEngine):
        await engine.close()
    analytics._analytics_engine = None


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def sample_program_config():
    """Sample program configuration for testing."""
    return {
        "name": "test_program",
        "description": "A test program for unit testing",
        "version": "1.0.0",
        "model": {
            "provider": "openai",
            "name": "gpt-3.5-turbo",
            "temperature": 0.7,
            "max_tokens": 100,
            "response_format": "json_object",
        },
        "system_prompt": "You are a helpful assistant that responds in JSON format.",
        "input_schema": {
            "type": "object",
            "required": ["text"],
            "properties": {"text": {"type": "string", "description": "Input text to process"}},
        },
        "output_schema": {
            "type": "object",
            "required": ["result"],
            "properties": {"result": {"type": "string", "description": "Processed result"}},
        },
        "template": "Process this text: {{text}}",
    }


@pytest.fixture
def sample_program_yaml(temp_dir, sample_program_config):
    """Create a sample program YAML file."""
    import yaml

    yaml_path = temp_dir / "test_program.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(sample_program_config, f)
    return yaml_path


@pytest.fixture
def mock_openai_response():
    """Mock OpenAI API response."""
    return ChatCompletion(
        id="test_id",
        choices=[
            Choice(
                finish_reason="stop",
                index=0,
                message=ChatCompletionMessage(
                    content='{"result": "processed text"}', role="assistant"
                ),
            )
        ],
        created=1234567890,
        model="gpt-3.5-turbo",
        object="chat.completion",
        usage=CompletionUsage(completion_tokens=10, prompt_tokens=20, total_tokens=30),
    )


@pytest.fixture
def mock_openai_client(mock_openai_response):
    """Mock OpenAI async client."""
    client = AsyncMock()
    client.chat.completions.create.return_value = mock_openai_response
    return client


@pytest.fixture
def mock_redis():
    """Mock Redis client."""
    redis_mock = AsyncMock()
    redis_mock.get.return_value = None
    redis_mock.set.return_value = None
    redis_mock.keys.return_value = []
    redis_mock.delete.return_value = None
    redis_mock.aclose.return_value = None
    return redis_mock


@pytest.fixture
def mock_analytics_engine():
    """Mock analytics engine."""
    engine = MagicMock(spec=AnalyticsEngine)
    engine.track_llm_call = AsyncMock()
    engine.track_program_usage = AsyncMock()
    engine.track_token_usage = AsyncMock()
    engine.get_llm_call_stats = AsyncMock(return_value=[])
    engine.get_program_usage_stats = AsyncMock(return_value=[])
    engine.get_token_usage_stats = AsyncMock(return_value=[])
    engine.close = AsyncMock()
    return engine


@pytest.fixture
def sample_inputs():
    """Sample inputs for testing."""
    return {"text": "Hello, world!"}


@pytest.fixture
def sample_outputs():
    """Sample outputs for testing."""
    return {"result": "processed text"}


@pytest.fixture
async def llm_program_with_mocks(sample_program_yaml, mock_openai_client, mock_redis):
    """Create an LLMProgram instance with mocked dependencies."""
    # Create program instance
    program = LLMProgram(
        str(sample_program_yaml), enable_cache=True, redis_url="redis://localhost:6379"
    )

    # Replace client and cache manager with mocks
    program.client = mock_openai_client
    if program.cache_manager:
        program.cache_manager._redis = mock_redis
        program.cache_manager._initialized = True

    yield program

    # Cleanup
    await program.__aexit__(None, None, None)
