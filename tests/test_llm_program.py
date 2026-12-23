"""Unit tests for LLMProgram core functionality."""

import importlib
import json
import subprocess
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llmprogram import LLMProgram
from llmprogram.LLMProgram import LLMProgramError, LLMValidationError

# The package re-exports the class under the module name, so patch via the module.
llmprogram_module = importlib.import_module("llmprogram.LLMProgram")


class TestLLMProgramInitialization:
    """Test LLMProgram initialization and configuration loading."""

    def test_load_config_success(self, sample_program_yaml, sample_program_config):
        """Test successful configuration loading."""
        program = LLMProgram(str(sample_program_yaml), enable_cache=False)
        assert program.config == sample_program_config
        assert program.version == "1.0.0"

    def test_load_config_file_not_found(self):
        """Test error when program file doesn't exist."""
        with pytest.raises(FileNotFoundError):
            LLMProgram("nonexistent.yaml", enable_cache=False)

    def test_initialization_with_custom_params(self, sample_program_yaml):
        """Test initialization with custom parameters."""
        program = LLMProgram(
            str(sample_program_yaml),
            enable_cache=True,
            redis_url="redis://custom:6380",
            cache_ttl=7200,
            max_workers=8,
            api_key="custom_key",
            base_url="https://custom.openai.com",
        )
        assert program.cache_manager is not None
        assert program.cache_manager.ttl == 7200
        assert program.max_workers == 8

    def test_initialization_without_cache(self, sample_program_yaml):
        """Test initialization with caching disabled."""
        program = LLMProgram(str(sample_program_yaml), enable_cache=False)
        assert program.cache_manager is None


class TestTemplateRendering:
    """Test Jinja2 template rendering functionality."""

    def test_render_template_basic(self, llm_program_with_mocks, sample_inputs):
        """Test basic template rendering."""
        program = llm_program_with_mocks
        result = program._render_template(**sample_inputs)
        assert result == "Process this text: Hello, world!"

    def test_render_template_missing_variable(self, llm_program_with_mocks):
        """Missing variables render as empty strings.

        Templates rely on this for optional inputs (``{% if field %}``); required
        inputs are enforced by the input schema before rendering.
        """
        program = llm_program_with_mocks
        assert program._render_template() == "Process this text: "


class TestValidation:
    """Test input and output validation."""

    def test_validate_input_success(self, llm_program_with_mocks, sample_inputs):
        """Test successful input validation."""
        program = llm_program_with_mocks
        # Should not raise an exception
        program._validate_input(sample_inputs)

    def test_validate_input_missing_required_field(self, llm_program_with_mocks):
        """Test input validation with missing required field."""
        program = llm_program_with_mocks
        with pytest.raises(LLMValidationError, match="Input validation failed"):
            program._validate_input({})

    def test_validate_input_wrong_type(self, llm_program_with_mocks):
        """Test input validation with wrong field type."""
        program = llm_program_with_mocks
        with pytest.raises(LLMValidationError, match="Input validation failed"):
            program._validate_input({"text": 123})

    def test_validate_output_success(self, llm_program_with_mocks, sample_outputs):
        """Test successful output validation."""
        program = llm_program_with_mocks
        # Should not raise an exception
        program._validate_output(sample_outputs)

    def test_validate_output_missing_required_field(self, llm_program_with_mocks):
        """Test output validation with missing required field."""
        program = llm_program_with_mocks
        with pytest.raises(LLMValidationError, match="Output validation failed"):
            program._validate_output({})


class TestCaching:
    """Test caching functionality."""

    def test_cache_key_changes_with_system_prompt(
        self, temp_dir, sample_program_config, sample_inputs
    ):
        """Programs differing only in system_prompt must not share a cache key."""
        import copy

        import yaml

        keys = []
        for index, system_prompt in enumerate(
            ["Answer briefly.", "Answer in detail, with examples."]
        ):
            config = copy.deepcopy(sample_program_config)
            config["system_prompt"] = system_prompt
            yaml_path = temp_dir / f"program_{index}.yaml"
            with open(yaml_path, "w") as f:
                yaml.dump(config, f)
            program = LLMProgram(str(yaml_path), enable_cache=True)
            keys.append(program._generate_cache_key("Process this text: Hi", **sample_inputs))
            # An identical program still produces the identical key.
            assert program._generate_cache_key("Process this text: Hi", **sample_inputs) == keys[-1]

        assert keys[0] != keys[1]

    async def test_local_cache_hit(self, llm_program_with_mocks, sample_inputs):
        """Test local cache hit functionality."""
        program = llm_program_with_mocks

        # First call should miss cache and call OpenAI
        result1 = await program(**sample_inputs)

        # Second call should hit local cache
        program.client.chat.completions.create.reset_mock()
        result2 = await program(**sample_inputs)

        # Should not call OpenAI API again
        program.client.chat.completions.create.assert_not_called()
        assert result1["result"] == result2["result"]
        assert program.metrics["cache_hits"] == 1

    async def test_redis_cache_hit(self, llm_program_with_mocks, sample_inputs):
        """Test Redis cache hit functionality."""
        program = llm_program_with_mocks

        # Mock Redis cache hit
        cached_response = {"result": "cached response"}
        program.cache_manager._redis.get.return_value = json.dumps(cached_response)

        result = await program(**sample_inputs)

        # Should return cached response
        assert result["result"] == "cached response"
        assert program.metrics["cache_hits"] == 1
        # Should not call OpenAI API
        program.client.chat.completions.create.assert_not_called()

    async def test_local_cache_hit_returns_fresh_log_id_and_copy(
        self, llm_program_with_mocks, sample_inputs
    ):
        """Cache hits get their own log_id and cannot mutate the cache."""
        program = llm_program_with_mocks

        result1 = await program(**sample_inputs)
        result2 = await program(**sample_inputs)

        # Each call is logged separately, so the ids must differ.
        assert result1["log_id"] != result2["log_id"]

        # Mutating a returned result must not change the cached entry.
        result2["result"] = "mutated by caller"
        result3 = await program(**sample_inputs)
        assert result3["result"] == "processed text"
        assert result3["log_id"] not in (result1["log_id"], result2["log_id"])
        assert program.metrics["cache_hits"] == 2

    async def test_redis_cache_hit_returns_fresh_log_id_and_copy(
        self, llm_program_with_mocks, sample_inputs
    ):
        """Redis hits also get a log_id and a caller-owned copy."""
        program = llm_program_with_mocks

        cached_response = {"result": "cached response"}
        program.cache_manager._redis.get.return_value = json.dumps(cached_response)

        result = await program(**sample_inputs)
        assert result["result"] == "cached response"
        assert result["log_id"]

        # The copy placed in the local cache must not see caller edits,
        # and the next (local) hit gets yet another log_id.
        result["result"] = "mutated by caller"
        result2 = await program(**sample_inputs)
        assert result2["result"] == "cached response"
        assert result2["log_id"] != result["log_id"]

    async def test_no_cache_when_disabled(
        self, sample_program_yaml, sample_inputs, mock_analytics_engine
    ):
        """Test that caching is disabled when cache_manager is None."""
        program = LLMProgram(str(sample_program_yaml), enable_cache=False)

        # Mock the client
        program.client = AsyncMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = '{"result": "test"}'
        mock_response.choices[0].message.tool_calls = None
        mock_response.usage = MagicMock()
        mock_response.usage.total_tokens = 30
        mock_response.usage.prompt_tokens = 20
        mock_response.usage.completion_tokens = 10
        program.client.chat.completions.create.return_value = mock_response

        # Mock analytics
        with patch.object(
            llmprogram_module,
            "get_analytics_engine",
            AsyncMock(return_value=mock_analytics_engine),
        ):
            result = await program(**sample_inputs)
        await program.__aexit__(None, None, None)

        # Should call OpenAI API directly
        program.client.chat.completions.create.assert_called_once()
        assert result["result"] == "test"


class TestProgramExecution:
    """Test main program execution functionality."""

    async def test_successful_execution(self, llm_program_with_mocks, sample_inputs):
        """Test successful program execution."""
        program = llm_program_with_mocks

        result = await program(**sample_inputs)

        assert "result" in result
        assert "log_id" in result
        assert result["result"] == "processed text"
        assert program.metrics["total_calls"] == 1

    async def test_execution_with_invalid_input(self, llm_program_with_mocks):
        """Test execution with invalid input."""
        program = llm_program_with_mocks

        with pytest.raises(LLMValidationError):
            await program()  # No required 'text' field

    async def test_execution_with_invalid_llm_response(self, llm_program_with_mocks, sample_inputs):
        """Test execution when LLM returns invalid JSON."""
        program = llm_program_with_mocks

        # Mock invalid JSON response
        program.client.chat.completions.create.return_value.choices[0].message.content = (
            "invalid json"
        )

        with pytest.raises(LLMProgramError, match="Failed to parse LLM response as JSON"):
            await program(**sample_inputs)

    async def test_execution_with_validation_error(self, llm_program_with_mocks, sample_inputs):
        """Test execution when LLM response fails output validation."""
        program = llm_program_with_mocks

        # Mock response that doesn't match output schema
        program.client.chat.completions.create.return_value.choices[0].message.content = (
            '{"wrong_field": "value"}'
        )

        with pytest.raises(LLMValidationError, match="Output validation failed"):
            await program(**sample_inputs)


class TestBatchProcessing:
    """Test batch processing functionality."""

    async def test_batch_process_success(self, llm_program_with_mocks):
        """Test successful batch processing."""
        program = llm_program_with_mocks

        inputs = [{"text": "First input"}, {"text": "Second input"}, {"text": "Third input"}]

        results = await program.batch_process(inputs)

        assert len(results) == 3
        for result in results:
            assert "result" in result
            assert "log_id" in result

    async def test_batch_process_with_failure(self, llm_program_with_mocks):
        """Test batch processing with some failures."""
        program = llm_program_with_mocks

        inputs = [
            {"text": "Valid input"},
            {"invalid": "Invalid input"},  # Missing required 'text' field
        ]

        # Should handle individual failures gracefully
        with pytest.raises(LLMValidationError):
            await program.batch_process(inputs)


class TestMetrics:
    """Test metrics tracking functionality."""

    async def test_metrics_update(self, llm_program_with_mocks, sample_inputs):
        """Test that metrics are properly updated."""
        program = llm_program_with_mocks

        initial_calls = program.metrics["total_calls"]

        await program(**sample_inputs)

        assert program.metrics["total_calls"] == initial_calls + 1
        assert program.metrics["total_tokens"] == 30  # From mock response
        assert program.metrics["avg_response_time"] > 0

    def test_get_metrics(self, llm_program_with_mocks):
        """Test getting current metrics."""
        program = llm_program_with_mocks

        metrics = program.get_metrics()

        assert isinstance(metrics, dict)
        assert "total_calls" in metrics
        assert "cache_hits" in metrics
        assert "total_tokens" in metrics


class TestAsyncContextManager:
    """Test async context manager functionality."""

    async def test_context_manager_usage(self, sample_program_yaml):
        """Test using LLMProgram as async context manager."""
        async with LLMProgram(str(sample_program_yaml), enable_cache=False) as program:
            assert isinstance(program, LLMProgram)

    async def test_context_manager_cleanup(self, sample_program_yaml):
        """Test that resources are cleaned up properly."""
        program = LLMProgram(str(sample_program_yaml), enable_cache=False)

        async with program:
            pass

        # Program should be cleaned up after context exit
        # This is mainly to ensure no exceptions are raised
        assert True


class TestCacheClearance:
    """Test cache clearing functionality."""

    async def test_clear_cache(self, llm_program_with_mocks):
        """Test cache clearing functionality."""
        program = llm_program_with_mocks

        # Add some items to local cache
        program._local_cache["test_key"] = {"test": "value"}
        program._local_cache_timestamps["test_key"] = 1234567890

        await program.clear_cache()

        assert len(program._local_cache) == 0
        assert len(program._local_cache_timestamps) == 0
        # Should also call Redis clear
        program.cache_manager._redis.keys.assert_called()


class TestToolCalls:
    """Non-streaming tool calls run the local callback and ask the model again."""

    async def test_tool_call_round_trip(self, llm_program_with_mocks, sample_inputs):
        from types import SimpleNamespace

        program = llm_program_with_mocks
        lookup = AsyncMock(return_value={"value": 7})
        failing = AsyncMock(side_effect=RuntimeError("tool broke"))
        program.tools = [
            {"name": "lookup", "parameters": {"type": "object"}, "function": lookup},
            {"name": "failing", "function": failing},
        ]
        tool_message = SimpleNamespace(
            content=None,
            tool_calls=[
                SimpleNamespace(
                    id="call-1",
                    type="function",
                    function=SimpleNamespace(name="lookup", arguments='{"key": "x"}'),
                ),
                SimpleNamespace(
                    id="call-2",
                    type="function",
                    function=SimpleNamespace(name="failing", arguments="{}"),
                ),
                SimpleNamespace(
                    id="call-3",
                    type="function",
                    function=SimpleNamespace(name="unknown", arguments="{}"),
                ),
            ],
        )
        first = SimpleNamespace(
            choices=[SimpleNamespace(message=tool_message)],
            usage=SimpleNamespace(total_tokens=5, prompt_tokens=3, completion_tokens=2),
        )
        create = program.client.chat.completions.create
        final = create.return_value
        create.side_effect = [first, final]

        result = await program(**sample_inputs)

        assert result["result"] == "processed text"
        lookup.assert_awaited_once_with(key="x")
        assert program.metrics["tool_calls"] == 3
        first_call, second_call = create.await_args_list
        # The callable must not be sent to the API.
        assert first_call.kwargs["tools"] == [
            {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "failing"}},
        ]
        sent = second_call.kwargs["messages"]
        assert sent[2] == {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"call-{i}",
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                }
                for i, name, args in [
                    (1, "lookup", '{"key": "x"}'),
                    (2, "failing", "{}"),
                    (3, "unknown", "{}"),
                ]
            ],
        }
        tool_replies = sent[3:]
        assert tool_replies == [
            {"role": "tool", "tool_call_id": "call-1", "content": json.dumps({"value": 7})},
            {
                "role": "tool",
                "tool_call_id": "call-2",
                "content": json.dumps({"error": "tool broke"}),
            },
            {
                "role": "tool",
                "tool_call_id": "call-3",
                "content": json.dumps({"error": "Tool unknown not found"}),
            },
        ]


def test_import_does_not_configure_root_logger():
    """Importing llmprogram must not install handlers on the root logger."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import logging, llmprogram; print(len(logging.getLogger().handlers))",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "0"
