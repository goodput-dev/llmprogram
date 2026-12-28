"""Unit tests for LLMProgram core functionality."""

import asyncio
import importlib
import json
import subprocess
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.completion_usage import CompletionUsage

from llmprogram import LLMProgram
from llmprogram.LLMProgram import (
    LLMInputValidationError,
    LLMProgramError,
    LLMValidationError,
    RedisCacheManager,
)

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

    @pytest.mark.parametrize("omit_options", [False, True])
    async def test_tool_call_round_trip(self, llm_program_with_mocks, sample_inputs, omit_options):
        from types import SimpleNamespace

        program = llm_program_with_mocks
        if omit_options:
            for field in ("temperature", "max_tokens", "response_format"):
                del program.config["model"][field]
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
        for call in (first_call, second_call):
            for field in ("temperature", "max_tokens", "response_format"):
                assert (field in call.kwargs) is not omit_options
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


class TestRedisUnavailable:
    """Without a reachable Redis, the connection is not tried on every call."""

    @pytest.fixture
    def unreachable_redis(self):
        redis = AsyncMock()
        redis.ping.side_effect = ConnectionError("connection refused")
        with patch.object(llmprogram_module.Redis, "from_url", return_value=redis):
            yield redis

    async def test_failed_connection_is_tried_and_warned_once(self, unreachable_redis, caplog):
        cache = RedisCacheManager()

        for _ in range(3):
            assert await cache.get("key") is None
            await cache.set("key", {"result": "x"})

        assert unreachable_redis.ping.await_count == 1
        warnings = [r for r in caplog.records if "Failed to connect to Redis" in r.message]
        assert len(warnings) == 1

    async def test_concurrent_calls_share_one_attempt(self, unreachable_redis):
        async def refuse():
            await asyncio.sleep(0)
            raise ConnectionError("connection refused")

        unreachable_redis.ping.side_effect = refuse
        cache = RedisCacheManager()

        await asyncio.gather(*(cache.get("key") for _ in range(5)))

        assert unreachable_redis.ping.await_count == 1

    async def test_connection_is_tried_again_after_the_interval(self, unreachable_redis):
        cache = RedisCacheManager()
        with patch.object(llmprogram_module.time, "monotonic", return_value=1000.0) as clock:
            await cache.get("key")
            clock.return_value += cache.retry_interval - 1
            await cache.get("key")
            assert unreachable_redis.ping.await_count == 1

            clock.return_value += 1
            unreachable_redis.ping.side_effect = None
            unreachable_redis.get.return_value = '{"result": "cached"}'
            assert await cache.get("key") == {"result": "cached"}


class TestMissingUsage:
    """Some OpenAI-compatible servers return ``usage: null``."""

    async def test_call_without_usage_returns_the_result(
        self, llm_program_with_mocks, mock_openai_response, mock_analytics_engine, sample_inputs
    ):
        program = llm_program_with_mocks
        mock_openai_response.usage = None

        with patch.object(
            llmprogram_module, "get_analytics_engine", AsyncMock(return_value=mock_analytics_engine)
        ):
            result = await program(**sample_inputs)

        assert result["result"] == "processed text"
        assert program.get_metrics()["total_calls"] == 1
        assert program.get_metrics()["total_tokens"] == 0
        mock_analytics_engine.track_program_usage.assert_awaited_once()
        assert mock_analytics_engine.track_program_usage.await_args.kwargs["success"] is True
        mock_analytics_engine.track_llm_call.assert_not_awaited()
        mock_analytics_engine.track_token_usage.assert_not_awaited()


class TestBatchFailure:
    """When one input fails, no other call of the batch is left running."""

    async def test_failure_is_raised_after_the_other_calls_finish(
        self, llm_program_with_mocks, mock_openai_response, sample_inputs
    ):
        program = llm_program_with_mocks

        async def create(**kwargs):
            if "bad" in kwargs["messages"][1]["content"]:
                raise RuntimeError("rate limited")
            await asyncio.sleep(0.05)
            return mock_openai_response

        program.client.chat.completions.create.side_effect = create

        with pytest.raises(LLMProgramError, match="rate limited"):
            await program.batch_process([{"text": "bad"}, sample_inputs])

        # The answer of the other call was received and cached.
        assert program.get_metrics()["total_calls"] == 1
        assert len(program._local_cache) == 1


class TestValidationErrorTypes:
    """Callers can tell a bad input from a bad answer of the model."""

    async def test_input_and_output_failures_differ(
        self, llm_program_with_mocks, mock_openai_response, sample_inputs
    ):
        program = llm_program_with_mocks

        with pytest.raises(LLMInputValidationError, match="Input validation failed"):
            await program(text=5)

        mock_openai_response.choices[0].message.content = '{"wrong": "field"}'
        with pytest.raises(LLMValidationError, match="Output validation failed") as error:
            await program(**sample_inputs)
        assert not isinstance(error.value, LLMInputValidationError)


class TestBatchConcurrency:
    """``max_workers`` limits the calls in flight in ``batch_process``."""

    async def test_batch_process_respects_max_workers(self, sample_program_yaml):
        program = LLMProgram(str(sample_program_yaml), enable_cache=False, max_workers=2)
        in_flight = 0
        peak = 0

        async def create(**kwargs):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            number = int(kwargs["messages"][1]["content"].split()[-1])
            # Later inputs answer sooner, so the order is not the order of completion.
            await asyncio.sleep(0.01 * (6 - number))
            in_flight -= 1
            return ChatCompletion(
                id="test_id",
                choices=[
                    Choice(
                        finish_reason="stop",
                        index=0,
                        message=ChatCompletionMessage(
                            content=json.dumps({"result": f"answer {number}"}), role="assistant"
                        ),
                    )
                ],
                created=1234567890,
                model="gpt-3.5-turbo",
                object="chat.completion",
                usage=CompletionUsage(completion_tokens=1, prompt_tokens=1, total_tokens=2),
            )

        program.client = AsyncMock()
        program.client.chat.completions.create.side_effect = create

        async with program:
            results = await program.batch_process([{"text": str(i)} for i in range(6)])

        assert peak == 2
        assert [r["result"] for r in results] == [f"answer {i}" for i in range(6)]

    def test_max_workers_must_be_positive(self, sample_program_yaml):
        """No call could ever start with fewer than one."""
        with pytest.raises(ValueError, match="max_workers"):
            LLMProgram(str(sample_program_yaml), enable_cache=False, max_workers=0)
