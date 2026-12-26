import asyncio
import copy
import hashlib
import json
import logging
import os
import time
import uuid
from collections.abc import AsyncGenerator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import TracebackType
from typing import Any, cast

import aiosqlite
import yaml
from jinja2 import Template
from jsonschema import ValidationError as JsonSchemaValidationError
from jsonschema import validate
from openai import AsyncOpenAI
from openai.types.chat import (
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionMessageParam,
    ChatCompletionToolParam,
)
from openai.types.chat.completion_create_params import ResponseFormat
from openai.types.shared_params import FunctionDefinition
from redis.asyncio import Redis

from llmprogram.analytics import DEFAULT_ANALYTICS_DB_PATH, get_analytics_engine

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SQLiteLogger:
    """Manages logging of program executions to SQLite database."""

    def __init__(self, program_path: str, db_path: str | None = None):
        """Initialize SQLite logger for a specific program.

        Args:
            program_path: Path to the program YAML file
            db_path: Optional custom path for the database file. If not provided,
                    the database will be stored in the same directory as the program file.
        """
        self.program_path = program_path
        # Use custom db path if provided, otherwise use default location
        self.db_path = Path(db_path) if db_path else Path(program_path).with_suffix(".db")
        self._initialized = False
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self._shutdown_event = asyncio.Event()

    async def _ensure_initialized(self) -> None:
        """Ensure database is initialized with proper schema."""
        if not self._initialized:
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute("""
                    CREATE TABLE IF NOT EXISTS program_logs (
                        id TEXT PRIMARY KEY,
                        timestamp REAL,
                        function_input TEXT,
                        function_output TEXT,
                        llm_input TEXT,
                        llm_output TEXT,
                        function_version TEXT,
                        response_metadata TEXT,
                        execution_time REAL
                    )
                """)
                await db.commit()
            self._initialized = True
            # Start the background worker
            self._worker_task = asyncio.create_task(self._process_queue())

    async def _process_queue(self) -> None:
        """Process queued log entries in the background."""
        while not self._shutdown_event.is_set():
            try:
                # Use wait_for to periodically check shutdown event
                log_entry = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                try:
                    async with aiosqlite.connect(self.db_path) as db:
                        await db.execute(
                            """
                            INSERT INTO program_logs
                            (id, timestamp, function_input, function_output, llm_input,
                             llm_output, function_version, response_metadata, execution_time)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                            (
                                log_entry["id"],
                                log_entry["timestamp"],
                                json.dumps(log_entry["function_input"]),
                                json.dumps(log_entry["function_output"]),
                                log_entry["llm_input"],
                                log_entry["llm_output"],
                                log_entry["function_version"],
                                json.dumps(log_entry["response_metadata"]),
                                log_entry["execution_time"],
                            ),
                        )
                        await db.commit()
                except Exception as e:
                    logger.error(f"Failed to write to SQLite: {str(e)}")
                finally:
                    self._queue.task_done()
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Error in queue processing: {str(e)}")
                continue

    async def log_execution(
        self,
        function_input: dict[str, Any],
        function_output: dict[str, Any],
        llm_input: str,
        llm_output: str,
        function_version: str,
        response_metadata: dict[str, Any],
        execution_time: float,
    ) -> str:
        """Log a program execution asynchronously."""
        await self._ensure_initialized()
        log_id = str(uuid.uuid4())
        log_entry = {
            "id": log_id,
            "timestamp": time.time(),
            "function_input": function_input,
            "function_output": function_output,
            "llm_input": llm_input,
            "llm_output": llm_output,
            "function_version": function_version,
            "response_metadata": response_metadata,
            "execution_time": execution_time,
        }
        await self._queue.put(log_entry)
        return log_id

    async def close(self) -> None:
        """Close the logger and wait for pending operations."""
        if self._worker_task:
            # Let the worker drain the queue before signalling shutdown, so
            # queued entries are written and join() cannot wait forever.
            if not self._worker_task.done():
                await self._queue.join()
            self._shutdown_event.set()
            # Cancel the worker task
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass


class LLMProgramError(Exception):
    """Base exception for LLM program errors."""

    pass


class LLMValidationError(LLMProgramError):
    """Exception raised for validation errors."""

    pass


class RedisCacheManager:
    """Manages caching of LLM responses using Redis."""

    # Seconds to wait after a failed connection before trying again.
    retry_interval = 60.0

    def __init__(self, redis_url: str = "redis://localhost:6379", ttl: int = 3600):
        """Initialize Redis cache manager.

        Args:
            redis_url: Redis connection URL
            ttl: Time to live for cached items in seconds (default: 1 hour)
        """
        self.redis_url = redis_url
        self.ttl = ttl
        self._redis: Redis | None = None
        self._initialized = False
        self._retry_at = 0.0
        self._connect_lock = asyncio.Lock()

    async def _ensure_connection(self) -> None:
        """Ensure Redis connection is established.

        After a failed attempt, the cache stays off for ``retry_interval`` seconds.
        """
        # The lock makes calls that start together share one attempt.
        async with self._connect_lock:
            if self._initialized or time.monotonic() < self._retry_at:
                return
            try:
                self._redis = Redis.from_url(self.redis_url)
                # Test the connection
                await self._redis.ping()
                self._initialized = True
                logger.info("Redis connection established")
            except Exception as e:
                logger.warning(
                    f"Failed to connect to Redis: {str(e)}. Continuing without Redis cache."
                )
                self._redis = None
                self._retry_at = time.monotonic() + self.retry_interval

    def _generate_cache_key(
        self,
        prompt: str,
        model_config: dict[str, Any],
        program_identity: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str:
        """Generate a unique cache key based on the prompt, model config, and parameters."""
        cache_data = {
            "prompt": prompt,
            "program": program_identity or {},
            "model": {
                "name": model_config.get("name"),
                "temperature": model_config.get("temperature"),
                "max_tokens": model_config.get("max_tokens"),
                "response_format": model_config.get("response_format"),
            },
            "params": kwargs,
        }
        return (
            f"llm_cache:{hashlib.md5(json.dumps(cache_data, sort_keys=True).encode()).hexdigest()}"
        )

    async def get(self, key: str) -> dict[str, Any] | None:
        """Retrieve a cached response from Redis."""
        await self._ensure_connection()
        if not self._redis:
            return None

        try:
            cached_data = await self._redis.get(key)
            if cached_data:
                cached: dict[str, Any] = json.loads(cached_data)
                return cached
            return None
        except Exception as e:
            logger.warning(f"Failed to retrieve from Redis cache: {str(e)}")
            return None

    async def set(self, key: str, value: dict[str, Any]) -> None:
        """Store a response in Redis cache."""
        await self._ensure_connection()
        if not self._redis:
            return

        try:
            await self._redis.set(key, json.dumps(value), ex=self.ttl)
        except Exception as e:
            logger.warning(f"Failed to store in Redis cache: {str(e)}")

    async def clear(self, pattern: str = "llm_cache:*") -> None:
        """Clear cache entries matching the pattern."""
        await self._ensure_connection()
        if not self._redis:
            return

        try:
            keys = await self._redis.keys(pattern)
            if keys:
                await self._redis.delete(*keys)
                logger.info(f"Cleared {len(keys)} Redis cache entries")
        except Exception as e:
            logger.warning(f"Failed to clear Redis cache: {str(e)}")

    async def close(self) -> None:
        """Close Redis connection."""
        if self._redis:
            await self._redis.aclose()
            self._initialized = False
            logger.info("Redis connection closed")


class LLMProgram:
    def __init__(
        self,
        program_path: str,
        enable_cache: bool = True,
        redis_url: str = "redis://localhost:6379",
        cache_ttl: int = 3600,
        max_workers: int = 4,
        tools: list[dict[str, Any]] | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        analytics_db_path: str = DEFAULT_ANALYTICS_DB_PATH,
    ) -> None:
        """Initialize an LLM program from a YAML file.

        Args:
            program_path: Path to the program YAML file
            enable_cache: Whether to enable response caching
            redis_url: Redis connection URL for caching
            cache_ttl: Cache time-to-live in seconds
            max_workers: Maximum number of worker threads
            tools: Optional list of tools/functions available to the LLM
            api_key: OpenAI API key. Defaults to OPENAI_API_KEY env var.
            base_url: OpenAI base URL. Useful for custom endpoints like Ollama.
            analytics_db_path: Path to the DuckDB file that analytics are written to
        """
        self.program_path = program_path
        self.analytics_db_path = analytics_db_path
        self.config = self._load_config()
        self.client = AsyncOpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"), base_url=base_url)
        self.cache_manager = RedisCacheManager(redis_url, cache_ttl) if enable_cache else None
        self.metrics = {
            "total_calls": 0,
            "cache_hits": 0,
            "total_tokens": 0,
            "total_cost": 0.0,
            "avg_response_time": 0.0,
            "tool_calls": 0,
        }
        self.max_workers = max_workers
        self._local_cache: dict[str, dict[str, Any]] = {}
        self._local_cache_ttl = 300  # 5 minutes
        self._local_cache_timestamps: dict[str, float] = {}
        self._thread_pool = ThreadPoolExecutor(max_workers=max_workers)
        # Initialize SQLite logger with optional custom db path from config
        db_path = self.config.get("database", {}).get("path")
        self.logger = SQLiteLogger(program_path, db_path)
        self.version = self.config.get("version", "1.0.0")
        self.tools = tools or []
        self._cache_lock = asyncio.Lock()  # For thread-safe cache operations

    async def __aenter__(self) -> "LLMProgram":
        """Async context manager entry."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Async context manager exit."""
        if self.cache_manager:
            await self.cache_manager.close()
        # Close the OpenAI client's session
        await self.client.close()
        # Shutdown thread pool
        self._thread_pool.shutdown(wait=True)
        # Close SQLite logger
        await self.logger.close()

    def _load_config(self) -> dict[str, Any]:
        """Load the program configuration from YAML."""
        with open(self.program_path) as f:
            config = yaml.safe_load(f)
        if not isinstance(config, dict):
            raise LLMProgramError(f"{self.program_path}: configuration must be a mapping")
        for field in ("model", "system_prompt", "template", "input_schema", "output_schema"):
            if field not in config or config[field] is None:
                raise LLMProgramError(f'{self.program_path}: missing required field "{field}"')
        if not isinstance(config["model"], dict):
            raise LLMProgramError(f'{self.program_path}: field "model" must be a mapping')
        if not config["model"].get("name"):
            raise LLMProgramError(f'{self.program_path}: missing required field "model.name"')
        return config

    def _render_template(self, **kwargs: Any) -> str:
        """Render the template with the given variables."""
        template = Template(self.config["template"])
        rendered: str = template.render(**kwargs)
        return rendered

    def _validate_input(self, input_data: dict[str, Any]) -> None:
        """Validate input data against the input schema."""
        try:
            validate(instance=input_data, schema=self.config["input_schema"])
        except JsonSchemaValidationError as e:
            raise LLMValidationError(f"Input validation failed: {str(e)}") from e

    def _validate_output(self, output_data: dict[str, Any]) -> None:
        """Validate output data against the output schema."""
        try:
            validate(instance=output_data, schema=self.config["output_schema"])
        except JsonSchemaValidationError as e:
            raise LLMValidationError(f"Output validation failed: {str(e)}") from e

    def _update_metrics(self, response: Any, execution_time: float) -> None:
        """Update program metrics with the latest execution data."""
        self.metrics["total_calls"] += 1
        self.metrics["avg_response_time"] = (
            self.metrics["avg_response_time"] * (self.metrics["total_calls"] - 1) + execution_time
        ) / self.metrics["total_calls"]

        # Update token usage and cost if available
        if response.usage is not None:
            self.metrics["total_tokens"] += response.usage.total_tokens
            # Approximate cost calculation (adjust rates as needed)
            cost_per_1k_tokens = 0.002  # Example rate
            self.metrics["total_cost"] += (response.usage.total_tokens / 1000) * cost_per_1k_tokens

    def _generate_cache_key(self, user_prompt: str, **kwargs: Any) -> str | None:
        """Generate cache key if caching is enabled."""
        if not self.cache_manager:
            return None
        # Everything else that shapes the model's answer must be in the key,
        # or editing the program would keep serving the old cached response.
        program_identity = {
            "name": self.config.get("name"),
            "version": self.version,
            "system_prompt": self.config.get("system_prompt"),
            "output_schema": self.config.get("output_schema"),
            "tools": self._tool_params(),
        }
        return self.cache_manager._generate_cache_key(
            user_prompt, self.config["model"], program_identity, **kwargs
        )

    async def _clean_local_cache(self) -> None:
        """Clean expired entries from local cache."""
        if not self.cache_manager:
            return

        async with self._cache_lock:
            current_time = time.time()
            expired_keys = [
                k
                for k, t in self._local_cache_timestamps.items()
                if current_time - t > self._local_cache_ttl
            ]
            for k in expired_keys:
                self._local_cache.pop(k, None)
                self._local_cache_timestamps.pop(k, None)

            if expired_keys:
                logger.debug(f"Cleaned {len(expired_keys)} expired cache entries")

    async def _check_local_cache(
        self, cache_key: str | None, start_time: float, kwargs: dict[str, Any], user_prompt: str
    ) -> dict[str, Any] | None:
        """Check local cache and return result if found."""
        if not cache_key or not self.cache_manager:
            return None

        async with self._cache_lock:
            if cache_key in self._local_cache:
                if time.time() - self._local_cache_timestamps[cache_key] <= self._local_cache_ttl:
                    self.metrics["cache_hits"] += 1
                    logger.info(f"Local cache hit for program {self.program_path}")
                    # Return a copy so callers cannot mutate the cached
                    # entry, and drop any stale log_id from it.
                    result = copy.deepcopy(self._local_cache[cache_key])
                    result.pop("log_id", None)

                    # Log the cached execution
                    execution_time = time.time() - start_time
                    log_id = await self.logger.log_execution(
                        function_input=kwargs,
                        function_output=result,
                        llm_input=user_prompt,
                        llm_output=json.dumps(result),
                        function_version=self.version,
                        response_metadata={"cache_hit": True, "cache_source": "local"},
                        execution_time=execution_time,
                    )
                    result["log_id"] = log_id

                    # Track analytics for cache hit
                    await self._track_cache_hit_analytics(start_time, kwargs)
                    return result
                else:
                    # Remove expired entry
                    self._local_cache.pop(cache_key, None)
                    self._local_cache_timestamps.pop(cache_key, None)

        return None

    async def _check_redis_cache(
        self, cache_key: str | None, start_time: float, kwargs: dict[str, Any], user_prompt: str
    ) -> dict[str, Any] | None:
        """Check Redis cache and return result if found."""
        if not cache_key or not self.cache_manager:
            return None

        try:
            cached_response = await self.cache_manager.get(cache_key)
            if cached_response:
                self.metrics["cache_hits"] += 1
                logger.info(f"Redis cache hit for program {self.program_path}")

                # Work on a copy without any stale log_id, and keep a
                # separate copy in the local cache so caller mutations
                # cannot leak into either cache.
                cached_response = copy.deepcopy(cached_response)
                cached_response.pop("log_id", None)

                # Update local cache
                async with self._cache_lock:
                    self._local_cache[cache_key] = copy.deepcopy(cached_response)
                    self._local_cache_timestamps[cache_key] = time.time()

                # Log the cached execution
                execution_time = time.time() - start_time
                log_id = await self.logger.log_execution(
                    function_input=kwargs,
                    function_output=cached_response,
                    llm_input=user_prompt,
                    llm_output=json.dumps(cached_response),
                    function_version=self.version,
                    response_metadata={"cache_hit": True, "cache_source": "redis"},
                    execution_time=execution_time,
                )
                cached_response["log_id"] = log_id

                # Track analytics for cache hit
                await self._track_cache_hit_analytics(start_time, kwargs)
                return cached_response

        except Exception as e:
            logger.warning(f"Redis cache check failed, continuing without cache: {str(e)}")

        return None

    async def _track_cache_hit_analytics(self, start_time: float, kwargs: dict[str, Any]) -> None:
        """Track analytics for cache hits."""
        try:
            execution_time = time.time() - start_time
            analytics_engine = await get_analytics_engine(self.analytics_db_path)
            program_name = Path(self.program_path).stem
            await analytics_engine.track_llm_call(
                program_name=program_name,
                model_name=self.config["model"]["name"],
                execution_time_ms=int(execution_time * 1000),
                cache_hit=True,
                user_id="unknown",
            )
            await analytics_engine.track_program_usage(
                program_name=program_name,
                execution_time_ms=int(execution_time * 1000),
                success=True,
                user_id="unknown",
                input_params=kwargs,
            )
        except Exception as e:
            logger.error(f"Failed to track cache hit analytics: {str(e)}")

    async def _store_in_cache(self, cache_key: str | None, result: dict[str, Any]) -> None:
        """Store result in both Redis and local cache."""
        if not cache_key or not self.cache_manager:
            return

        # Cache a copy without log_id: the caller adds its own log_id to
        # the original dict after this returns, and that must not leak
        # into the cached entry.
        cached_result = copy.deepcopy(result)
        cached_result.pop("log_id", None)

        # Store in Redis (with error handling)
        try:
            await self.cache_manager.set(cache_key, copy.deepcopy(cached_result))
        except Exception as e:
            logger.warning(f"Failed to store in Redis cache: {str(e)}")

        # Store in local cache
        async with self._cache_lock:
            self._local_cache[cache_key] = cached_result
            self._local_cache_timestamps[cache_key] = time.time()

    async def batch_process(self, inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Process multiple inputs in parallel.

        If one input fails, its error is raised after the other calls have finished.
        """

        async def process_single(input_data: dict[str, Any]) -> dict[str, Any]:
            return await self.__call__(**input_data)

        # Clean local cache before processing
        await self._clean_local_cache()

        # Process inputs in parallel
        tasks = [process_single(input_data) for input_data in inputs]
        # By default, gather raises at once and leaves the other calls running,
        # even after the program is closed.
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return cast(list[dict[str, Any]], results)

    def _tool_params(self) -> list[ChatCompletionToolParam]:
        """Function schemas for the API; the local callback is not sent."""
        return [
            {
                "type": "function",
                "function": cast(
                    FunctionDefinition, {k: v for k, v in tool.items() if k != "function"}
                ),
            }
            for tool in self.tools
        ]

    def _response_format(self) -> ResponseFormat:
        return cast(ResponseFormat, {"type": self.config["model"]["response_format"]})

    def _model_options(self) -> dict[str, Any]:
        """Send configured model options without overriding provider defaults."""
        model = self.config["model"]
        options = {"model": model["name"]}
        for field in ("temperature", "max_tokens"):
            if field in model:
                options[field] = model[field]
        if model.get("response_format"):
            options["response_format"] = self._response_format()
        return options

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        """Execute the LLM program with the given inputs."""
        try:
            start_time = time.time()

            # Validate input against schema
            self._validate_input(kwargs)

            # Render the template
            user_prompt = self._render_template(**kwargs)

            # Generate cache key and clean local cache
            await self._clean_local_cache()
            cache_key = self._generate_cache_key(user_prompt, **kwargs)

            # Check local cache first
            cached_result = await self._check_local_cache(
                cache_key, start_time, kwargs, user_prompt
            )
            if cached_result is not None:
                return cached_result

            # Check Redis cache if enabled
            cached_result = await self._check_redis_cache(
                cache_key, start_time, kwargs, user_prompt
            )
            if cached_result is not None:
                return cached_result

            # Prepare messages and tools for API call
            messages: list[ChatCompletionMessageParam] = [
                {"role": "system", "content": self.config["system_prompt"]},
                {"role": "user", "content": user_prompt},
            ]
            options = self._model_options()
            first_options = dict(options)
            if self.tools:
                first_options["tools"] = self._tool_params()

            # Make the API call
            response = await self.client.chat.completions.create(messages=messages, **first_options)

            # Handle tool calls if present
            tool_calls = response.choices[0].message.tool_calls
            if tool_calls:
                self.metrics["tool_calls"] += len(tool_calls)
                call_params: list[ChatCompletionMessageFunctionToolCallParam] = []
                replies: list[ChatCompletionMessageParam] = []
                for tool_call in tool_calls:
                    # Every tool call needs a reply, so unknown tools and tool
                    # failures are reported back to the model as errors.
                    try:
                        if tool_call.type != "function":
                            raise ValueError(f"Unsupported tool call type {tool_call.type}")
                        call_params.append(
                            {
                                "id": tool_call.id,
                                "type": "function",
                                "function": {
                                    "name": tool_call.function.name,
                                    "arguments": tool_call.function.arguments,
                                },
                            }
                        )
                        tool_args = json.loads(tool_call.function.arguments)
                        tool_result = await self._execute_tool(tool_call.function.name, tool_args)
                        content = json.dumps(tool_result)
                    except Exception as e:
                        logger.error(f"Tool execution failed: {str(e)}")
                        content = json.dumps({"error": str(e)})
                    replies.append(
                        {"role": "tool", "tool_call_id": tool_call.id, "content": content}
                    )
                messages.append(
                    {
                        "role": "assistant",
                        "content": response.choices[0].message.content,
                        "tool_calls": call_params,
                    }
                )
                messages.extend(replies)

                # Get final response after tool calls
                response = await self.client.chat.completions.create(messages=messages, **options)

            # Parse and validate response
            result: dict[str, Any] = json.loads(response.choices[0].message.content or "")
            self._validate_output(result)

            # Add usage information to the result
            response_metadata = {}
            if response.usage is not None:
                response_metadata["usage"] = {
                    "completion_tokens": response.usage.completion_tokens,
                    "prompt_tokens": response.usage.prompt_tokens,
                    "total_tokens": response.usage.total_tokens,
                }

            # Update metrics
            execution_time = time.time() - start_time
            self._update_metrics(response, execution_time)

            # Track analytics
            analytics_engine = await get_analytics_engine(self.analytics_db_path)
            program_name = Path(self.program_path).stem

            # Track program usage
            await analytics_engine.track_program_usage(
                program_name=program_name,
                execution_time_ms=int(execution_time * 1000),
                success=True,
                user_id="unknown",  # This could be customized
                input_params=kwargs,
            )

            # Track LLM call and token usage if available
            if response.usage is not None:
                await analytics_engine.track_llm_call(
                    program_name=program_name,
                    model_name=self.config["model"]["name"],
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    total_tokens=response.usage.total_tokens,
                    execution_time_ms=int(execution_time * 1000),
                    cache_hit=False,  # This is a new call, not a cache hit
                    user_id="unknown",
                )

                # Calculate cost estimate (simplified)
                # GPT-4 pricing as of 2023: $0.03/1K prompt tokens, $0.06/1K completion tokens
                cost_estimate = (response.usage.prompt_tokens / 1000) * 0.03 + (
                    response.usage.completion_tokens / 1000
                ) * 0.06

                await analytics_engine.track_token_usage(
                    program_name=program_name,
                    model_name=self.config["model"]["name"],
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    total_tokens=response.usage.total_tokens,
                    user_id="unknown",
                    cost_estimate=cost_estimate,
                )

            # Cache the result if caching is enabled
            await self._store_in_cache(cache_key, result)

            # Log the execution
            log_id = await self.logger.log_execution(
                function_input=kwargs,
                function_output=result,
                llm_input=user_prompt,
                llm_output=json.dumps(result),
                function_version=self.version,
                response_metadata=response_metadata,
                execution_time=execution_time,
            )

            # Add log ID to the result
            result["log_id"] = log_id

            logger.info(
                f"Program {self.program_path} executed successfully in {execution_time:.2f}s"
            )
            return result

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response as JSON: {str(e)}")
            raise LLMProgramError(f"Failed to parse LLM response as JSON: {str(e)}") from e
        except Exception as e:
            logger.error(f"LLM program execution failed: {str(e)}")

            # Track analytics for failed execution
            try:
                execution_time = time.time() - start_time
                analytics_engine = await get_analytics_engine(self.analytics_db_path)
                program_name = Path(self.program_path).stem
                await analytics_engine.track_program_usage(
                    program_name=program_name,
                    execution_time_ms=int(execution_time * 1000),
                    success=False,
                    error_message=str(e),
                    user_id="unknown",
                    input_params=kwargs,
                )
            except Exception as analytics_error:
                logger.error(
                    f"Failed to track analytics for failed execution: {str(analytics_error)}"
                )

            # Keep our own error types (e.g. LLMValidationError) so callers can
            # tell validation failures apart from other errors.
            if isinstance(e, LLMProgramError):
                raise
            raise LLMProgramError(f"LLM program execution failed: {str(e)}") from e

    async def _execute_tool(self, tool_name: str, args: dict[str, Any]) -> Any:
        """Execute a tool function.

        Args:
            tool_name: Name of the tool to execute
            args: Arguments for the tool function

        Returns:
            Result of the tool execution
        """
        # Find the tool function
        tool = next((t for t in self.tools if t["name"] == tool_name), None)
        if not tool:
            raise ValueError(f"Tool {tool_name} not found")

        # Execute the tool function
        if "function" in tool:
            return await tool["function"](**args)
        else:
            raise ValueError(f"Tool {tool_name} has no function implementation")

    @staticmethod
    def _content_event(text: str) -> dict[str, Any]:
        """Keep the same JSON and plain-text events for both streams."""
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = {"content": text}
        return {"type": "content", "data": data}

    async def stream(self, **kwargs: Any) -> AsyncGenerator[dict[str, Any], None]:
        """Stream content, completed tool results or errors, and the final answer."""
        try:
            self._validate_input(kwargs)
            messages: list[ChatCompletionMessageParam] = [
                {"role": "system", "content": self.config["system_prompt"]},
                {"role": "user", "content": self._render_template(**kwargs)},
            ]
            options = self._model_options()

            first_options = dict(options)
            if self.tools:
                first_options["tools"] = self._tool_params()
            stream = await self.client.chat.completions.create(
                messages=messages, stream=True, **first_options
            )
            pending: dict[int, ChatCompletionMessageFunctionToolCallParam] = {}
            content: list[str] = []
            finished = False
            async for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                if delta.content:
                    if self.tools:
                        content.append(delta.content)
                    yield self._content_event(delta.content)
                for part in delta.tool_calls or []:
                    call = pending.setdefault(
                        part.index,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if part.id:
                        call["id"] = part.id
                    if part.function:
                        call["function"]["name"] += part.function.name or ""
                        call["function"]["arguments"] += part.function.arguments or ""
                if choice.finish_reason == "tool_calls":
                    finished = True

            # A truncated stream can still contain valid JSON. Don't run it.
            if not finished or not pending:
                return
            calls = [pending[index] for index in sorted(pending)]
            if any(not call["id"] or not call["function"]["name"] for call in calls):
                raise ValueError("Streamed tool call is missing an id or name")
            self.metrics["tool_calls"] += len(calls)
            messages = messages + [
                {"role": "assistant", "content": "".join(content) or None, "tool_calls": calls}
            ]
            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"]["arguments"])
                    result = await self._execute_tool(name, args)
                    reply = json.dumps(result)
                    yield {"type": "tool_result", "tool_name": name, "result": result}
                except Exception as exc:
                    logger.error("Tool execution failed: %s", exc)
                    reply = json.dumps({"error": str(exc)})
                    yield {"type": "tool_error", "tool_name": name, "error": str(exc)}
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": reply})

            final = await self.client.chat.completions.create(
                messages=messages, stream=True, **options
            )
            async for chunk in final:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield self._content_event(chunk.choices[0].delta.content)
        except Exception as exc:
            logger.error("Streaming execution failed: %s", exc)
            raise LLMProgramError(f"Streaming execution failed: {exc}") from exc

    def get_metrics(self) -> dict[str, Any]:
        """Get the current program metrics."""
        return self.metrics

    async def clear_cache(self, pattern: str = "llm_cache:*") -> None:
        """Clear cache entries matching the pattern."""
        # Clear Redis cache
        if self.cache_manager:
            try:
                await self.cache_manager.clear(pattern)
            except Exception as e:
                logger.warning(f"Failed to clear Redis cache: {str(e)}")

        # Clear local cache with lock
        async with self._cache_lock:
            self._local_cache.clear()
            self._local_cache_timestamps.clear()
            logger.info("Local cache cleared")

    def __del__(self) -> None:
        """Cleanup resources on object destruction."""
        try:
            # Cleanup thread pool
            if hasattr(self, "_thread_pool"):
                self._thread_pool.shutdown(wait=False)

            # Clear local cache
            if hasattr(self, "_local_cache"):
                self._local_cache.clear()
            if hasattr(self, "_local_cache_timestamps"):
                self._local_cache_timestamps.clear()

        except Exception:
            # Ignore errors during cleanup
            pass


async def load_program(program_name: str) -> LLMProgram:
    """Load an LLM program by name.

    Args:
        program_name: Name of the program file (without .yaml extension)

    Returns:
        An async context manager that yields an LLMProgram instance

    Example:
        async with await load_program("analyze_content") as program:
            result = await program(**kwargs)
    """
    program_path = Path(__file__).parent / f"{program_name}.yaml"
    if not program_path.exists():
        raise FileNotFoundError(f"Program {program_name} not found at {program_path}")
    return LLMProgram(str(program_path))
