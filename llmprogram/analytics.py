"""Analytics module for tracking LLM program usage with DuckDB."""

import asyncio
import json
import logging
import os
import time
from datetime import datetime
from typing import Any

# Try to import duckdb, but make it optional
try:
    import duckdb

    DUCKDB_AVAILABLE = True
except ImportError:  # pragma: no cover - duckdb is a declared dependency
    duckdb = None  # type: ignore[assignment]
    DUCKDB_AVAILABLE = False

logger = logging.getLogger(__name__)

DEFAULT_ANALYTICS_DB_PATH = "llmprogram_analytics.duckdb"


class AnalyticsEngine:
    """Event-driven analytics engine using DuckDB."""

    def __init__(self, db_path: str = DEFAULT_ANALYTICS_DB_PATH) -> None:
        """Initialize the analytics engine.

        Args:
            db_path: Path to the DuckDB database file
        """
        self.db_path = db_path
        self._initialized = False
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self._shutdown_event = asyncio.Event()
        self._available = DUCKDB_AVAILABLE
        if not self._available:
            logger.warning("DuckDB not available. Analytics will not be recorded.")
            return
        self._ensure_initialized()

    def _ensure_initialized(self) -> bool:
        """Ensure the database and tables are initialized.

        Returns:
            Whether analytics are available.
        """
        if not self._available or self._initialized:
            return self._available

        try:
            # Create connection and initialize schema
            conn = duckdb.connect(self.db_path)

            # Create tables for analytics
            conn.execute("""
                CREATE TABLE IF NOT EXISTS llm_calls (
                    id VARCHAR PRIMARY KEY,
                    timestamp TIMESTAMP,
                    program_name VARCHAR,
                    model_name VARCHAR,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    total_tokens INTEGER,
                    execution_time_ms INTEGER,
                    cache_hit BOOLEAN,
                    user_id VARCHAR,
                    metadata JSON
                )
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS program_usage (
                    id VARCHAR PRIMARY KEY,
                    timestamp TIMESTAMP,
                    program_name VARCHAR,
                    user_id VARCHAR,
                    execution_time_ms INTEGER,
                    success BOOLEAN,
                    error_message VARCHAR,
                    input_params JSON
                )
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS token_usage (
                    id VARCHAR PRIMARY KEY,
                    timestamp TIMESTAMP,
                    program_name VARCHAR,
                    model_name VARCHAR,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    total_tokens INTEGER,
                    user_id VARCHAR,
                    cost_estimate FLOAT
                )
            """)

            conn.close()
            self._initialized = True
        except Exception as e:
            logger.error(f"Failed to initialize analytics engine: {str(e)}")
            self._available = False
        return self._available

    def _ensure_worker(self) -> None:
        """Start the background worker on the running event loop if needed.

        The worker is started lazily from the async tracking methods, so an
        engine can be constructed outside a running event loop.
        """
        if self._worker_task is None or self._worker_task.done():
            self._shutdown_event.clear()
            self._worker_task = asyncio.create_task(self._process_queue())

    async def _process_queue(self) -> None:
        """Process queued analytics events in the background."""
        if not self._available:
            return

        while not self._shutdown_event.is_set():
            try:
                # Use wait_for to periodically check shutdown event
                event = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                try:
                    self._process_event(event)
                except Exception as e:
                    logger.error(f"Failed to process analytics event: {str(e)}")
                finally:
                    self._queue.task_done()
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Error in analytics queue processing: {str(e)}")
                continue

    def _process_event(self, event: dict[str, Any]) -> None:
        """Process a single analytics event."""
        if not self._available:
            return

        event_type = event.get("type")
        conn = duckdb.connect(self.db_path)

        try:
            if event_type == "llm_call":
                conn.execute(
                    """
                    INSERT INTO llm_calls VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        event["id"],
                        event["timestamp"],
                        event["program_name"],
                        event["model_name"],
                        event.get("prompt_tokens", 0),
                        event.get("completion_tokens", 0),
                        event.get("total_tokens", 0),
                        event.get("execution_time_ms", 0),
                        event.get("cache_hit", False),
                        event.get("user_id", "unknown"),
                        json.dumps(event.get("metadata", {})),
                    ),
                )
            elif event_type == "program_usage":
                conn.execute(
                    """
                    INSERT INTO program_usage VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        event["id"],
                        event["timestamp"],
                        event["program_name"],
                        event.get("user_id", "unknown"),
                        event.get("execution_time_ms", 0),
                        event.get("success", True),
                        event.get("error_message", None),
                        json.dumps(event.get("input_params", {})),
                    ),
                )
            elif event_type == "token_usage":
                conn.execute(
                    """
                    INSERT INTO token_usage VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        event["id"],
                        event["timestamp"],
                        event["program_name"],
                        event["model_name"],
                        event.get("prompt_tokens", 0),
                        event.get("completion_tokens", 0),
                        event.get("total_tokens", 0),
                        event.get("user_id", "unknown"),
                        event.get("cost_estimate", 0.0),
                    ),
                )

            conn.commit()
        finally:
            conn.close()

    async def track_llm_call(
        self,
        program_name: str,
        model_name: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        execution_time_ms: int = 0,
        cache_hit: bool = False,
        user_id: str = "unknown",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Track an LLM call event."""
        if not self._ensure_initialized():
            return
        self._ensure_worker()
        event = {
            "type": "llm_call",
            "id": f"llm_{int(time.time() * 1000000)}",
            "timestamp": datetime.now().isoformat(),
            "program_name": program_name,
            "model_name": model_name,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "execution_time_ms": execution_time_ms,
            "cache_hit": cache_hit,
            "user_id": user_id,
            "metadata": metadata or {},
        }
        await self._queue.put(event)

    async def track_program_usage(
        self,
        program_name: str,
        execution_time_ms: int = 0,
        success: bool = True,
        error_message: str | None = None,
        user_id: str = "unknown",
        input_params: dict[str, Any] | None = None,
    ) -> None:
        """Track a program usage event."""
        if not self._ensure_initialized():
            return
        self._ensure_worker()
        event = {
            "type": "program_usage",
            "id": f"prog_{int(time.time() * 1000000)}",
            "timestamp": datetime.now().isoformat(),
            "program_name": program_name,
            "execution_time_ms": execution_time_ms,
            "success": success,
            "error_message": error_message,
            "user_id": user_id,
            "input_params": input_params or {},
        }
        await self._queue.put(event)

    async def track_token_usage(
        self,
        program_name: str,
        model_name: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        user_id: str = "unknown",
        cost_estimate: float = 0.0,
    ) -> None:
        """Track token usage event."""
        if not self._ensure_initialized():
            return
        self._ensure_worker()
        event = {
            "type": "token_usage",
            "id": f"tok_{int(time.time() * 1000000)}",
            "timestamp": datetime.now().isoformat(),
            "program_name": program_name,
            "model_name": model_name,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "user_id": user_id,
            "cost_estimate": cost_estimate,
        }
        await self._queue.put(event)

    async def get_llm_call_stats(
        self,
        program_name: str | None = None,
        model_name: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Get LLM call statistics."""
        if not self._available:
            return []

        conn = duckdb.connect(self.db_path)
        try:
            query = """
                SELECT
                    program_name,
                    model_name,
                    COUNT(*) as call_count,
                    SUM(prompt_tokens) as total_prompt_tokens,
                    SUM(completion_tokens) as total_completion_tokens,
                    SUM(total_tokens) as total_tokens,
                    AVG(execution_time_ms) as avg_execution_time_ms,
                    SUM(CASE WHEN cache_hit THEN 1 ELSE 0 END) as cache_hits,
                    COUNT(DISTINCT user_id) as unique_users
                FROM llm_calls
                WHERE 1=1
            """

            params: list[str] = []
            if program_name:
                query += " AND program_name = ?"
                params.append(program_name)
            if model_name:
                query += " AND model_name = ?"
                params.append(model_name)
            if start_date:
                query += " AND timestamp >= ?"
                params.append(start_date)
            if end_date:
                query += " AND timestamp <= ?"
                params.append(end_date)

            query += " GROUP BY program_name, model_name"

            result = conn.execute(query, params).fetchall()

            # Convert to list of dicts
            columns = [
                "program_name",
                "model_name",
                "call_count",
                "total_prompt_tokens",
                "total_completion_tokens",
                "total_tokens",
                "avg_execution_time_ms",
                "cache_hits",
                "unique_users",
            ]
            return [dict(zip(columns, row, strict=True)) for row in result]
        finally:
            conn.close()

    async def get_program_usage_stats(
        self,
        program_name: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Get program usage statistics."""
        if not self._available:
            return []

        conn = duckdb.connect(self.db_path)
        try:
            query = """
                SELECT
                    program_name,
                    COUNT(*) as usage_count,
                    COUNT(CASE WHEN success THEN 1 END) as successful_calls,
                    COUNT(CASE WHEN NOT success THEN 1 END) as failed_calls,
                    AVG(execution_time_ms) as avg_execution_time_ms,
                    COUNT(DISTINCT user_id) as unique_users
                FROM program_usage
                WHERE 1=1
            """

            params: list[str] = []
            if program_name:
                query += " AND program_name = ?"
                params.append(program_name)
            if start_date:
                query += " AND timestamp >= ?"
                params.append(start_date)
            if end_date:
                query += " AND timestamp <= ?"
                params.append(end_date)

            query += " GROUP BY program_name"

            result = conn.execute(query, params).fetchall()

            # Convert to list of dicts
            columns = [
                "program_name",
                "usage_count",
                "successful_calls",
                "failed_calls",
                "avg_execution_time_ms",
                "unique_users",
            ]
            return [dict(zip(columns, row, strict=True)) for row in result]
        finally:
            conn.close()

    async def get_token_usage_stats(
        self,
        program_name: str | None = None,
        model_name: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Get token usage statistics."""
        if not self._available:
            return []

        conn = duckdb.connect(self.db_path)
        try:
            query = """
                SELECT
                    program_name,
                    model_name,
                    SUM(prompt_tokens) as total_prompt_tokens,
                    SUM(completion_tokens) as total_completion_tokens,
                    SUM(total_tokens) as total_tokens,
                    SUM(cost_estimate) as total_cost_estimate,
                    COUNT(DISTINCT user_id) as unique_users
                FROM token_usage
                WHERE 1=1
            """

            params: list[str] = []
            if program_name:
                query += " AND program_name = ?"
                params.append(program_name)
            if model_name:
                query += " AND model_name = ?"
                params.append(model_name)
            if start_date:
                query += " AND timestamp >= ?"
                params.append(start_date)
            if end_date:
                query += " AND timestamp <= ?"
                params.append(end_date)

            query += " GROUP BY program_name, model_name"

            result = conn.execute(query, params).fetchall()

            # Convert to list of dicts
            columns = [
                "program_name",
                "model_name",
                "total_prompt_tokens",
                "total_completion_tokens",
                "total_tokens",
                "total_cost_estimate",
                "unique_users",
            ]
            return [dict(zip(columns, row, strict=True)) for row in result]
        finally:
            conn.close()

    async def close(self) -> None:
        """Close the analytics engine and wait for pending operations."""
        if not self._available or not self._worker_task:
            return

        # Let the worker drain the queue before signalling shutdown; setting
        # the event first lets the worker exit with events still queued, and
        # join() would then wait forever.
        if not self._worker_task.done():
            await self._queue.join()
        self._shutdown_event.set()
        # Cancel the worker task
        self._worker_task.cancel()
        try:
            await self._worker_task
        except asyncio.CancelledError:
            pass


# Shared analytics engines, one per database file
_analytics_engines: dict[str, AnalyticsEngine] = {}


async def get_analytics_engine(db_path: str = DEFAULT_ANALYTICS_DB_PATH) -> AnalyticsEngine:
    """Get the shared analytics engine for a database file."""
    key = os.path.abspath(db_path)
    if key not in _analytics_engines:
        _analytics_engines[key] = AnalyticsEngine(db_path)
    return _analytics_engines[key]


async def close_analytics_engine() -> None:
    """Close all shared analytics engines."""
    while _analytics_engines:
        _, engine = _analytics_engines.popitem()
        await engine.close()
