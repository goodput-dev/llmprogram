"""Tests for analytics functionality."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llmprogram.analytics import AnalyticsEngine, close_analytics_engine, get_analytics_engine


def assert_inserted(engine, table, program_name):
    """Check the mocked DuckDB connection received an INSERT for the table."""
    inserts = [
        call.args
        for call in engine._mock_conn.execute.call_args_list
        if f"INSERT INTO {table}" in call.args[0]
    ]
    assert len(inserts) == 1
    assert program_name in inserts[0][1]


@pytest.fixture
def temp_db_path(tmp_path):
    """Path for a DuckDB database that does not exist yet."""
    return str(tmp_path / "analytics.duckdb")


class TestAnalyticsEngine:
    """Test AnalyticsEngine functionality."""

    @pytest.fixture
    async def analytics_engine_with_mock(self, temp_db_path):
        """Create analytics engine with mocked DuckDB."""
        with patch("llmprogram.analytics.DUCKDB_AVAILABLE", True):
            with patch("llmprogram.analytics.duckdb") as mock_duckdb:
                mock_conn = MagicMock()
                mock_duckdb.connect.return_value = mock_conn

                engine = AnalyticsEngine(temp_db_path)
                engine._mock_conn = mock_conn  # Store for assertions
                yield engine

                await engine.close()

    def test_init_duckdb_not_available(self, temp_db_path):
        """Test initialization when DuckDB is not available."""
        with patch("llmprogram.analytics.DUCKDB_AVAILABLE", False):
            engine = AnalyticsEngine(temp_db_path)
            assert not engine._available

    def test_init_duckdb_available(self, analytics_engine_with_mock):
        """Test successful initialization when DuckDB is available."""
        engine = analytics_engine_with_mock
        assert engine._available
        assert engine._initialized

    def test_init_database_error(self, temp_db_path):
        """Test initialization with database error."""
        with patch("llmprogram.analytics.DUCKDB_AVAILABLE", True):
            with patch("llmprogram.analytics.duckdb.connect", side_effect=Exception("DB Error")):
                engine = AnalyticsEngine(temp_db_path)
                assert not engine._available

    @pytest.mark.asyncio
    async def test_track_llm_call(self, analytics_engine_with_mock):
        """Test tracking LLM call events."""
        engine = analytics_engine_with_mock

        await engine.track_llm_call(
            program_name="test_program",
            model_name="gpt-3.5-turbo",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            execution_time_ms=1500,
            cache_hit=False,
            user_id="test_user",
        )

        # Wait for queue processing
        await asyncio.sleep(0.1)

        # The worker drained the queue and wrote the row.
        assert engine._queue.empty()
        assert_inserted(engine, "llm_calls", "test_program")

    @pytest.mark.asyncio
    async def test_track_program_usage(self, analytics_engine_with_mock):
        """Test tracking program usage events."""
        engine = analytics_engine_with_mock

        await engine.track_program_usage(
            program_name="test_program",
            execution_time_ms=1500,
            success=True,
            user_id="test_user",
            input_params={"text": "hello"},
        )

        # Wait for queue processing
        await asyncio.sleep(0.1)

        assert engine._queue.empty()
        assert_inserted(engine, "program_usage", "test_program")

    @pytest.mark.asyncio
    async def test_track_token_usage(self, analytics_engine_with_mock):
        """Test tracking token usage events."""
        engine = analytics_engine_with_mock

        await engine.track_token_usage(
            program_name="test_program",
            model_name="gpt-3.5-turbo",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            user_id="test_user",
            cost_estimate=0.001,
        )

        # Wait for queue processing
        await asyncio.sleep(0.1)

        assert engine._queue.empty()
        assert_inserted(engine, "token_usage", "test_program")

    def test_process_event_llm_call(self, analytics_engine_with_mock):
        """Test processing LLM call events."""
        engine = analytics_engine_with_mock

        event = {
            "type": "llm_call",
            "id": "test_id",
            "timestamp": "2023-01-01T00:00:00",
            "program_name": "test_program",
            "model_name": "gpt-3.5-turbo",
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "execution_time_ms": 1500,
            "cache_hit": False,
            "user_id": "test_user",
            "metadata": {},
        }

        engine._process_event(event)

        # Verify SQL execution
        engine._mock_conn.execute.assert_called()
        engine._mock_conn.commit.assert_called()

    def test_process_event_program_usage(self, analytics_engine_with_mock):
        """Test processing program usage events."""
        engine = analytics_engine_with_mock

        event = {
            "type": "program_usage",
            "id": "test_id",
            "timestamp": "2023-01-01T00:00:00",
            "program_name": "test_program",
            "execution_time_ms": 1500,
            "success": True,
            "error_message": None,
            "user_id": "test_user",
            "input_params": {"text": "hello"},
        }

        engine._process_event(event)

        # Verify SQL execution
        engine._mock_conn.execute.assert_called()
        engine._mock_conn.commit.assert_called()

    def test_process_event_token_usage(self, analytics_engine_with_mock):
        """Test processing token usage events."""
        engine = analytics_engine_with_mock

        event = {
            "type": "token_usage",
            "id": "test_id",
            "timestamp": "2023-01-01T00:00:00",
            "program_name": "test_program",
            "model_name": "gpt-3.5-turbo",
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "user_id": "test_user",
            "cost_estimate": 0.001,
        }

        engine._process_event(event)

        # Verify SQL execution
        engine._mock_conn.execute.assert_called()
        engine._mock_conn.commit.assert_called()

    @pytest.mark.asyncio
    async def test_get_llm_call_stats(self, analytics_engine_with_mock):
        """Test getting LLM call statistics."""
        engine = analytics_engine_with_mock

        # Mock query results
        mock_results = [("test_program", "gpt-3.5-turbo", 10, 1000, 500, 1500, 1200.0, 2, 3)]
        engine._mock_conn.execute.return_value.fetchall.return_value = mock_results

        stats = await engine.get_llm_call_stats()

        assert len(stats) == 1
        assert stats[0]["program_name"] == "test_program"
        assert stats[0]["call_count"] == 10

    @pytest.mark.asyncio
    async def test_get_llm_call_stats_with_filters(self, analytics_engine_with_mock):
        """Test getting LLM call statistics with filters."""
        engine = analytics_engine_with_mock

        engine._mock_conn.execute.return_value.fetchall.return_value = []

        await engine.get_llm_call_stats(
            program_name="specific_program",
            model_name="gpt-4",
            start_date="2023-01-01",
            end_date="2023-12-31",
        )

        # Verify SQL query was called with parameters
        engine._mock_conn.execute.assert_called()
        call_args = engine._mock_conn.execute.call_args
        assert len(call_args[0]) == 2  # Query and parameters
        assert "specific_program" in call_args[0][1]
        assert "gpt-4" in call_args[0][1]

    @pytest.mark.asyncio
    async def test_get_program_usage_stats(self, analytics_engine_with_mock):
        """Test getting program usage statistics."""
        engine = analytics_engine_with_mock

        # Mock query results
        mock_results = [("test_program", 10, 9, 1, 1200.0, 3)]
        engine._mock_conn.execute.return_value.fetchall.return_value = mock_results

        stats = await engine.get_program_usage_stats()

        assert len(stats) == 1
        assert stats[0]["program_name"] == "test_program"
        assert stats[0]["usage_count"] == 10

    @pytest.mark.asyncio
    async def test_get_token_usage_stats(self, analytics_engine_with_mock):
        """Test getting token usage statistics."""
        engine = analytics_engine_with_mock

        # Mock query results
        mock_results = [("test_program", "gpt-3.5-turbo", 1000, 500, 1500, 0.05, 3)]
        engine._mock_conn.execute.return_value.fetchall.return_value = mock_results

        stats = await engine.get_token_usage_stats()

        assert len(stats) == 1
        assert stats[0]["program_name"] == "test_program"
        assert stats[0]["total_tokens"] == 1500

    def test_stats_methods_unavailable(self, temp_db_path):
        """Test stats methods when analytics is unavailable."""
        with patch("llmprogram.analytics.DUCKDB_AVAILABLE", False):
            engine = AnalyticsEngine(temp_db_path)

            # Should return empty lists
            assert asyncio.run(engine.get_llm_call_stats()) == []
            assert asyncio.run(engine.get_program_usage_stats()) == []
            assert asyncio.run(engine.get_token_usage_stats()) == []

    @pytest.mark.asyncio
    async def test_track_methods_unavailable(self, temp_db_path):
        """Test tracking methods when analytics is unavailable."""
        with patch("llmprogram.analytics.DUCKDB_AVAILABLE", False):
            engine = AnalyticsEngine(temp_db_path)

            # Should not raise errors
            await engine.track_llm_call("test", "gpt-3.5-turbo")
            await engine.track_program_usage("test")
            await engine.track_token_usage("test", "gpt-3.5-turbo")

    @pytest.mark.asyncio
    async def test_close(self, analytics_engine_with_mock):
        """Test closing the analytics engine."""
        engine = analytics_engine_with_mock

        # Start worker task
        await engine.track_llm_call("test", "gpt-3.5-turbo")

        # Close the engine
        await engine.close()

        # Worker task should be cancelled
        assert engine._shutdown_event.is_set()

    @pytest.mark.asyncio
    async def test_queue_processing_error_handling(self, analytics_engine_with_mock):
        """Test error handling in queue processing."""
        engine = analytics_engine_with_mock

        # Mock database error
        engine._mock_conn.execute.side_effect = Exception("Database error")

        # This should not crash the worker
        await engine.track_llm_call("test", "gpt-3.5-turbo")

        # Wait for processing
        await asyncio.sleep(0.1)

        # Worker should still be running
        assert not engine._worker_task.done()


class TestGlobalAnalyticsEngine:
    """Test global analytics engine management."""

    @pytest.mark.asyncio
    async def test_get_analytics_engine_singleton(self):
        """Test that get_analytics_engine returns singleton."""
        with patch("llmprogram.analytics.AnalyticsEngine") as mock_engine_class:
            mock_instance = MagicMock()
            mock_engine_class.return_value = mock_instance

            engine1 = await get_analytics_engine("test.db")
            engine2 = await get_analytics_engine("test.db")

            # Should return the same instance
            assert engine1 is engine2
            # Should only create one instance
            mock_engine_class.assert_called_once()

    @pytest.mark.asyncio
    async def test_close_analytics_engine(self):
        """Test closing global analytics engine."""
        with patch("llmprogram.analytics.AnalyticsEngine") as mock_engine_class:
            mock_instance = MagicMock()
            mock_instance.close = AsyncMock()
            mock_engine_class.return_value = mock_instance

            # Get engine first
            await get_analytics_engine("test.db")

            # Close it
            await close_analytics_engine()

            # Should call close on the instance
            mock_instance.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_analytics_engine_after_close(self):
        """Test getting analytics engine after closing."""
        with patch("llmprogram.analytics.AnalyticsEngine") as mock_engine_class:
            mock_instance = MagicMock()
            mock_instance.close = AsyncMock()
            mock_engine_class.return_value = mock_instance

            # Get, close, then get again
            await get_analytics_engine("test.db")
            await close_analytics_engine()
            await get_analytics_engine("test.db")

            # Should create two instances
            assert mock_engine_class.call_count == 2

    @pytest.mark.asyncio
    async def test_get_analytics_engine_uses_requested_path(self, tmp_path, monkeypatch):
        """Test that an engine for one file is not returned for another."""
        monkeypatch.chdir(tmp_path)
        default = await get_analytics_engine()
        other = await get_analytics_engine("other.duckdb")

        assert default.db_path == "llmprogram_analytics.duckdb"
        assert other.db_path == "other.duckdb"
        assert await get_analytics_engine() is default
        # The same file under another name shares one engine.
        assert await get_analytics_engine(str(tmp_path / "other.duckdb")) is other


class TestAnalyticsIntegration:
    """Integration tests for analytics functionality."""

    @pytest.mark.asyncio
    async def test_end_to_end_tracking(self, temp_db_path):
        """Test end-to-end event tracking and retrieval."""
        # Skip if DuckDB not available
        pytest.importorskip("duckdb")

        engine = AnalyticsEngine(temp_db_path)

        # Track some events
        await engine.track_llm_call(
            program_name="test_program",
            model_name="gpt-3.5-turbo",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            execution_time_ms=1500,
        )

        await engine.track_program_usage(
            program_name="test_program", execution_time_ms=1500, success=True
        )

        await engine.track_token_usage(
            program_name="test_program",
            model_name="gpt-3.5-turbo",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
        )

        # Wait for processing
        await asyncio.sleep(0.5)

        # Retrieve stats
        llm_stats = await engine.get_llm_call_stats()
        program_stats = await engine.get_program_usage_stats()
        token_stats = await engine.get_token_usage_stats()

        # Verify data was stored and retrieved
        assert len(llm_stats) == 1
        assert llm_stats[0]["program_name"] == "test_program"

        assert len(program_stats) == 1
        assert program_stats[0]["program_name"] == "test_program"

        assert len(token_stats) == 1
        assert token_stats[0]["program_name"] == "test_program"

        # Cleanup
        await engine.close()
