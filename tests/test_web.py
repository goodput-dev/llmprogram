"""Tests for web API functionality."""

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml
from fastapi.testclient import TestClient

from llmprogram.LLMProgram import (
    LLMInputValidationError,
    LLMProgramError,
    LLMValidationError,
)
from llmprogram.web import create_app, load_programs_from_directory, main


class TestLoadProgramsFromDirectory:
    """Test program loading from directory."""

    def test_load_programs_success(self, temp_dir, sample_program_config):
        """Test successful loading of programs from directory."""
        # Create test YAML files
        program1_path = temp_dir / "program1.yaml"
        program2_path = temp_dir / "program2.yml"

        with open(program1_path, "w") as f:
            yaml.dump(sample_program_config, f)

        config2 = sample_program_config.copy()
        config2["name"] = "program2"
        with open(program2_path, "w") as f:
            yaml.dump(config2, f)

        with patch("llmprogram.web.LLMProgram") as mock_program_class:
            mock_program_class.return_value = MagicMock()
            programs = load_programs_from_directory(str(temp_dir))

        assert len(programs) == 2
        assert "program1" in programs
        assert "program2" in programs

    def test_load_programs_empty_directory(self, temp_dir):
        """Test loading from empty directory."""
        programs = load_programs_from_directory(str(temp_dir))
        assert len(programs) == 0

    def test_load_programs_nonexistent_directory(self):
        """Test error when directory doesn't exist."""
        with pytest.raises(ValueError, match="Directory .* does not exist"):
            load_programs_from_directory("/nonexistent/directory")

    def test_load_programs_with_invalid_yaml(self, temp_dir, sample_program_config):
        """Test loading with some invalid YAML files."""
        # Create valid program
        valid_path = temp_dir / "valid.yaml"
        with open(valid_path, "w") as f:
            yaml.dump(sample_program_config, f)

        # Create invalid program
        invalid_path = temp_dir / "invalid.yaml"
        with open(invalid_path, "w") as f:
            f.write("invalid: yaml: content: [")

        with patch("llmprogram.web.LLMProgram") as mock_program_class:

            def side_effect(path):
                if "invalid" in path:
                    raise Exception("Invalid YAML")
                return MagicMock()

            mock_program_class.side_effect = side_effect
            programs = load_programs_from_directory(str(temp_dir))

        # Should only load the valid program
        assert len(programs) == 1
        assert "valid" in programs


class TestWebAPI:
    """Test web API endpoints."""

    @pytest.fixture
    def mock_programs(self):
        """Mock programs for testing.

        AsyncMock makes ``await program(**inputs)`` work; assigning ``__call__``
        on a mock instance has no effect because Python looks it up on the type.
        """
        program1 = AsyncMock()
        program1.config = {
            "name": "test_program",
            "description": "A test program",
            "version": "1.0.0",
        }

        program2 = AsyncMock()
        program2.config = {
            "name": "another_program",
            "description": "Another test program",
            "version": "2.0.0",
        }

        return {"test_program": program1, "another_program": program2}

    @pytest.fixture
    def test_app(self, mock_programs, temp_dir):
        """Create test FastAPI app."""
        with patch("llmprogram.web.load_programs_from_directory", return_value=mock_programs):
            app = create_app(str(temp_dir), "test_analytics.duckdb")
            return app

    @pytest.fixture
    def client(self, test_app):
        """Create test client."""
        return TestClient(test_app)

    def test_root_endpoint(self, client):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200

        data = response.json()
        assert "message" in data
        assert "programs" in data
        assert isinstance(data["programs"], list)

    def test_list_programs(self, client):
        """Test list programs endpoint."""
        response = client.get("/programs")
        assert response.status_code == 200

        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 2

        # Check program info structure
        program_info = data[0]
        assert "name" in program_info
        assert "description" in program_info
        assert "version" in program_info

    def test_get_program_info(self, client):
        """Test get specific program info."""
        response = client.get("/programs/test_program")
        assert response.status_code == 200

        data = response.json()
        assert data["name"] == "test_program"
        assert data["description"] == "A test program"

    def test_get_program_info_not_found(self, client):
        """Test get info for nonexistent program."""
        response = client.get("/programs/nonexistent")
        assert response.status_code == 404

    def test_run_program_success(self, client, mock_programs):
        """Test successful program execution."""
        # Mock program execution
        mock_program = mock_programs["test_program"]
        mock_program.return_value = {"result": "success", "log_id": "test123"}

        response = client.post(
            "/programs/test_program/run", json={"inputs": {"text": "Hello, world!"}}
        )

        assert response.status_code == 200
        data = response.json()
        assert "result" in data
        assert data["result"]["result"] == "success"
        mock_program.assert_awaited_once_with(text="Hello, world!")

    def test_run_program_not_found(self, client):
        """Test running nonexistent program."""
        response = client.post("/programs/nonexistent/run", json={"inputs": {"text": "Hello"}})

        assert response.status_code == 404

    def test_run_program_execution_error(self, client, mock_programs):
        """Test program execution error."""
        # Mock program execution failure
        mock_program = mock_programs["test_program"]
        mock_program.side_effect = Exception("Execution failed")

        response = client.post("/programs/test_program/run", json={"inputs": {"text": "Hello"}})

        assert response.status_code == 500
        assert "Error running program" in response.json()["detail"]

    def test_run_program_no_inputs(self, client, mock_programs):
        """Test running program with no inputs."""
        mock_program = mock_programs["test_program"]
        mock_program.return_value = {"result": "success"}

        response = client.post("/programs/test_program/run", json={"inputs": {}})

        assert response.status_code == 200
        mock_program.assert_awaited_once_with()


class TestAnalyticsEndpoints:
    """Test analytics API endpoints."""

    @pytest.fixture
    def client_with_analytics(self, temp_dir):
        """Create test client with mocked analytics."""
        mock_programs = {}

        with patch("llmprogram.web.load_programs_from_directory", return_value=mock_programs):
            app = create_app(str(temp_dir), "test_analytics.duckdb")

        return TestClient(app)

    def test_get_llm_call_stats(self, client_with_analytics):
        """Test LLM call statistics endpoint."""
        mock_stats = [
            {
                "program_name": "test_program",
                "model_name": "gpt-3.5-turbo",
                "call_count": 10,
                "total_prompt_tokens": 100,
                "total_completion_tokens": 50,
                "total_tokens": 150,
                "avg_execution_time_ms": 1500.0,
                "cache_hits": 2,
                "unique_users": 3,
            }
        ]

        with patch("llmprogram.web.get_analytics_engine") as mock_get_engine:
            mock_engine = AsyncMock()
            mock_engine.get_llm_call_stats.return_value = mock_stats
            mock_get_engine.return_value = mock_engine

            response = client_with_analytics.get("/analytics/llm-calls")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["program_name"] == "test_program"

    def test_get_llm_call_stats_with_filters(self, client_with_analytics):
        """Test LLM call statistics with query parameters."""
        with patch("llmprogram.web.get_analytics_engine") as mock_get_engine:
            mock_engine = AsyncMock()
            mock_engine.get_llm_call_stats.return_value = []
            mock_get_engine.return_value = mock_engine

            response = client_with_analytics.get(
                "/analytics/llm-calls?program_name=test&model_name=gpt-4"
            )

        assert response.status_code == 200
        # Verify the engine was called with filters
        mock_engine.get_llm_call_stats.assert_called_with(
            program_name="test", model_name="gpt-4", start_date=None, end_date=None
        )

    def test_get_program_usage_stats(self, client_with_analytics):
        """Test program usage statistics endpoint."""
        mock_stats = [
            {
                "program_name": "test_program",
                "usage_count": 10,
                "successful_calls": 9,
                "failed_calls": 1,
                "avg_execution_time_ms": 1500.0,
                "unique_users": 3,
            }
        ]

        with patch("llmprogram.web.get_analytics_engine") as mock_get_engine:
            mock_engine = AsyncMock()
            mock_engine.get_program_usage_stats.return_value = mock_stats
            mock_get_engine.return_value = mock_engine

            response = client_with_analytics.get("/analytics/program-usage")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["program_name"] == "test_program"

    def test_get_token_usage_stats(self, client_with_analytics):
        """Test token usage statistics endpoint."""
        mock_stats = [
            {
                "program_name": "test_program",
                "model_name": "gpt-3.5-turbo",
                "total_prompt_tokens": 100,
                "total_completion_tokens": 50,
                "total_tokens": 150,
                "total_cost_estimate": 0.001,
                "unique_users": 3,
            }
        ]

        with patch("llmprogram.web.get_analytics_engine") as mock_get_engine:
            mock_engine = AsyncMock()
            mock_engine.get_token_usage_stats.return_value = mock_stats
            mock_get_engine.return_value = mock_engine

            response = client_with_analytics.get("/analytics/token-usage")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["program_name"] == "test_program"

    def test_analytics_endpoint_error(self, client_with_analytics):
        """Test analytics endpoint error handling."""
        with patch("llmprogram.web.get_analytics_engine") as mock_get_engine:
            mock_get_engine.side_effect = Exception("Analytics error")

            response = client_with_analytics.get("/analytics/llm-calls")

        assert response.status_code == 500
        assert "Error getting LLM call stats" in response.json()["detail"]


class TestAppLifecycle:
    """Test application lifecycle events."""

    def test_app_shutdown_cleanup(self, temp_dir):
        """Test that app shutdown properly cleans up resources."""
        mock_program = MagicMock()
        mock_program.__aexit__ = AsyncMock()
        mock_programs = {"test": mock_program}

        with patch("llmprogram.web.load_programs_from_directory", return_value=mock_programs):
            app = create_app(str(temp_dir))

        # Simulate app shutdown
        with TestClient(app):
            pass  # Client context manager will trigger shutdown

        # Verify cleanup was called
        mock_program.__aexit__.assert_called()


class TestPydanticModelGeneration:
    """Test Pydantic model generation from JSON schema."""

    def test_create_pydantic_model_basic_types(self):
        """Test creating Pydantic model with basic types."""
        from llmprogram.web import create_pydantic_model_from_schema

        schema = {
            "type": "object",
            "required": ["name", "age"],
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "email": {"type": "string"},
                "active": {"type": "boolean"},
                "score": {"type": "number"},
            },
        }

        model_class = create_pydantic_model_from_schema(schema, "TestModel")

        # Create instance to test the model
        instance = model_class(
            name="John", age=30, email="john@example.com", active=True, score=95.5
        )

        assert instance.name == "John"
        assert instance.age == 30
        assert instance.email == "john@example.com"
        assert instance.active is True
        assert instance.score == 95.5

    def test_create_pydantic_model_optional_fields(self):
        """Test creating Pydantic model with optional fields."""
        from llmprogram.web import create_pydantic_model_from_schema

        schema = {
            "type": "object",
            "required": ["name"],
            "properties": {"name": {"type": "string"}, "description": {"type": "string"}},
        }

        model_class = create_pydantic_model_from_schema(schema, "TestModel")

        # Should work with only required field
        instance = model_class(name="Test")
        assert instance.name == "Test"
        assert hasattr(instance, "description")

    def test_create_pydantic_model_complex_types(self):
        """Test creating Pydantic model with complex types."""
        from llmprogram.web import create_pydantic_model_from_schema

        schema = {
            "type": "object",
            "required": ["data"],
            "properties": {
                "data": {"type": "object"},
                "items": {"type": "array"},
                "unknown": {"type": "unknown"},
            },
        }

        model_class = create_pydantic_model_from_schema(schema, "TestModel")

        # Should handle complex types as Any
        instance = model_class(data={"key": "value"}, items=[1, 2, 3], unknown="anything")
        assert instance.data == {"key": "value"}
        assert instance.items == [1, 2, 3]
        assert instance.unknown == "anything"


class TestRunErrorStatus:
    """The status says whether the request or the server is at fault."""

    @pytest.mark.parametrize(
        ("error", "status"),
        [
            (LLMInputValidationError("Input validation failed: 5 is not of type 'string'"), 422),
            (LLMValidationError("Output validation failed: 'result' is a required property"), 500),
            (LLMProgramError("LLM program execution failed: timeout"), 500),
        ],
    )
    def test_run_error_status(self, temp_dir, error, status):
        program = AsyncMock(side_effect=error)
        with patch("llmprogram.web.load_programs_from_directory", return_value={"p": program}):
            client = TestClient(create_app(str(temp_dir)))

        response = client.post("/programs/p/run", json={"inputs": {"text": 5}})

        assert response.status_code == status
        assert str(error) in response.json()["detail"]


class TestWebMain:
    def test_main_passes_flags_to_run_server(self):
        with patch("llmprogram.web.run_server") as mock_run:
            main(
                [
                    "--directory",
                    "d",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    "9000",
                    "--analytics-db",
                    "a.duckdb",
                ]
            )
        mock_run.assert_called_once_with(
            programs_directory="d",
            analytics_db_path="a.duckdb",
            host="0.0.0.0",
            port=9000,
            reload=False,
        )

    def test_main_defaults(self):
        with patch("llmprogram.web.run_server") as mock_run:
            main([])
        mock_run.assert_called_once_with(
            programs_directory="examples",
            analytics_db_path="llmprogram_analytics.duckdb",
            host="127.0.0.1",
            port=8000,
            reload=False,
        )

    def test_run_server_reload_passes_import_string_factory(self):
        from llmprogram.web import (
            _ENV_ANALYTICS_DB,
            _ENV_PROGRAMS_DIR,
            run_server,
        )

        with (
            patch.dict("os.environ", {}),
            patch("llmprogram.web.uvicorn.run") as mock_uvicorn_run,
            patch("llmprogram.web.create_app") as mock_create_app,
        ):
            run_server(
                programs_directory="my_programs",
                analytics_db_path="my.duckdb",
                host="0.0.0.0",
                port=9001,
                reload=True,
            )
            assert os.environ[_ENV_PROGRAMS_DIR] == "my_programs"
            assert os.environ[_ENV_ANALYTICS_DB] == "my.duckdb"

        mock_create_app.assert_not_called()
        mock_uvicorn_run.assert_called_once()
        app_arg = mock_uvicorn_run.call_args.args[0]
        assert isinstance(app_arg, str)
        assert app_arg == "llmprogram.web:app_from_env"
        assert mock_uvicorn_run.call_args.kwargs == {
            "host": "0.0.0.0",
            "port": 9001,
            "reload": True,
            "factory": True,
        }

    def test_run_server_without_reload_passes_app_instance(self, temp_dir):
        from fastapi import FastAPI

        from llmprogram.web import run_server

        with (
            patch("llmprogram.web.load_programs_from_directory", return_value={}),
            patch("llmprogram.web.uvicorn.run") as mock_uvicorn_run,
        ):
            run_server(programs_directory=str(temp_dir), reload=False)

        mock_uvicorn_run.assert_called_once()
        assert isinstance(mock_uvicorn_run.call_args.args[0], FastAPI)
        assert mock_uvicorn_run.call_args.kwargs == {
            "host": "127.0.0.1",
            "port": 8000,
            "reload": False,
        }

    def test_app_from_env_uses_configured_env_vars(self, monkeypatch):
        from llmprogram.web import (
            _ENV_ANALYTICS_DB,
            _ENV_PROGRAMS_DIR,
            app_from_env,
        )

        monkeypatch.setenv(_ENV_PROGRAMS_DIR, "custom_dir")
        monkeypatch.setenv(_ENV_ANALYTICS_DB, "custom.duckdb")

        with patch("llmprogram.web.create_app") as mock_create_app:
            app_from_env()

        mock_create_app.assert_called_once_with("custom_dir", "custom.duckdb")
