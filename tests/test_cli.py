"""Integration tests for CLI functionality."""

import io
import json
import sqlite3
import sys
from unittest.mock import AsyncMock, patch

import pytest
import yaml

from llmprogram.cli import (
    generate_dataset,
    generate_yaml_program,
    load_inputs,
    main,
    run_program,
    show_analytics,
)


class TestLoadInputs:
    """Test input file loading functionality."""

    def test_load_json_inputs(self, temp_dir):
        """Test loading inputs from JSON file."""
        inputs = {"text": "test input", "param": 123}
        json_file = temp_dir / "inputs.json"

        with open(json_file, "w") as f:
            json.dump(inputs, f)

        result = load_inputs(str(json_file))
        assert result == inputs

    def test_load_yaml_inputs(self, temp_dir):
        """Test loading inputs from YAML file."""
        inputs = {"text": "test input", "param": 123}
        yaml_file = temp_dir / "inputs.yaml"

        with open(yaml_file, "w") as f:
            yaml.dump(inputs, f)

        result = load_inputs(str(yaml_file))
        assert result == inputs

    def test_load_inputs_file_not_found(self):
        """Test error when input file doesn't exist."""
        with pytest.raises(FileNotFoundError, match="Input file not found"):
            load_inputs("nonexistent.json")

    def test_load_inputs_invalid_json(self, temp_dir):
        """Test error when JSON file is invalid."""
        json_file = temp_dir / "invalid.json"

        with open(json_file, "w") as f:
            f.write("{ invalid json")

        with pytest.raises(ValueError, match="Invalid file format"):
            load_inputs(str(json_file))

    def test_load_inputs_invalid_yaml(self, temp_dir):
        """Test error when YAML file is invalid."""
        yaml_file = temp_dir / "invalid.yaml"

        with open(yaml_file, "w") as f:
            f.write("invalid: yaml: content: [")

        with pytest.raises(ValueError, match="Invalid file format"):
            load_inputs(str(yaml_file))


class TestGenerateDataset:
    """Test dataset generation functionality."""

    def test_generate_dataset_success(self, temp_dir):
        """Test successful dataset generation."""
        # Create test SQLite database
        db_path = temp_dir / "test.db"
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # Create table and insert test data
        cursor.execute("""
            CREATE TABLE program_logs (
                llm_input TEXT,
                llm_output TEXT
            )
        """)
        cursor.execute(
            """
            INSERT INTO program_logs (llm_input, llm_output)
            VALUES (?, ?)
        """,
            ("System: You are helpful\nUser: Hello", '{"response": "Hi there!"}'),
        )

        conn.commit()
        conn.close()

        # Generate dataset
        output_path = temp_dir / "dataset.jsonl"
        generate_dataset(str(db_path), str(output_path))

        # Verify output
        assert output_path.exists()
        with open(output_path) as f:
            line = f.readline().strip()
            data = json.loads(line)
            assert data["instruction"] == "System: You are helpful\nUser: Hello"
            assert data["output"] == '{"response": "Hi there!"}'

    def test_generate_dataset_empty_db(self, temp_dir):
        """Test dataset generation with empty database."""
        # Create empty SQLite database
        db_path = temp_dir / "empty.db"
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE program_logs (
                llm_input TEXT,
                llm_output TEXT
            )
        """)
        conn.commit()
        conn.close()

        # Generate dataset
        output_path = temp_dir / "dataset.jsonl"
        generate_dataset(str(db_path), str(output_path))

        # Verify empty output file
        assert output_path.exists()
        with open(output_path) as f:
            content = f.read().strip()
            assert content == ""


class TestRunProgram:
    """Test program execution via CLI."""

    @pytest.mark.asyncio
    async def test_run_program_with_dict_inputs(self, sample_program_yaml):
        """Test running program with dictionary inputs."""
        inputs = {"text": "test input"}

        with patch("llmprogram.cli.LLMProgram") as mock_program_class:
            mock_program = AsyncMock()
            mock_program.__aenter__.return_value = mock_program
            mock_program.__aexit__.return_value = None
            mock_program.return_value = {"result": "processed"}
            mock_program_class.return_value = mock_program

            await run_program(str(sample_program_yaml), inputs)

            mock_program_class.assert_called_once_with(str(sample_program_yaml))
            mock_program.assert_called_once_with(**inputs)

    @pytest.mark.asyncio
    async def test_run_program_with_file_inputs(self, sample_program_yaml, temp_dir):
        """Test running program with inputs from file."""
        inputs = {"text": "test input"}
        input_file = temp_dir / "inputs.json"

        with open(input_file, "w") as f:
            json.dump(inputs, f)

        with patch("llmprogram.cli.LLMProgram") as mock_program_class:
            mock_program = AsyncMock()
            mock_program.__aenter__.return_value = mock_program
            mock_program.__aexit__.return_value = None
            mock_program.return_value = {"result": "processed"}
            mock_program_class.return_value = mock_program

            await run_program(str(sample_program_yaml), str(input_file))

            mock_program_class.assert_called_once_with(str(sample_program_yaml))
            mock_program.assert_called_once_with(**inputs)

    @pytest.mark.asyncio
    async def test_run_program_batch_mode(self, sample_program_yaml, capsys):
        """Test running program in batch mode."""
        inputs = [{"text": "input 1"}, {"text": "input 2"}]

        with patch("llmprogram.cli.LLMProgram") as mock_program_class:
            mock_program = AsyncMock()
            mock_program.__aenter__.return_value = mock_program
            mock_program.__aexit__.return_value = None
            mock_program.batch_process.return_value = [{"result": "1"}, {"result": "2"}]
            mock_program_class.return_value = mock_program

            await run_program(str(sample_program_yaml), inputs)

            captured = capsys.readouterr()
            assert json.loads(captured.out) == [{"result": "1"}, {"result": "2"}]
            assert "Running batch processing with 2 inputs..." in captured.err

            mock_program_class.assert_called_once_with(str(sample_program_yaml))
            mock_program.batch_process.assert_called_once_with(inputs)

    @pytest.mark.asyncio
    async def test_run_program_with_output_file(self, sample_program_yaml, temp_dir):
        """Test running program with output to file."""
        inputs = {"text": "test input"}
        output_file = temp_dir / "output.json"

        with patch("llmprogram.cli.LLMProgram") as mock_program_class:
            mock_program = AsyncMock()
            mock_program.__aenter__.return_value = mock_program
            mock_program.__aexit__.return_value = None
            mock_program.return_value = {"result": "processed"}
            mock_program_class.return_value = mock_program

            await run_program(str(sample_program_yaml), inputs, str(output_file))

            # Verify output file was created
            assert output_file.exists()
            with open(output_file) as f:
                result = json.load(f)
                assert result == {"result": "processed"}

    @pytest.mark.asyncio
    async def test_run_program_nonexistent_file(self):
        """Test error when program file doesn't exist."""
        inputs = {"text": "test"}

        with pytest.raises(SystemExit):
            await run_program("nonexistent.yaml", inputs)

    @pytest.mark.asyncio
    async def test_run_program_streaming_mode(self, sample_program_yaml):
        """Test running program in streaming mode."""
        inputs = {"text": "test input"}

        with patch("llmprogram.cli.LLMProgram") as mock_program_class:
            mock_program = AsyncMock()
            mock_program.__aenter__.return_value = mock_program
            mock_program.__aexit__.return_value = None

            # Mock streaming response
            async def mock_stream(**kwargs):
                yield {"type": "content", "data": {"chunk": "1"}}
                yield {"type": "content", "data": {"chunk": "2"}}
                yield {"type": "tool_result", "tool_name": "test", "result": {"status": "ok"}}

            mock_program.stream = mock_stream
            mock_program_class.return_value = mock_program

            await run_program(str(sample_program_yaml), inputs, stream=True)

            mock_program_class.assert_called_once_with(str(sample_program_yaml))


class TestGenerateYamlProgram:
    """Test YAML program generation."""

    @pytest.mark.asyncio
    async def test_generate_yaml_program_success(self, temp_dir):
        """Test successful YAML program generation."""
        description = "A program that analyzes sentiment"
        output_file = temp_dir / "generated.yaml"

        with patch("llmprogram.cli.LLMProgram") as mock_program_class:
            mock_program = AsyncMock()
            mock_program.__aenter__.return_value = mock_program
            mock_program.__aexit__.return_value = None
            mock_program.return_value = {
                "yaml_content": "name: sentiment_analysis\ndescription: Analyzes sentiment"
            }
            mock_program_class.return_value = mock_program

            await generate_yaml_program(description, output_path=str(output_file))

            # Verify output file was created
            assert output_file.exists()
            with open(output_file) as f:
                content = f.read()
                assert "sentiment_analysis" in content

    @pytest.mark.asyncio
    async def test_generate_yaml_program_with_examples(self, temp_dir):
        """Test YAML generation with example input/output."""
        description = "A program that extracts entities"
        example_input = "John works at Microsoft"
        example_output = '{"entities": ["John", "Microsoft"]}'
        output_file = temp_dir / "generated.yaml"

        with patch("llmprogram.cli.LLMProgram") as mock_program_class:
            mock_program = AsyncMock()
            mock_program.__aenter__.return_value = mock_program
            mock_program.__aexit__.return_value = None
            mock_program.return_value = {
                "yaml_content": "name: entity_extraction\ndescription: Extracts entities"
            }
            mock_program_class.return_value = mock_program

            await generate_yaml_program(
                description,
                example_input=example_input,
                example_output=example_output,
                output_path=str(output_file),
            )

            # Verify the generator was called with examples
            mock_program.assert_called_once()
            call_args = mock_program.call_args[1]
            assert call_args["description"] == description
            assert call_args["example_input"] == example_input
            assert call_args["example_output"] == example_output

    @pytest.mark.asyncio
    async def test_generate_yaml_program_inline_config(self, capsys):
        """Without examples/yaml_generator.yaml, an inline config file is used."""
        loaded = {}

        def fake_program(path, api_key=None):
            with open(path) as f:
                loaded.update(yaml.safe_load(f))
            program = AsyncMock()
            program.__aenter__.return_value = program
            program.return_value = {"yaml_content": "name: inline"}
            return program

        with (
            patch("llmprogram.cli.Path.exists", return_value=False),
            patch("llmprogram.cli.LLMProgram", side_effect=fake_program),
        ):
            await generate_yaml_program("Summarise text")

        assert loaded["name"] == "yaml_generator"
        assert loaded["output_schema"]["required"] == ["yaml_content"]
        assert "name: inline" in capsys.readouterr().out


class TestShowAnalytics:
    """Test analytics display functionality."""

    @pytest.mark.asyncio
    async def test_show_analytics_success(self, mock_analytics_engine):
        """Test successful analytics display."""
        # Mock analytics data
        mock_analytics_engine.get_llm_call_stats.return_value = [
            {
                "program_name": "test_program",
                "model_name": "gpt-3.5-turbo",
                "call_count": 10,
                "total_tokens": 1000,
                "total_prompt_tokens": 600,
                "total_completion_tokens": 400,
                "avg_execution_time_ms": 1500.0,
                "cache_hits": 3,
                "unique_users": 2,
            }
        ]

        mock_analytics_engine.get_program_usage_stats.return_value = [
            {
                "program_name": "test_program",
                "usage_count": 10,
                "successful_calls": 9,
                "failed_calls": 1,
                "avg_execution_time_ms": 1500.0,
                "unique_users": 2,
            }
        ]

        mock_analytics_engine.get_token_usage_stats.return_value = [
            {
                "program_name": "test_program",
                "model_name": "gpt-3.5-turbo",
                "total_tokens": 1000,
                "total_prompt_tokens": 600,
                "total_completion_tokens": 400,
                "total_cost_estimate": 0.05,
                "unique_users": 2,
            }
        ]

        with patch("llmprogram.cli.get_analytics_engine", return_value=mock_analytics_engine):
            await show_analytics("test.duckdb")

            mock_analytics_engine.get_llm_call_stats.assert_called_once()
            mock_analytics_engine.get_program_usage_stats.assert_called_once()
            mock_analytics_engine.get_token_usage_stats.assert_called_once()

    @pytest.mark.asyncio
    async def test_show_analytics_with_filters(self, mock_analytics_engine):
        """Test analytics display with filters."""
        mock_analytics_engine.get_llm_call_stats.return_value = []
        mock_analytics_engine.get_program_usage_stats.return_value = []
        mock_analytics_engine.get_token_usage_stats.return_value = []

        with patch("llmprogram.cli.get_analytics_engine", return_value=mock_analytics_engine):
            await show_analytics("test.duckdb", program_name="specific_program", model_name="gpt-4")

            # Verify filters were passed
            mock_analytics_engine.get_llm_call_stats.assert_called_with(
                program_name="specific_program", model_name="gpt-4"
            )


class TestMainCLI:
    """Test main CLI entry point."""

    def test_main_generate_dataset(self, temp_dir):
        """Test main CLI with generate-dataset command."""
        db_path = temp_dir / "test.db"
        output_path = temp_dir / "dataset.jsonl"

        # Create minimal database
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE program_logs (llm_input TEXT, llm_output TEXT)
        """)
        conn.commit()
        conn.close()

        with patch("sys.argv", ["llmprogram", "generate-dataset", str(db_path), str(output_path)]):
            main()

        assert output_path.exists()

    def test_main_mcp(self, temp_dir):
        """Test main CLI with mcp command passes options to the server."""
        argv = ["llmprogram", "mcp", str(temp_dir), "--http", "--no-cache", "--base-url", "u"]
        with patch("sys.argv", argv):
            with patch("llmprogram.mcp_server.serve", new=AsyncMock()) as serve:
                main()
        serve.assert_awaited_once_with(
            str(temp_dir), True, enable_cache=False, api_key=None, base_url="u"
        )

    def test_main_mcp_without_sdk(self, temp_dir, capsys):
        """Test main CLI with mcp command explains how to install the SDK."""
        with patch("sys.argv", ["llmprogram", "mcp", str(temp_dir)]):
            with patch.dict("sys.modules", {"mcp": None}):
                sys.modules.pop("llmprogram.mcp_server", None)
                with pytest.raises(SystemExit):
                    main()
        assert "llmprogram[mcp]" in capsys.readouterr().err

    def test_main_analytics(self):
        """Test main CLI with analytics command."""
        with patch("sys.argv", ["llmprogram", "analytics", "--db-path", "test.duckdb"]):
            with patch("llmprogram.cli.asyncio.run") as mock_run:
                main()
                mock_run.assert_called_once()

    def test_main_no_command(self, capsys):
        """Test main CLI with no command shows help."""
        with patch("sys.argv", ["llmprogram"]):
            main()

        captured = capsys.readouterr()
        assert "usage:" in captured.out.lower() or "usage:" in captured.err.lower()

    def test_main_run_command_with_json_input(self, sample_program_yaml):
        """Test main CLI run command with JSON input."""
        test_input = '{"text": "Hello"}'

        with patch(
            "sys.argv", ["llmprogram", "run", str(sample_program_yaml), "--input-json", test_input]
        ):
            with patch("llmprogram.cli.asyncio.run") as mock_run:
                main()
                mock_run.assert_called_once()

    @pytest.mark.parametrize("source", ["--input-json", "stdin"])
    @pytest.mark.parametrize("payload", ["{bad", "", '{\n"text": }'])
    def test_main_invalid_json(self, source, payload, monkeypatch, capsys):
        """Malformed inline/stdin JSON exits before starting program execution."""
        argv = ["llmprogram", "run", "p.yaml"]
        if source == "--input-json":
            argv.extend([source, payload])
        monkeypatch.setattr(sys, "argv", argv)
        monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
        with patch("llmprogram.cli.run_program") as run:
            with pytest.raises(SystemExit) as exc:
                main()
        assert exc.value.code != 0
        run.assert_not_called()
        captured = capsys.readouterr()
        assert captured.out == ""
        assert f"{source} is not valid JSON:" in captured.err
        assert "line " in captured.err
        assert "column " in captured.err
        assert "Traceback" not in captured.err

    @pytest.mark.parametrize("source", ["--input-json", "stdin"])
    @pytest.mark.parametrize("payload", [{"text": "Hello"}, [{"text": "Hello"}]])
    def test_main_valid_json(self, source, payload, monkeypatch):
        """Valid objects and batches reach the async program unchanged."""
        argv = ["llmprogram", "run", "p.yaml"]
        if source == "--input-json":
            argv.extend([source, json.dumps(payload)])
        monkeypatch.setattr(sys, "argv", argv)
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        with patch("llmprogram.cli.run_program", new_callable=AsyncMock) as run:
            main()
        run.assert_awaited_once()
        assert run.await_args.args == ("p.yaml", payload, None, False)

    def test_main_generate_yaml_command(self):
        """Test main CLI generate-yaml command."""
        description = "A test program"

        with patch(
            "sys.argv", ["llmprogram", "generate-yaml", description, "--output", "test.yaml"]
        ):
            with patch("llmprogram.cli.asyncio.run") as mock_run:
                main()
                mock_run.assert_called_once()


class TestRunProviderOptions:
    """``run`` can use another provider and turn caching off."""

    @pytest.fixture
    def program_class(self):
        with patch("llmprogram.cli.LLMProgram") as program_class:
            program = AsyncMock(return_value={"result": "ok"})
            program.batch_process.return_value = [{"result": "ok"}]
            program_class.return_value.__aenter__.return_value = program
            yield program_class

    @pytest.mark.parametrize("inputs", ['{"text": "hi"}', '[{"text": "hi"}]'])
    def test_options_reach_the_program(
        self, monkeypatch, sample_program_yaml, program_class, inputs
    ):
        options = ["--base-url", "http://localhost:11434/v1", "--api-key", "ollama", "--no-cache"]
        options += ["--redis-url", "redis://cache:6379"]
        argv = ["llmprogram", "run", str(sample_program_yaml), "--input-json", inputs, *options]
        monkeypatch.setattr(sys, "argv", argv)

        main()

        program_class.assert_called_once_with(
            str(sample_program_yaml),
            enable_cache=False,
            api_key="ollama",
            base_url="http://localhost:11434/v1",
            redis_url="redis://cache:6379",
        )

    def test_defaults_are_unchanged(self, monkeypatch, sample_program_yaml, program_class):
        argv = ["llmprogram", "run", str(sample_program_yaml), "--input-json", '{"text": "hi"}']
        monkeypatch.setattr(sys, "argv", argv)

        main()

        program_class.assert_called_once_with(
            str(sample_program_yaml),
            enable_cache=True,
            api_key=None,
            base_url=None,
            redis_url="redis://localhost:6379",
        )
