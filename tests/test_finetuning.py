"""Tests for the fine-tuning module. All provider APIs are mocked."""

import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llmprogram import finetuning
from llmprogram.finetuning import (
    BaseFineTuningProvider,
    DatasetConfig,
    DatasetValidator,
    FineTuningError,
    FineTuningJob,
    FineTuningManager,
    FineTuningMethod,
    FineTuningProvider,
    FineTuningWorkflow,
    JobStatus,
    ModelConfig,
    OpenAIFineTuningProvider,
    TogetherAIFineTuningProvider,
    create_openai_fine_tuning_job,
    create_together_fine_tuning_job,
)


def chat_example(user: str = "hi", answer: str = "hello") -> dict:
    return {
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ]
    }


def write_jsonl(path, rows) -> str:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write((row if isinstance(row, str) else json.dumps(row)) + "\n")
    return str(path)


def make_program_db(path, rows) -> str:
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE program_logs (
            id TEXT PRIMARY KEY, timestamp REAL, function_input TEXT,
            function_output TEXT, llm_input TEXT, llm_output TEXT,
            function_version TEXT, response_metadata TEXT, execution_time REAL
        )
        """)
    for i, (llm_input, llm_output, fin, fout) in enumerate(rows):
        conn.execute(
            "INSERT INTO program_logs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(i), float(i), fin, fout, llm_input, llm_output, "1.0.0", "{}", 0.1),
        )
    conn.commit()
    conn.close()
    return str(path)


def openai_job(**overrides) -> SimpleNamespace:
    values = {
        "id": "ftjob-1",
        "status": "running",
        "model": "gpt-4o-mini",
        "created_at": 1700000000,
        "finished_at": None,
        "error": None,
        "fine_tuned_model": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeResponse:
    def __init__(self, status: int, payload: dict):
        self.status = status
        self._payload = payload

    async def json(self) -> dict:
        return self._payload

    async def __aenter__(self) -> "FakeResponse":
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False


class FakeSession:
    """Stands in for aiohttp.ClientSession and records requests."""

    def __init__(self, responses: list[FakeResponse]):
        self.responses = responses
        self.requests: list[tuple[str, str, dict]] = []

    async def __aenter__(self) -> "FakeSession":
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    def post(self, url: str, **kwargs: object) -> FakeResponse:
        self.requests.append(("POST", url, kwargs))
        return self.responses.pop(0)

    def get(self, url: str, **kwargs: object) -> FakeResponse:
        self.requests.append(("GET", url, kwargs))
        return self.responses.pop(0)


@pytest.fixture
def fake_session():
    session = FakeSession([])
    with patch.object(finetuning.aiohttp, "ClientSession", return_value=session):
        yield session


class TestDatasetValidator:
    async def test_valid_openai_jsonl(self, tmp_path):
        path = write_jsonl(tmp_path / "d.jsonl", [chat_example()] * 10)
        result = await DatasetValidator().validate_dataset(
            DatasetConfig(file_path=path), FineTuningProvider.OPENAI
        )
        assert result["valid"]
        assert result["stats"] == {"total_lines": 10, "valid_lines": 10, "invalid_lines": 0}

    async def test_jsonl_with_bad_lines_is_insufficient(self, tmp_path):
        path = write_jsonl(tmp_path / "d.jsonl", [chat_example(), {"text": "x"}, "not json"])
        result = await DatasetValidator().validate_dataset(
            DatasetConfig(file_path=path), FineTuningProvider.OPENAI
        )
        assert not result["valid"]
        assert "Line 3: Invalid JSON" in result["errors"]
        assert any("Line 2" in w for w in result["warnings"])
        assert any("Insufficient valid examples" in e for e in result["errors"])

    @pytest.mark.parametrize(
        ("provider", "example", "expected"),
        [
            (FineTuningProvider.TOGETHER, {"text": "x"}, True),
            (FineTuningProvider.TOGETHER, {"other": "x"}, False),
            (FineTuningProvider.COHERE, {"text": "x", "label": "y"}, True),
            (FineTuningProvider.COHERE, {"text": "x"}, False),
            (FineTuningProvider.HUGGINGFACE, {"text": "x"}, True),
            (FineTuningProvider.REPLICATE, {"anything": 1}, True),
        ],
    )
    async def test_validate_example_per_provider(self, provider, example, expected):
        assert await DatasetValidator()._validate_example(example, provider) is expected

    async def test_csv_for_cohere(self, tmp_path):
        path = tmp_path / "d.csv"
        path.write_text("text,label\na,pos\nb,neg\n")
        result = await DatasetValidator().validate_dataset(
            DatasetConfig(file_path=str(path), format="csv"), FineTuningProvider.COHERE
        )
        assert result["valid"]
        assert result["stats"]["valid_lines"] == 2

    async def test_csv_insufficient_rows(self, tmp_path):
        path = tmp_path / "d.csv"
        path.write_text("text\na\n")
        result = await DatasetValidator().validate_dataset(
            DatasetConfig(file_path=str(path), format="csv"), FineTuningProvider.OPENAI
        )
        assert not result["valid"]
        assert any("Insufficient" in e for e in result["errors"])

    async def test_unsupported_format(self, tmp_path):
        path = tmp_path / "d.txt"
        path.write_text("hello")
        result = await DatasetValidator().validate_dataset(
            DatasetConfig(file_path=str(path), format="txt"), FineTuningProvider.OPENAI
        )
        assert result["errors"] == ["Unsupported format: txt"]

    async def test_missing_file(self, tmp_path):
        missing = str(tmp_path / "missing.jsonl")
        result = await DatasetValidator().validate_dataset(
            DatasetConfig(file_path=missing), FineTuningProvider.OPENAI
        )
        assert result["errors"] == [f"Dataset file not found: {missing}"]

    async def test_read_error(self, tmp_path):
        # A directory cannot be read as a file.
        result = await DatasetValidator().validate_dataset(
            DatasetConfig(file_path=str(tmp_path)), FineTuningProvider.OPENAI
        )
        assert result["errors"][0].startswith("Error reading dataset")

    def test_min_examples(self):
        validator = DatasetValidator()
        assert validator._get_min_examples(FineTuningProvider.GOOGLE_VERTEX) == 50
        assert validator._get_min_examples(FineTuningProvider.COHERE) == 2


class TestValidateJsonlFormat:
    def test_counts_and_token_stats(self, tmp_path):
        path = write_jsonl(
            tmp_path / "d.jsonl",
            [
                chat_example("a" * 40, "b" * 40),
                {"instruction": "x" * 8, "output": "y" * 8},
                "",
                "{broken",
                {"messages": "not a list"},
                {"messages": ["not a dict"]},
                {"messages": [{"role": "user"}]},
                {"messages": [{"role": "robot", "content": "x"}]},
                {"unknown": 1},
            ],
        )
        stats = DatasetValidator.validate_jsonl_format(path)
        assert stats["total_lines"] == 9
        assert stats["valid_lines"] == 2
        # Bad messages inside an otherwise valid list are reported, not counted invalid.
        assert stats["invalid_lines"] == 3
        assert any("Empty line" in w for w in stats["warnings"])
        assert any("Legacy format" in w for w in stats["warnings"])
        assert any("Must be a dict" in e for e in stats["errors"])
        assert any("Missing 'role' or 'content'" in e for e in stats["errors"])
        assert any("Invalid role 'robot'" in e for e in stats["errors"])
        assert stats["token_distribution"]["max"] == (len("You are helpful.") + 80) // 4
        assert stats["token_distribution"]["min"] == 4
        assert stats["avg_tokens"] > 0

    def test_missing_file(self, tmp_path):
        with pytest.raises(FineTuningError, match="Dataset file not found"):
            DatasetValidator.validate_jsonl_format(str(tmp_path / "nope.jsonl"))

    def test_convert_legacy_format(self, tmp_path):
        source = write_jsonl(
            tmp_path / "in.jsonl",
            [
                {"instruction": "q", "output": "a"},
                chat_example(),
                {"unknown": 1},
                "",
                "{broken",
            ],
        )
        target = tmp_path / "out.jsonl"
        count = DatasetValidator.convert_legacy_format(source, str(target), "Be brief.")
        assert count == 2
        lines = [json.loads(line) for line in target.read_text().splitlines()]
        assert lines[0]["messages"][0] == {"role": "system", "content": "Be brief."}
        assert lines[0]["messages"][1] == {"role": "user", "content": "q"}
        assert lines[1] == chat_example()


class TestOpenAIProvider:
    @pytest.fixture
    def provider(self):
        provider = OpenAIFineTuningProvider("sk-test")
        provider.client = AsyncMock()
        provider.client.files.create.return_value = SimpleNamespace(id="file-1")
        return provider

    async def test_create_job_dpo(self, provider, tmp_path):
        path = write_jsonl(tmp_path / "d.jsonl", [chat_example()])
        provider.client.fine_tuning.jobs.create.return_value = openai_job(status="running")
        model = ModelConfig(
            base_model="gpt-4o-mini",
            provider=FineTuningProvider.OPENAI,
            method=FineTuningMethod.DPO,
            provider_config={"suffix": "demo"},
        )
        job = await provider.create_job(model, DatasetConfig(file_path=path))

        assert job.job_id == "ftjob-1"
        assert job.status is JobStatus.RUNNING
        assert job.created_at == "1700000000"
        kwargs = provider.client.fine_tuning.jobs.create.await_args.kwargs
        assert kwargs["training_file"] == "file-1"
        assert kwargs["method"] == {"type": "dpo"}
        assert kwargs["suffix"] == "demo"
        assert kwargs["hyperparameters"]["n_epochs"] == 3

    async def test_create_job_rft_and_failure(self, provider, tmp_path):
        path = write_jsonl(tmp_path / "d.jsonl", [chat_example()])
        provider.client.fine_tuning.jobs.create.side_effect = RuntimeError("boom")
        model = ModelConfig(
            base_model="m", provider=FineTuningProvider.OPENAI, method=FineTuningMethod.RFT
        )
        with pytest.raises(FineTuningError, match="Failed to create OpenAI fine-tuning job"):
            await provider.create_job(model, DatasetConfig(file_path=path))
        kwargs = provider.client.fine_tuning.jobs.create.await_args.kwargs
        assert kwargs["method"] == {"type": "reinforcement"}

    async def test_upload_failure(self, provider, tmp_path):
        with pytest.raises(FineTuningError, match="Failed to upload dataset"):
            await provider._upload_dataset(str(tmp_path / "missing.jsonl"))

    async def test_get_job_status(self, provider):
        provider.client.fine_tuning.jobs.retrieve.return_value = openai_job(
            status="failed",
            finished_at=1700000100,
            error=SimpleNamespace(message="bad data"),
            fine_tuned_model="ft:gpt-4o-mini:x",
        )
        job = await provider.get_job_status("ftjob-1")
        assert job.status is JobStatus.FAILED
        assert job.completed_at == "1700000100"
        assert job.error_message == "bad data"
        assert job.model_id == "ft:gpt-4o-mini:x"

    async def test_get_job_status_error(self, provider):
        provider.client.fine_tuning.jobs.retrieve.side_effect = RuntimeError("down")
        with pytest.raises(FineTuningError, match="Failed to get OpenAI job status"):
            await provider.get_job_status("x")

    async def test_cancel_job(self, provider):
        assert await provider.cancel_job("ftjob-1") is True
        provider.client.fine_tuning.jobs.cancel.side_effect = RuntimeError("no")
        assert await provider.cancel_job("ftjob-1") is False

    async def test_list_jobs(self, provider):
        provider.client.fine_tuning.jobs.list.return_value = SimpleNamespace(
            data=[openai_job(), openai_job(id="ftjob-2", status="succeeded", finished_at=5)]
        )
        jobs = await provider.list_jobs()
        assert [j.job_id for j in jobs] == ["ftjob-1", "ftjob-2"]
        assert jobs[1].status is JobStatus.SUCCEEDED
        assert jobs[1].completed_at == "5"

        provider.client.fine_tuning.jobs.list.side_effect = RuntimeError("down")
        with pytest.raises(FineTuningError, match="Failed to list OpenAI jobs"):
            await provider.list_jobs()


class TestTogetherProvider:
    async def test_create_job_with_lora(self, fake_session, tmp_path):
        path = write_jsonl(tmp_path / "d.jsonl", [chat_example()])
        fake_session.responses = [
            FakeResponse(200, {"id": "file-9"}),
            FakeResponse(200, {"id": "job-9", "created_at": "now"}),
        ]
        provider = TogetherAIFineTuningProvider("tok", base_url="https://together.test")
        model = ModelConfig(
            base_model="llama", provider=FineTuningProvider.TOGETHER, method=FineTuningMethod.LORA
        )
        job = await provider.create_job(model, DatasetConfig(file_path=path))

        assert job.job_id == "job-9"
        assert job.created_at == "now"
        upload, create = fake_session.requests
        assert upload[1] == "https://together.test/files"
        assert create[1] == "https://together.test/fine-tuning/jobs"
        assert create[2]["json"]["training_file"] == "file-9"
        assert create[2]["json"]["lora_config"]["rank"] == 8
        assert create[2]["headers"]["Authorization"] == "Bearer tok"

    async def test_create_job_dpo_failure(self, fake_session, tmp_path):
        path = write_jsonl(tmp_path / "d.jsonl", [chat_example()])
        fake_session.responses = [
            FakeResponse(200, {"id": "file-9"}),
            FakeResponse(400, {"error": "bad"}),
        ]
        provider = TogetherAIFineTuningProvider("tok")
        model = ModelConfig(
            base_model="llama", provider=FineTuningProvider.TOGETHER, method=FineTuningMethod.DPO
        )
        with pytest.raises(FineTuningError, match="Failed to create Together.ai job"):
            await provider.create_job(model, DatasetConfig(file_path=path))
        assert fake_session.requests[1][2]["json"]["training_type"] == "dpo"

    async def test_upload_failure(self, fake_session, tmp_path):
        path = write_jsonl(tmp_path / "d.jsonl", [chat_example()])
        fake_session.responses = [FakeResponse(500, {"error": "down"})]
        with pytest.raises(FineTuningError, match="Failed to upload to Together.ai"):
            await TogetherAIFineTuningProvider("tok")._upload_dataset(path)

    async def test_status_cancel_and_list(self, fake_session):
        fake_session.responses = [
            FakeResponse(200, {"id": "j1", "model": "llama", "status": "succeeded"}),
            FakeResponse(200, {}),
            FakeResponse(
                200,
                {"data": [{"id": "j1", "model": "llama", "status": "running"}]},
            ),
        ]
        provider = TogetherAIFineTuningProvider("tok")

        job = await provider.get_job_status("j1")
        assert job.status is JobStatus.SUCCEEDED
        assert await provider.cancel_job("j1") is True
        jobs = await provider.list_jobs()
        assert [j.job_id for j in jobs] == ["j1"]
        assert [r[0] for r in fake_session.requests] == ["GET", "POST", "GET"]


class FakeProvider(BaseFineTuningProvider):
    """In-memory provider used to exercise the manager and workflow."""

    def __init__(self, statuses: list[JobStatus] | None = None):
        super().__init__("key")
        self.statuses = statuses or [JobStatus.SUCCEEDED]
        self.created: list[tuple[ModelConfig, DatasetConfig]] = []

    def _job(self, status: JobStatus) -> FineTuningJob:
        return FineTuningJob(
            job_id="job-1",
            provider=FineTuningProvider.OPENAI,
            model_config=ModelConfig(base_model="m", provider=FineTuningProvider.OPENAI),
            dataset_config=DatasetConfig(file_path=""),
            status=status,
            model_id="ft-model" if status is JobStatus.SUCCEEDED else None,
            error_message="failed" if status is JobStatus.FAILED else None,
        )

    async def create_job(self, model_config, dataset_config):
        self.created.append((model_config, dataset_config))
        return self._job(JobStatus.PENDING)

    async def get_job_status(self, job_id):
        return self._job(self.statuses.pop(0))

    async def cancel_job(self, job_id):
        return True

    async def list_jobs(self):
        return [self._job(JobStatus.RUNNING)]


class TestFineTuningManager:
    async def test_unregistered_provider(self):
        manager = FineTuningManager()
        model = ModelConfig(base_model="m", provider=FineTuningProvider.COHERE)
        with pytest.raises(ValueError, match="not registered"):
            await manager.create_fine_tuning_job(model, DatasetConfig(file_path="x"))
        for call in (manager.get_job_status, manager.cancel_job):
            with pytest.raises(ValueError, match="not registered"):
                await call("j", FineTuningProvider.COHERE)
        with pytest.raises(ValueError, match="not registered"):
            await manager.list_jobs(FineTuningProvider.COHERE)

    async def test_create_validates_dataset(self, tmp_path):
        manager = FineTuningManager()
        provider = FakeProvider()
        manager.register_provider(FineTuningProvider.OPENAI, provider)
        model = ModelConfig(base_model="m", provider=FineTuningProvider.OPENAI)

        bad = write_jsonl(tmp_path / "bad.jsonl", [chat_example()])
        with pytest.raises(ValueError, match="Dataset validation failed"):
            await manager.create_fine_tuning_job(model, DatasetConfig(file_path=bad))

        good = write_jsonl(tmp_path / "good.jsonl", [chat_example()] * 10)
        job = await manager.create_fine_tuning_job(model, DatasetConfig(file_path=good))
        assert job.job_id == "job-1"
        # Skipping validation passes straight through to the provider.
        await manager.create_fine_tuning_job(
            model, DatasetConfig(file_path=bad), validate_dataset=False
        )
        assert len(provider.created) == 2

    async def test_monitor_cancel_list(self):
        manager = FineTuningManager()
        manager.register_provider(
            FineTuningProvider.OPENAI, FakeProvider([JobStatus.RUNNING, JobStatus.SUCCEEDED])
        )
        seen = [
            job.status async for job in manager.monitor_job("job-1", FineTuningProvider.OPENAI, 0)
        ]
        assert seen == [JobStatus.RUNNING, JobStatus.SUCCEEDED]
        assert await manager.cancel_job("job-1", FineTuningProvider.OPENAI)
        assert len(await manager.list_jobs(FineTuningProvider.OPENAI)) == 1

    def test_capabilities(self):
        manager = FineTuningManager()
        assert manager.get_provider_capabilities(FineTuningProvider.OPENAI)["min_examples"] == 10
        assert "lora_training" in (
            manager.get_provider_capabilities(FineTuningProvider.TOGETHER)["features"]
        )
        assert manager.get_provider_capabilities(FineTuningProvider.REPLICATE) == {}

    async def test_prepare_dataset(self, tmp_path):
        db = make_program_db(
            tmp_path / "prog.db",
            [
                ("You are a bot.\n\nSay hi", '{"r": 1}', '{"a": 1}', '{"r": 1}'),
                ("plain prompt", '{"r": 2}', None, None),
                ("bad row", '{"r": 3}', "{not json", None),
                ("empty output", "", None, None),
            ]
            + [(f"prompt {i}", '{"r": 0}', "{}", "{}") for i in range(8)],
        )
        info = await FineTuningManager().prepare_dataset(db, str(tmp_path / "out"))
        assert info["total_examples"] == 10
        assert info["training_examples"] == 9
        assert info["validation_examples"] == 1
        train = [json.loads(line) for line in open(info["training_file"])]
        val = [json.loads(line) for line in open(info["validation_file"])]
        messages = {e["messages"][1]["content"]: e["messages"][0]["content"] for e in train + val}
        assert messages["Say hi"] == "You are a bot."
        assert messages["plain prompt"] == "You are a helpful assistant."
        assert "bad row" not in messages

    async def test_prepare_dataset_with_system_prompt_and_limit(self, tmp_path):
        db = make_program_db(tmp_path / "p.db", [("q", '{"r": 1}', None, None)])
        info = await FineTuningManager().prepare_dataset(
            db, str(tmp_path / "out"), system_prompt="Sys", max_examples=1, validation_split=0
        )
        assert info["validation_file"] is None
        (example,) = [json.loads(line) for line in open(info["training_file"])]
        assert example["messages"][0] == {"role": "system", "content": "Sys"}

    async def test_prepare_dataset_errors(self, tmp_path):
        manager = FineTuningManager()
        empty = make_program_db(tmp_path / "empty.db", [])
        with pytest.raises(FineTuningError, match="No valid examples"):
            await manager.prepare_dataset(empty, str(tmp_path / "out"))
        no_table = tmp_path / "no_table.db"
        sqlite3.connect(no_table).close()
        with pytest.raises(FineTuningError, match="Failed to read from database"):
            await manager.prepare_dataset(str(no_table), str(tmp_path / "out"))


class TestFineTuningWorkflow:
    @pytest.fixture
    def program_db(self, tmp_path):
        return make_program_db(
            tmp_path / "prog.db",
            [(f"prompt {i}", '{"r": 1}', "{}", "{}") for i in range(20)],
        )

    def test_registers_openai_with_key(self):
        workflow = FineTuningWorkflow(api_key="sk-test")
        assert FineTuningProvider.OPENAI in workflow.manager.providers
        assert FineTuningWorkflow().manager.providers == {}

    async def test_waits_for_success(self, program_db, tmp_path):
        workflow = FineTuningWorkflow()
        provider = FakeProvider([JobStatus.SUCCEEDED])
        workflow.manager.register_provider(FineTuningProvider.OPENAI, provider)

        result = await workflow.finetune_from_program(
            program_db,
            output_dir=str(tmp_path / "ft"),
            hyperparameters={"n_epochs": 2},
            suffix="demo",
        )
        assert result["status"] == "succeeded"
        assert result["fine_tuned_model"] == "ft-model"
        assert result["dataset_info"]["total_examples"] == 20
        model_config, _ = provider.created[0]
        assert model_config.provider_config == {"n_epochs": 2}

    async def test_reports_failure(self, program_db, tmp_path):
        workflow = FineTuningWorkflow()
        workflow.manager.register_provider(
            FineTuningProvider.OPENAI, FakeProvider([JobStatus.FAILED])
        )
        result = await workflow.finetune_from_program(program_db, output_dir=str(tmp_path / "ft"))
        assert result["status"] == "failed"
        assert result["error_message"] == "failed"

    async def test_no_wait(self, program_db, tmp_path):
        workflow = FineTuningWorkflow()
        workflow.manager.register_provider(FineTuningProvider.OPENAI, FakeProvider())
        result = await workflow.finetune_from_program(
            program_db, output_dir=str(tmp_path / "ft"), wait_for_completion=False
        )
        assert result["job_id"] == "job-1"
        assert "status" not in result

    async def test_invalid_dataset(self, program_db, tmp_path):
        workflow = FineTuningWorkflow()
        workflow.manager.register_provider(FineTuningProvider.OPENAI, FakeProvider())
        with patch.object(
            DatasetValidator, "validate_jsonl_format", return_value={"invalid_lines": 2}
        ):
            with pytest.raises(FineTuningError, match="2 invalid lines"):
                await workflow.finetune_from_program(program_db, output_dir=str(tmp_path / "ft"))


class TestConvenienceFunctions:
    async def test_openai(self, tmp_path):
        path = write_jsonl(tmp_path / "d.jsonl", [chat_example()] * 10)
        provider = FakeProvider()
        with patch.object(finetuning, "OpenAIFineTuningProvider", MagicMock(return_value=provider)):
            job = await create_openai_fine_tuning_job("sk", "gpt-4o-mini", path, epochs=5)
        assert job.job_id == "job-1"
        model_config, dataset_config = provider.created[0]
        assert model_config.epochs == 5
        assert dataset_config.file_path == path

    async def test_together(self, tmp_path):
        path = write_jsonl(tmp_path / "d.jsonl", [chat_example()] * 5)
        provider = FakeProvider()
        with patch.object(
            finetuning, "TogetherAIFineTuningProvider", MagicMock(return_value=provider)
        ):
            await create_together_fine_tuning_job("tok", "llama", path, lora_rank=16)
        model_config, _ = provider.created[0]
        assert model_config.provider is FineTuningProvider.TOGETHER
        assert model_config.lora_rank == 16
