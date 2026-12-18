"""Tests for the fine-tuning and dataset-validation CLI commands."""

import json
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llmprogram import cli
from llmprogram.finetuning import (
    DatasetConfig,
    FineTuningJob,
    FineTuningProvider,
    JobStatus,
    ModelConfig,
)


def make_job(status: JobStatus, **overrides) -> FineTuningJob:
    values = {
        "job_id": "job-1",
        "provider": FineTuningProvider.OPENAI,
        "model_config": ModelConfig(base_model="gpt-4o-mini", provider=FineTuningProvider.OPENAI),
        "dataset_config": DatasetConfig(file_path=""),
        "status": status,
        "created_at": "1700000000",
    }
    values.update(overrides)
    return FineTuningJob(**values)


def workflow_result(**extra) -> dict:
    result = {
        "job_id": "job-1",
        "provider": "openai",
        "model": "gpt-4o-mini",
        "suffix": None,
        "dataset_info": {"total_examples": 10, "training_examples": 9, "validation_examples": 1},
        "training_stats": {"valid_lines": 9, "avg_tokens": 12.5},
    }
    result.update(extra)
    return result


START_DEFAULTS = {
    "db_path": "prog.db",
    "model": "gpt-4o-mini",
    "output_dir": "out",
    "system_prompt": None,
    "max_examples": None,
    "n_epochs": 3,
    "batch_size": 4,
    "learning_rate": 0.5,
    "suffix": None,
    "wait": True,
    "provider": "openai",
    "method": "supervised_fine_tuning",
    "api_key": "sk-test",
}


@pytest.fixture
def workflow():
    instance = MagicMock()
    instance.finetune_from_program = AsyncMock(
        return_value=workflow_result(fine_tuned_model="ft:model", status="succeeded")
    )
    with patch.object(cli, "FineTuningWorkflow", return_value=instance) as cls:
        cls.instance = instance
        yield cls


@pytest.fixture
def manager():
    instance = MagicMock()
    instance.get_job_status = AsyncMock()
    instance.list_jobs = AsyncMock(return_value=[])
    instance.cancel_job = AsyncMock(return_value=True)
    with (
        patch.object(cli, "FineTuningManager", return_value=instance),
        patch.object(cli, "OpenAIFineTuningProvider") as openai_cls,
        patch.object(cli, "TogetherAIFineTuningProvider") as together_cls,
    ):
        instance.openai_cls = openai_cls
        instance.together_cls = together_cls
        yield instance


class TestFinetuneStart:
    async def test_openai_completed(self, workflow, capsys):
        await cli.finetune_start(**START_DEFAULTS)

        kwargs = workflow.instance.finetune_from_program.await_args.kwargs
        assert kwargs["hyperparameters"] == {
            "n_epochs": 3,
            "batch_size": 4,
            "learning_rate_multiplier": 0.5,
        }
        assert kwargs["provider"] is FineTuningProvider.OPENAI
        assert kwargs["wait_for_completion"] is True
        out = capsys.readouterr().out
        assert "Model ID: ft:model" in out
        assert "Average tokens per example: 12.5" in out

    async def test_together_in_progress(self, workflow, capsys):
        workflow.instance.finetune_from_program.return_value = workflow_result()
        with patch.object(cli, "TogetherAIFineTuningProvider") as together_cls:
            await cli.finetune_start(**{**START_DEFAULTS, "provider": "together", "n_epochs": None})

        together_cls.assert_called_once_with("sk-test")
        workflow.instance.manager.register_provider.assert_called_once_with(
            FineTuningProvider.TOGETHER, together_cls.return_value
        )
        kwargs = workflow.instance.finetune_from_program.await_args.kwargs
        assert kwargs["hyperparameters"] == {"batch_size": 4, "learning_rate": 0.5}
        assert "Job Status: In Progress" in capsys.readouterr().out

    async def test_no_hyperparameters(self, workflow):
        await cli.finetune_start(
            **{**START_DEFAULTS, "n_epochs": None, "batch_size": None, "learning_rate": None}
        )
        kwargs = workflow.instance.finetune_from_program.await_args.kwargs
        assert kwargs["hyperparameters"] is None

    async def test_invalid_method_exits(self, workflow, capsys):
        with pytest.raises(SystemExit) as exc:
            await cli.finetune_start(**{**START_DEFAULTS, "method": "magic"})
        assert exc.value.code == 1
        assert "Error" in capsys.readouterr().err
        workflow.instance.finetune_from_program.assert_not_called()


class TestFinetuneStatus:
    @pytest.mark.parametrize(
        ("job", "expected"),
        [
            (
                make_job(JobStatus.SUCCEEDED, model_id="ft:m", completed_at="1700000100"),
                ["Fine-tuned Model: ft:m", "Completed: 1700000100", "completed successfully"],
            ),
            (
                make_job(JobStatus.FAILED, error_message="bad data", download_url="https://x"),
                ["Fine-tuning failed", "Error: bad data", "Download URL: https://x"],
            ),
            (make_job(JobStatus.RUNNING), ["Fine-tuning in progress"]),
        ],
    )
    async def test_status_output(self, manager, capsys, job, expected):
        manager.get_job_status.return_value = job
        await cli.finetune_status("job-1", "openai", "sk-test")
        out = capsys.readouterr().out
        for text in expected:
            assert text in out
        manager.openai_cls.assert_called_once_with("sk-test")

    async def test_together_provider(self, manager):
        manager.get_job_status.return_value = make_job(JobStatus.PENDING)
        await cli.finetune_status("job-1", "together", "tok")
        manager.together_cls.assert_called_once_with("tok")

    async def test_error_exits(self, manager):
        manager.get_job_status.side_effect = ValueError("Provider cohere not registered")
        with pytest.raises(SystemExit):
            await cli.finetune_status("job-1", "cohere", "key")


class TestFinetuneListAndCancel:
    async def test_list_empty(self, manager, capsys):
        await cli.finetune_list("openai", "sk-test")
        assert "No fine-tuning jobs found for openai." in capsys.readouterr().out

    async def test_list_jobs(self, manager, capsys):
        manager.list_jobs.return_value = [
            make_job(JobStatus.SUCCEEDED, model_id="ft:m"),
            make_job(JobStatus.RUNNING, job_id="job-2"),
        ]
        await cli.finetune_list("together", "tok")
        out = capsys.readouterr().out
        assert "ft:m" in out
        assert "In progress" in out
        manager.together_cls.assert_called_once_with("tok")

    async def test_list_error_exits(self, manager):
        manager.list_jobs.side_effect = RuntimeError("down")
        with pytest.raises(SystemExit):
            await cli.finetune_list("openai", "sk-test")

    @pytest.mark.parametrize(
        ("provider", "success", "text"),
        [("openai", True, "Cancelled"), ("together", False, "Failed to cancel")],
    )
    async def test_cancel(self, manager, capsys, provider, success, text):
        manager.cancel_job.return_value = success
        await cli.finetune_cancel("job-1", provider, "key")
        assert text in capsys.readouterr().out

    async def test_cancel_error_exits(self, manager):
        manager.cancel_job.side_effect = RuntimeError("down")
        with pytest.raises(SystemExit):
            await cli.finetune_cancel("job-1", "openai", "key")


class TestValidateDatasetCommand:
    def test_valid_dataset(self, tmp_path, capsys):
        path = tmp_path / "d.jsonl"
        example = {"messages": [{"role": "user", "content": "hi"}]}
        path.write_text("\n".join(json.dumps(example) for _ in range(3)) + "\n")
        cli.validate_dataset(str(path))
        out = capsys.readouterr().out
        assert "Valid lines: 3" in out
        assert "Dataset validation passed" in out

    def test_errors_and_warnings_are_truncated(self, tmp_path, capsys):
        path = tmp_path / "d.jsonl"
        legacy = json.dumps({"instruction": "q", "output": "a"})
        path.write_text("\n".join([legacy] * 6 + ["{bad"] * 6) + "\n")
        cli.validate_dataset(str(path))
        out = capsys.readouterr().out
        assert "Warnings (6)" in out
        assert "Errors (6)" in out
        assert out.count("... and 1 more") == 2
        assert "Fix these errors" in out

    def test_missing_file_exits(self, tmp_path):
        with pytest.raises(SystemExit):
            cli.validate_dataset(str(tmp_path / "missing.jsonl"))


class TestFinetuneMain:
    @pytest.mark.parametrize("command", ["start", "status", "list", "cancel"])
    def test_requires_api_key(self, monkeypatch, capsys, command):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        argv = {
            "start": ["finetune", "start", "prog.db"],
            "status": ["finetune", "status", "job-1"],
            "list": ["finetune", "list"],
            "cancel": ["finetune", "cancel", "job-1"],
        }[command]
        monkeypatch.setattr(sys, "argv", ["llmprogram", *argv])
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 1
        assert "API key required for openai" in capsys.readouterr().err

    def test_start_uses_env_key(self, monkeypatch):
        monkeypatch.setenv("TOGETHER_API_KEY", "tok-env")
        monkeypatch.setattr(
            sys,
            "argv",
            ["llmprogram", "finetune", "start", "prog.db", "--provider", "together", "--no-wait"],
        )
        with patch.object(cli, "finetune_start", AsyncMock()) as start:
            cli.main()
        args = start.await_args.args
        assert args[0] == "prog.db"
        assert args[9] is False  # wait
        assert args[10] == "together"
        assert args[12] == "tok-env"

    @pytest.mark.parametrize(
        ("argv", "target", "expected"),
        [
            (["finetune", "status", "job-1"], "finetune_status", ("job-1", "openai", "sk-env")),
            (
                ["finetune", "list", "--provider", "together"],
                "finetune_list",
                ("together", "tok-env"),
            ),
            (
                ["finetune", "cancel", "job-1", "--api-key", "explicit"],
                "finetune_cancel",
                ("job-1", "openai", "explicit"),
            ),
        ],
    )
    def test_dispatch(self, monkeypatch, argv, target, expected):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
        monkeypatch.setenv("TOGETHER_API_KEY", "tok-env")
        monkeypatch.setattr(sys, "argv", ["llmprogram", *argv])
        with patch.object(cli, target, AsyncMock()) as command:
            cli.main()
        assert command.await_args.args == expected

    def test_finetune_without_subcommand_prints_help(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["llmprogram", "finetune"])
        cli.main()
        assert "start" in capsys.readouterr().out

    def test_validate_dataset_dispatch(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["llmprogram", "validate-dataset", "d.jsonl"])
        with patch.object(cli, "validate_dataset") as validate:
            cli.main()
        validate.assert_called_once_with("d.jsonl")
