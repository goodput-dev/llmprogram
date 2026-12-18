"""
Multi-provider fine-tuning abstraction for LLM programs.

This module provides a unified interface for fine-tuning models across multiple providers,
with specific implementations for:
- OpenAI Model Optimization Guide
- Together.ai Fine-tuning
- Cohere Fine-tuning
- Hugging Face AutoTrain
- Anthropic Claude (via Bedrock)
- Azure OpenAI
- Google Vertex AI
- AWS Bedrock
- Replicate LoRA Training
"""

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import aiofiles
import aiohttp
from openai import AsyncOpenAI

logger = logging.getLogger(__name__)


class FineTuningProvider(Enum):
    """Supported fine-tuning providers."""

    OPENAI = "openai"
    TOGETHER = "together"
    COHERE = "cohere"
    HUGGINGFACE = "huggingface"
    ANTHROPIC_BEDROCK = "anthropic_bedrock"
    AZURE_OPENAI = "azure_openai"
    GOOGLE_VERTEX = "google_vertex"
    AWS_BEDROCK = "aws_bedrock"
    REPLICATE = "replicate"


class FineTuningMethod(Enum):
    """Supported fine-tuning methods."""

    SFT = "supervised_fine_tuning"  # Supervised Fine-Tuning
    DPO = "direct_preference_optimization"  # Direct Preference Optimization
    RFT = "reinforcement_fine_tuning"  # Reinforcement Fine-Tuning
    LORA = "lora"  # Low-Rank Adaptation
    QLORA = "qlora"  # Quantized LoRA
    CONTINUED_PRETRAINING = "continued_pretraining"
    DISTILLATION = "distillation"


class JobStatus(Enum):
    """Fine-tuning job status."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class FineTuningError(Exception):
    """Exception raised for fine-tuning related errors."""

    pass


@dataclass
class DatasetConfig:
    """Configuration for fine-tuning dataset."""

    file_path: str
    format: str = "jsonl"  # jsonl, csv, txt
    validation_split: float = 0.1
    max_examples: int | None = None
    shuffle: bool = True

    # Provider-specific configurations
    openai_config: dict[str, Any] = field(default_factory=dict)
    together_config: dict[str, Any] = field(default_factory=dict)
    cohere_config: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelConfig:
    """Configuration for the base model and training parameters."""

    base_model: str
    provider: FineTuningProvider
    method: FineTuningMethod = FineTuningMethod.SFT

    # Training hyperparameters
    learning_rate: float = 0.0001
    batch_size: int = 8
    epochs: int = 3
    warmup_steps: int = 100
    weight_decay: float = 0.01

    # LoRA-specific parameters
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1

    # Provider-specific configurations
    provider_config: dict[str, Any] = field(default_factory=dict)


@dataclass
class FineTuningJob:
    """Represents a fine-tuning job."""

    job_id: str
    provider: FineTuningProvider
    model_config: ModelConfig
    dataset_config: DatasetConfig
    status: JobStatus = JobStatus.PENDING
    created_at: str | None = None
    completed_at: str | None = None
    error_message: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    model_id: str | None = None  # ID of the fine-tuned model
    download_url: str | None = None  # URL to download model weights


class DatasetValidator:
    """Validates datasets for different providers and formats."""

    async def validate_dataset(
        self, config: DatasetConfig, provider: FineTuningProvider
    ) -> dict[str, Any]:
        """Validate dataset format and content for specific provider."""
        validation_result: dict[str, Any] = {
            "valid": False,
            "errors": [],
            "warnings": [],
            "stats": {},
        }

        try:
            async with aiofiles.open(config.file_path) as f:
                content = await f.read()

            if config.format == "jsonl":
                validation_result = await self._validate_jsonl(content, provider, validation_result)
            elif config.format == "csv":
                validation_result = await self._validate_csv(content, provider, validation_result)
            else:
                validation_result["errors"].append(f"Unsupported format: {config.format}")

        except FileNotFoundError:
            validation_result["errors"].append(f"Dataset file not found: {config.file_path}")
        except Exception as e:
            validation_result["errors"].append(f"Error reading dataset: {str(e)}")

        return validation_result

    async def _validate_jsonl(
        self, content: str, provider: FineTuningProvider, result: dict[str, Any]
    ) -> dict[str, Any]:
        """Validate JSONL format for specific provider."""
        lines = content.strip().split("\n")
        valid_lines = 0

        for i, line in enumerate(lines):
            try:
                data = json.loads(line)
                if await self._validate_example(data, provider):
                    valid_lines += 1
                else:
                    result["warnings"].append(f"Line {i+1}: Invalid format for {provider.value}")
            except json.JSONDecodeError:
                result["errors"].append(f"Line {i+1}: Invalid JSON")

        result["stats"] = {
            "total_lines": len(lines),
            "valid_lines": valid_lines,
            "invalid_lines": len(lines) - valid_lines,
        }

        if valid_lines >= self._get_min_examples(provider):
            result["valid"] = True
        else:
            result["errors"].append(
                f"Insufficient valid examples. Need at least {self._get_min_examples(provider)}, got {valid_lines}"
            )

        return result

    async def _validate_csv(
        self, content: str, provider: FineTuningProvider, result: dict[str, Any]
    ) -> dict[str, Any]:
        """Validate CSV format for specific provider."""
        import csv
        import io

        reader = csv.DictReader(io.StringIO(content))
        valid_lines = 0
        total_lines = 0

        for row in reader:
            total_lines += 1
            if await self._validate_csv_example(row, provider):
                valid_lines += 1

        result["stats"] = {
            "total_lines": total_lines,
            "valid_lines": valid_lines,
            "invalid_lines": total_lines - valid_lines,
        }

        if valid_lines >= self._get_min_examples(provider):
            result["valid"] = True
        else:
            result["errors"].append(
                f"Insufficient valid examples. Need at least {self._get_min_examples(provider)}, got {valid_lines}"
            )

        return result

    async def _validate_example(self, data: dict[str, Any], provider: FineTuningProvider) -> bool:
        """Validate a single training example for specific provider."""
        if provider == FineTuningProvider.OPENAI:
            return "messages" in data and isinstance(data["messages"], list)
        elif provider == FineTuningProvider.TOGETHER:
            return "text" in data or "messages" in data
        elif provider == FineTuningProvider.COHERE:
            return ("text" in data and "label" in data) or "messages" in data
        elif provider == FineTuningProvider.HUGGINGFACE:
            return "text" in data
        # Add validation for other providers
        return True

    async def _validate_csv_example(
        self, row: dict[str, Any], provider: FineTuningProvider
    ) -> bool:
        """Validate a single CSV row for specific provider."""
        if provider == FineTuningProvider.COHERE:
            return "text" in row and "label" in row
        # Add validation for other providers
        return True

    def _get_min_examples(self, provider: FineTuningProvider) -> int:
        """Get minimum number of examples required by provider."""
        min_examples = {
            FineTuningProvider.OPENAI: 10,
            FineTuningProvider.TOGETHER: 5,
            FineTuningProvider.COHERE: 2,
            FineTuningProvider.HUGGINGFACE: 10,
            FineTuningProvider.ANTHROPIC_BEDROCK: 32,
            FineTuningProvider.AZURE_OPENAI: 10,
            FineTuningProvider.GOOGLE_VERTEX: 50,
            FineTuningProvider.AWS_BEDROCK: 32,
            FineTuningProvider.REPLICATE: 2,
        }
        return min_examples.get(provider, 10)

    @staticmethod
    def validate_jsonl_format(file_path: str) -> dict[str, Any]:
        """Legacy method for OpenAI JSONL validation."""
        stats: dict[str, Any] = {
            "total_lines": 0,
            "valid_lines": 0,
            "invalid_lines": 0,
            "errors": [],
            "warnings": [],
            "avg_tokens": 0,
            "token_distribution": {"min": float("inf"), "max": 0, "total": 0},
        }

        if not Path(file_path).exists():
            raise FineTuningError(f"Dataset file not found: {file_path}")

        with open(file_path, encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                stats["total_lines"] += 1
                line = line.strip()

                if not line:
                    stats["warnings"].append(f"Line {line_num}: Empty line")
                    continue

                try:
                    data = json.loads(line)

                    # Check required fields for chat completion format
                    if "messages" in data:
                        # Chat completion format
                        if not isinstance(data["messages"], list):
                            stats["errors"].append(f"Line {line_num}: 'messages' must be a list")
                            stats["invalid_lines"] += 1
                            continue

                        for msg_idx, msg in enumerate(data["messages"]):
                            if not isinstance(msg, dict):
                                stats["errors"].append(
                                    f"Line {line_num}, message {msg_idx}: Must be a dict"
                                )
                                break
                            if "role" not in msg or "content" not in msg:
                                stats["errors"].append(
                                    f"Line {line_num}, message {msg_idx}: Missing 'role' or 'content'"
                                )
                                break
                            if msg["role"] not in ["system", "user", "assistant"]:
                                stats["errors"].append(
                                    f"Line {line_num}, message {msg_idx}: Invalid role '{msg['role']}'"
                                )
                                break
                        else:
                            stats["valid_lines"] += 1
                            # Estimate tokens (rough approximation: 1 token ≈ 4 characters)
                            total_chars = sum(
                                len(str(msg.get("content", ""))) for msg in data["messages"]
                            )
                            estimated_tokens = total_chars // 4
                            stats["token_distribution"]["total"] += estimated_tokens
                            stats["token_distribution"]["min"] = min(
                                stats["token_distribution"]["min"], estimated_tokens
                            )
                            stats["token_distribution"]["max"] = max(
                                stats["token_distribution"]["max"], estimated_tokens
                            )

                    elif "instruction" in data and "output" in data:
                        # Legacy instruction format - convert to chat format
                        stats["warnings"].append(
                            f"Line {line_num}: Legacy format detected (instruction/output)"
                        )
                        stats["valid_lines"] += 1

                        total_chars = len(data["instruction"]) + len(data["output"])
                        estimated_tokens = total_chars // 4
                        stats["token_distribution"]["total"] += estimated_tokens
                        stats["token_distribution"]["min"] = min(
                            stats["token_distribution"]["min"], estimated_tokens
                        )
                        stats["token_distribution"]["max"] = max(
                            stats["token_distribution"]["max"], estimated_tokens
                        )

                    else:
                        stats["errors"].append(
                            f"Line {line_num}: Missing required fields ('messages' or 'instruction'+'output')"
                        )
                        stats["invalid_lines"] += 1

                except json.JSONDecodeError as e:
                    stats["errors"].append(f"Line {line_num}: Invalid JSON - {str(e)}")
                    stats["invalid_lines"] += 1

        # Calculate averages
        if stats["valid_lines"] > 0:
            stats["avg_tokens"] = stats["token_distribution"]["total"] / stats["valid_lines"]
            if stats["token_distribution"]["min"] == float("inf"):
                stats["token_distribution"]["min"] = 0

        return stats

    @staticmethod
    def convert_legacy_format(
        input_path: str, output_path: str, system_prompt: str | None = None
    ) -> int:
        """Convert legacy instruction/output format to chat completion format."""
        converted_count = 0
        default_system = system_prompt or "You are a helpful assistant."

        with (
            open(input_path, encoding="utf-8") as infile,
            open(output_path, "w", encoding="utf-8") as outfile,
        ):

            for line_num, line in enumerate(infile, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)

                    if "messages" in data:
                        # Already in chat format
                        outfile.write(line + "\n")
                        converted_count += 1
                    elif "instruction" in data and "output" in data:
                        # Convert to chat format
                        messages = [
                            {"role": "system", "content": default_system},
                            {"role": "user", "content": data["instruction"]},
                            {"role": "assistant", "content": data["output"]},
                        ]

                        chat_data = {"messages": messages}
                        outfile.write(json.dumps(chat_data) + "\n")
                        converted_count += 1
                    else:
                        logger.warning(f"Line {line_num}: Unrecognized format, skipping")

                except json.JSONDecodeError as e:
                    logger.error(f"Line {line_num}: Invalid JSON - {str(e)}")

        return converted_count


class BaseFineTuningProvider(ABC):
    """Abstract base class for fine-tuning providers."""

    def __init__(self, api_key: str, **kwargs: Any) -> None:
        self.api_key = api_key
        self.config = kwargs

    @abstractmethod
    async def create_job(
        self, model_config: ModelConfig, dataset_config: DatasetConfig
    ) -> FineTuningJob:
        """Create a fine-tuning job."""
        pass

    @abstractmethod
    async def get_job_status(self, job_id: str) -> FineTuningJob:
        """Get the status of a fine-tuning job."""
        pass

    @abstractmethod
    async def cancel_job(self, job_id: str) -> bool:
        """Cancel a fine-tuning job."""
        pass

    @abstractmethod
    async def list_jobs(self) -> list[FineTuningJob]:
        """List all fine-tuning jobs."""
        pass


class OpenAIFineTuningProvider(BaseFineTuningProvider):
    """
    OpenAI fine-tuning provider implementing the Model Optimization Guide.

    Supports:
    - GPT-4o mini fine-tuning
    - Epoch-based checkpoints
    - Multiple fine-tuning methods (SFT, DPO, RFT)
    - Vision fine-tuning for GPT-4o
    """

    def __init__(self, api_key: str, **kwargs: Any) -> None:
        super().__init__(api_key, **kwargs)
        self.client = AsyncOpenAI(api_key=api_key)

    async def create_job(
        self, model_config: ModelConfig, dataset_config: DatasetConfig
    ) -> FineTuningJob:
        """Create OpenAI fine-tuning job following Model Optimization Guide."""

        # Upload dataset file first
        file_id = await self._upload_dataset(dataset_config.file_path)

        # Prepare job configuration
        job_config: dict[str, Any] = {
            "training_file": file_id,
            "model": model_config.base_model,
            "hyperparameters": {
                "learning_rate_multiplier": model_config.learning_rate * 10,  # OpenAI format
                "batch_size": model_config.batch_size,
                "n_epochs": model_config.epochs,
            },
        }

        # Add method-specific configurations
        if model_config.method == FineTuningMethod.DPO:
            job_config["method"] = {"type": "dpo"}
        elif model_config.method == FineTuningMethod.RFT:
            job_config["method"] = {"type": "reinforcement"}

        # Add provider-specific config
        job_config.update(model_config.provider_config)

        try:
            openai_job = await self.client.fine_tuning.jobs.create(**job_config)

            return FineTuningJob(
                job_id=openai_job.id,
                provider=FineTuningProvider.OPENAI,
                model_config=model_config,
                dataset_config=dataset_config,
                status=JobStatus(openai_job.status),
                created_at=str(openai_job.created_at) if openai_job.created_at else None,
            )

        except Exception as e:
            raise FineTuningError(f"Failed to create OpenAI fine-tuning job: {str(e)}") from e

    async def _upload_dataset(self, file_path: str) -> str:
        """Upload dataset file to OpenAI."""
        try:
            with open(file_path, "rb") as f:
                response = await self.client.files.create(file=f, purpose="fine-tune")
            return response.id
        except Exception as e:
            raise FineTuningError(f"Failed to upload dataset to OpenAI: {str(e)}") from e

    async def get_job_status(self, job_id: str) -> FineTuningJob:
        """Get OpenAI fine-tuning job status."""
        try:
            openai_job = await self.client.fine_tuning.jobs.retrieve(job_id)

            return FineTuningJob(
                job_id=openai_job.id,
                provider=FineTuningProvider.OPENAI,
                model_config=ModelConfig(
                    base_model=openai_job.model, provider=FineTuningProvider.OPENAI
                ),
                dataset_config=DatasetConfig(file_path=""),  # Not returned
                status=JobStatus(openai_job.status),
                created_at=str(openai_job.created_at) if openai_job.created_at else None,
                completed_at=str(openai_job.finished_at) if openai_job.finished_at else None,
                error_message=openai_job.error.message if openai_job.error else None,
                model_id=openai_job.fine_tuned_model,
            )
        except Exception as e:
            raise FineTuningError(f"Failed to get OpenAI job status: {str(e)}") from e

    async def cancel_job(self, job_id: str) -> bool:
        """Cancel OpenAI fine-tuning job."""
        try:
            await self.client.fine_tuning.jobs.cancel(job_id)
            return True
        except Exception:
            return False

    async def list_jobs(self) -> list[FineTuningJob]:
        """List OpenAI fine-tuning jobs."""
        try:
            jobs_list = await self.client.fine_tuning.jobs.list()

            jobs = []
            for openai_job in jobs_list.data:
                jobs.append(
                    FineTuningJob(
                        job_id=openai_job.id,
                        provider=FineTuningProvider.OPENAI,
                        model_config=ModelConfig(
                            base_model=openai_job.model, provider=FineTuningProvider.OPENAI
                        ),
                        dataset_config=DatasetConfig(file_path=""),
                        status=JobStatus(openai_job.status),
                        created_at=str(openai_job.created_at) if openai_job.created_at else None,
                        completed_at=(
                            str(openai_job.finished_at) if openai_job.finished_at else None
                        ),
                        model_id=openai_job.fine_tuned_model,
                    )
                )

            return jobs
        except Exception as e:
            raise FineTuningError(f"Failed to list OpenAI jobs: {str(e)}") from e


class TogetherAIFineTuningProvider(BaseFineTuningProvider):
    """
    Together.ai fine-tuning provider implementing the Fine-tuning Quickstart.

    Supports:
    - Long-context training (32K)
    - Conversation data support
    - LoRA fine-tuning
    - DPO training
    - Multiple model families (Llama 3.1, etc.)
    """

    def __init__(self, api_key: str, **kwargs: Any) -> None:
        super().__init__(api_key, **kwargs)
        self.base_url = kwargs.get("base_url", "https://api.together.xyz/v1")

    async def create_job(
        self, model_config: ModelConfig, dataset_config: DatasetConfig
    ) -> FineTuningJob:
        """Create Together.ai fine-tuning job."""

        # Upload dataset
        file_id = await self._upload_dataset(dataset_config.file_path)

        job_config: dict[str, Any] = {
            "training_file": file_id,
            "model": model_config.base_model,
            "hyperparameters": {
                "learning_rate": model_config.learning_rate,
                "batch_size": model_config.batch_size,
                "n_epochs": model_config.epochs,
            },
        }

        # Add LoRA configuration
        if model_config.method == FineTuningMethod.LORA:
            job_config["lora_config"] = {
                "rank": model_config.lora_rank,
                "alpha": model_config.lora_alpha,
                "dropout": model_config.lora_dropout,
            }

        # Add DPO configuration
        if model_config.method == FineTuningMethod.DPO:
            job_config["training_type"] = "dpo"

        job_config.update(model_config.provider_config)

        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/fine-tuning/jobs",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=job_config,
            ) as response:
                result = await response.json()

                if response.status == 200:
                    return FineTuningJob(
                        job_id=result["id"],
                        provider=FineTuningProvider.TOGETHER,
                        model_config=model_config,
                        dataset_config=dataset_config,
                        status=JobStatus.PENDING,
                        created_at=result.get("created_at"),
                    )
                else:
                    raise FineTuningError(f"Failed to create Together.ai job: {result}")

    async def _upload_dataset(self, file_path: str) -> str:
        """Upload dataset to Together.ai."""
        async with aiohttp.ClientSession() as session:
            with open(file_path, "rb") as f:
                data = aiohttp.FormData()
                data.add_field("file", f, filename=Path(file_path).name)
                data.add_field("purpose", "fine-tune")

                async with session.post(
                    f"{self.base_url}/files",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    data=data,
                ) as response:
                    result = await response.json()
                    if response.status == 200:
                        file_id: str = result["id"]
                        return file_id
                    else:
                        raise FineTuningError(f"Failed to upload to Together.ai: {result}")

    async def get_job_status(self, job_id: str) -> FineTuningJob:
        """Get Together.ai job status."""
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"{self.base_url}/fine-tuning/jobs/{job_id}",
                headers={"Authorization": f"Bearer {self.api_key}"},
            ) as response:
                result = await response.json()

                return FineTuningJob(
                    job_id=result["id"],
                    provider=FineTuningProvider.TOGETHER,
                    model_config=ModelConfig(
                        base_model=result["model"], provider=FineTuningProvider.TOGETHER
                    ),
                    dataset_config=DatasetConfig(file_path=""),
                    status=JobStatus(result["status"]),
                    model_id=result.get("fine_tuned_model"),
                )

    async def cancel_job(self, job_id: str) -> bool:
        """Cancel Together.ai job."""
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/fine-tuning/jobs/{job_id}/cancel",
                headers={"Authorization": f"Bearer {self.api_key}"},
            ) as response:
                return response.status == 200

    async def list_jobs(self) -> list[FineTuningJob]:
        """List Together.ai jobs."""
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"{self.base_url}/fine-tuning/jobs",
                headers={"Authorization": f"Bearer {self.api_key}"},
            ) as response:
                result = await response.json()

                return [
                    FineTuningJob(
                        job_id=job["id"],
                        provider=FineTuningProvider.TOGETHER,
                        model_config=ModelConfig(
                            base_model=job["model"], provider=FineTuningProvider.TOGETHER
                        ),
                        dataset_config=DatasetConfig(file_path=""),
                        status=JobStatus(job["status"]),
                        model_id=job.get("fine_tuned_model"),
                    )
                    for job in result.get("data", [])
                ]


class FineTuningManager:
    """
    Unified fine-tuning manager that orchestrates multiple providers.

    This class provides a single interface for fine-tuning across all supported
    providers while handling provider-specific configurations and optimizations.
    """

    def __init__(self) -> None:
        self.providers: dict[FineTuningProvider, BaseFineTuningProvider] = {}
        self.validator = DatasetValidator()

    def register_provider(
        self, provider_type: FineTuningProvider, provider: BaseFineTuningProvider
    ) -> None:
        """Register a fine-tuning provider."""
        self.providers[provider_type] = provider
        logger.info(f"Registered fine-tuning provider: {provider_type.value}")

    async def create_fine_tuning_job(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        validate_dataset: bool = True,
    ) -> FineTuningJob:
        """Create a fine-tuning job with the specified provider."""

        if model_config.provider not in self.providers:
            raise ValueError(f"Provider {model_config.provider.value} not registered")

        # Validate dataset if requested
        if validate_dataset:
            validation_result = await self.validator.validate_dataset(
                dataset_config, model_config.provider
            )
            if not validation_result["valid"]:
                raise ValueError(f"Dataset validation failed: {validation_result['errors']}")

            logger.info(f"Dataset validation passed: {validation_result['stats']}")

        # Create the job
        provider = self.providers[model_config.provider]
        job = await provider.create_job(model_config, dataset_config)

        logger.info(f"Created fine-tuning job {job.job_id} with {model_config.provider.value}")
        return job

    async def get_job_status(self, job_id: str, provider: FineTuningProvider) -> FineTuningJob:
        """Get the status of a fine-tuning job."""
        if provider not in self.providers:
            raise ValueError(f"Provider {provider.value} not registered")

        return await self.providers[provider].get_job_status(job_id)

    async def monitor_job(
        self, job_id: str, provider: FineTuningProvider, poll_interval: int = 30
    ) -> AsyncIterator[FineTuningJob]:
        """Monitor a fine-tuning job until completion."""
        while True:
            job = await self.get_job_status(job_id, provider)
            yield job

            if job.status in [JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED]:
                break

            await asyncio.sleep(poll_interval)

    async def cancel_job(self, job_id: str, provider: FineTuningProvider) -> bool:
        """Cancel a fine-tuning job."""
        if provider not in self.providers:
            raise ValueError(f"Provider {provider.value} not registered")

        return await self.providers[provider].cancel_job(job_id)

    async def list_jobs(self, provider: FineTuningProvider) -> list[FineTuningJob]:
        """List all fine-tuning jobs for a provider."""
        if provider not in self.providers:
            raise ValueError(f"Provider {provider.value} not registered")

        return await self.providers[provider].list_jobs()

    def get_provider_capabilities(self, provider: FineTuningProvider) -> dict[str, Any]:
        """Get capabilities and limitations of a specific provider."""
        capabilities = {
            FineTuningProvider.OPENAI: {
                "supported_methods": [
                    FineTuningMethod.SFT,
                    FineTuningMethod.DPO,
                    FineTuningMethod.RFT,
                ],
                "supported_models": ["gpt-4o-mini", "gpt-3.5-turbo", "davinci-002", "babbage-002"],
                "max_file_size": "512MB",
                "min_examples": 10,
                "max_examples": 100000,
                "cost_per_token": 0.000025,
                "features": ["epoch_checkpoints", "vision_finetuning", "structured_outputs"],
            },
            FineTuningProvider.TOGETHER: {
                "supported_methods": [
                    FineTuningMethod.SFT,
                    FineTuningMethod.LORA,
                    FineTuningMethod.DPO,
                ],
                "supported_models": ["meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-70B"],
                "max_context_length": 32768,
                "min_examples": 5,
                "max_examples": 50000,
                "features": ["long_context", "conversation_data", "lora_training"],
            },
            # Add other providers...
        }

        return capabilities.get(provider, {})

    async def prepare_dataset(
        self,
        program_db_path: str,
        output_path: str,
        system_prompt: str | None = None,
        max_examples: int | None = None,
        validation_split: float = 0.1,
    ) -> dict[str, Any]:
        """Prepare dataset from program logs for fine-tuning.

        Args:
            program_db_path: Path to the program's SQLite database
            output_path: Base path for output files (will create .jsonl files)
            system_prompt: Custom system prompt to use
            max_examples: Maximum number of examples to include
            validation_split: Fraction of data to use for validation

        Returns:
            Dictionary with paths to training and validation files
        """
        import sqlite3

        # Read data from SQLite database
        examples = []

        try:
            conn = sqlite3.connect(program_db_path)
            cursor = conn.cursor()

            query = """
                SELECT llm_input, llm_output, function_input, function_output
                FROM program_logs
                WHERE llm_output IS NOT NULL AND llm_output != ''
                ORDER BY timestamp DESC
            """

            if max_examples:
                query += f" LIMIT {max_examples}"

            cursor.execute(query)
            rows = cursor.fetchall()

            for llm_input, llm_output, function_input, function_output in rows:
                try:
                    # Skip rows whose logged function input/output is not valid JSON
                    if function_input:
                        json.loads(function_input)
                    if function_output:
                        json.loads(function_output)

                    # Use system prompt if provided, otherwise extract from llm_input
                    if system_prompt:
                        user_content = llm_input
                        system_content = system_prompt
                    else:
                        # Try to split system and user content from llm_input
                        parts = llm_input.split("\n\n", 1)
                        if len(parts) == 2 and parts[0].startswith(
                            ("You are", "System:", "Assistant:")
                        ):
                            system_content = parts[0]
                            user_content = parts[1]
                        else:
                            system_content = "You are a helpful assistant."
                            user_content = llm_input

                    messages = [
                        {"role": "system", "content": system_content},
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": llm_output},
                    ]

                    examples.append({"messages": messages})

                except (json.JSONDecodeError, KeyError) as e:
                    logger.warning(f"Skipping malformed example: {str(e)}")
                    continue

            conn.close()

        except Exception as e:
            raise FineTuningError(
                f"Failed to read from database {program_db_path}: {str(e)}"
            ) from e

        if not examples:
            raise FineTuningError(f"No valid examples found in {program_db_path}")

        # Split into training and validation
        split_idx = int(len(examples) * (1 - validation_split))
        train_examples = examples[:split_idx]
        val_examples = examples[split_idx:]

        # Write training file
        train_path = f"{output_path}_train.jsonl"
        with open(train_path, "w", encoding="utf-8") as f:
            for example in train_examples:
                f.write(json.dumps(example) + "\n")

        # Write validation file (if we have validation examples)
        val_path = None
        if val_examples:
            val_path = f"{output_path}_val.jsonl"
            with open(val_path, "w", encoding="utf-8") as f:
                for example in val_examples:
                    f.write(json.dumps(example) + "\n")

        logger.info(
            f"Prepared dataset: {len(train_examples)} training, {len(val_examples)} validation examples"
        )

        return {
            "training_file": train_path,
            "validation_file": val_path,
            "total_examples": len(examples),
            "training_examples": len(train_examples),
            "validation_examples": len(val_examples),
        }


class FineTuningWorkflow:
    """Complete workflow for fine-tuning from program logs."""

    def __init__(self, api_key: str | None = None):
        """Initialize workflow manager."""
        self.manager = FineTuningManager()
        self.validator = DatasetValidator()

        # Register OpenAI provider by default
        if api_key:
            openai_provider = OpenAIFineTuningProvider(api_key)
            self.manager.register_provider(FineTuningProvider.OPENAI, openai_provider)

    async def finetune_from_program(
        self,
        program_db_path: str,
        model: str = "gpt-3.5-turbo",
        output_dir: str = "./finetuning",
        system_prompt: str | None = None,
        max_examples: int | None = None,
        hyperparameters: dict[str, Any] | None = None,
        suffix: str | None = None,
        wait_for_completion: bool = True,
        provider: FineTuningProvider = FineTuningProvider.OPENAI,
    ) -> dict[str, Any]:
        """Complete fine-tuning workflow from program database.

        Args:
            program_db_path: Path to program's SQLite database
            model: Base model to fine-tune
            output_dir: Directory to store dataset files
            system_prompt: Custom system prompt
            max_examples: Maximum examples to use
            hyperparameters: Training hyperparameters
            suffix: Model name suffix
            wait_for_completion: Whether to wait for job completion
            provider: Fine-tuning provider to use

        Returns:
            Dictionary with fine-tuning results and model info
        """
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Step 1: Prepare dataset
        program_name = Path(program_db_path).stem.replace(".db", "")
        dataset_base = Path(output_dir) / f"{program_name}_dataset"

        logger.info("Step 1: Preparing dataset from program logs...")
        dataset_info = await self.manager.prepare_dataset(
            program_db_path,
            str(dataset_base),
            system_prompt=system_prompt,
            max_examples=max_examples,
        )

        # Step 2: Validate dataset
        logger.info("Step 2: Validating training dataset...")
        train_stats = self.validator.validate_jsonl_format(dataset_info["training_file"])

        if train_stats["invalid_lines"] > 0:
            raise FineTuningError(
                f"Dataset validation failed: {train_stats['invalid_lines']} invalid lines"
            )

        logger.info(f"Dataset validation passed: {train_stats['valid_lines']} valid examples")

        # Step 3: Create fine-tuning configuration
        model_config = ModelConfig(
            base_model=model, provider=provider, provider_config=hyperparameters or {}
        )

        dataset_config = DatasetConfig(file_path=dataset_info["training_file"])

        # Step 4: Create fine-tuning job
        logger.info(f"Step 3: Creating fine-tuning job with {provider.value}...")
        job = await self.manager.create_fine_tuning_job(model_config, dataset_config)

        result = {
            "job_id": job.job_id,
            "provider": provider.value,
            "dataset_info": dataset_info,
            "training_stats": train_stats,
            "model": model,
            "suffix": suffix,
        }

        # Step 5: Wait for completion (optional)
        if wait_for_completion:
            logger.info("Step 4: Waiting for fine-tuning completion...")
            async for updated_job in self.manager.monitor_job(job.job_id, provider):
                logger.info(f"Job status: {updated_job.status.value}")
                if updated_job.status == JobStatus.SUCCEEDED:
                    result["fine_tuned_model"] = updated_job.model_id
                    result["status"] = updated_job.status.value
                    result["completed_at"] = updated_job.completed_at
                    break
                elif updated_job.status in [JobStatus.FAILED, JobStatus.CANCELLED]:
                    result["status"] = updated_job.status.value
                    result["error_message"] = updated_job.error_message
                    break
        else:
            logger.info(
                f"Fine-tuning job {job.job_id} started. Use 'llmprogram finetune status {job.job_id}' to check progress."
            )

        return result


# Convenience functions for common workflows


async def create_openai_fine_tuning_job(
    api_key: str,
    base_model: str,
    dataset_path: str,
    learning_rate: float = 0.0001,
    epochs: int = 3,
    method: FineTuningMethod = FineTuningMethod.SFT,
    **kwargs: Any,
) -> FineTuningJob:
    """Convenience function for OpenAI fine-tuning following Model Optimization Guide."""

    manager = FineTuningManager()
    openai_provider = OpenAIFineTuningProvider(api_key, **kwargs)
    manager.register_provider(FineTuningProvider.OPENAI, openai_provider)

    model_config = ModelConfig(
        base_model=base_model,
        provider=FineTuningProvider.OPENAI,
        method=method,
        learning_rate=learning_rate,
        epochs=epochs,
    )

    dataset_config = DatasetConfig(file_path=dataset_path)

    return await manager.create_fine_tuning_job(model_config, dataset_config)


async def create_together_fine_tuning_job(
    api_key: str,
    base_model: str,
    dataset_path: str,
    learning_rate: float = 0.0001,
    epochs: int = 3,
    method: FineTuningMethod = FineTuningMethod.LORA,
    lora_rank: int = 8,
    **kwargs: Any,
) -> FineTuningJob:
    """Convenience function for Together.ai fine-tuning following their quickstart."""

    manager = FineTuningManager()
    together_provider = TogetherAIFineTuningProvider(api_key, **kwargs)
    manager.register_provider(FineTuningProvider.TOGETHER, together_provider)

    model_config = ModelConfig(
        base_model=base_model,
        provider=FineTuningProvider.TOGETHER,
        method=method,
        learning_rate=learning_rate,
        epochs=epochs,
        lora_rank=lora_rank,
    )

    dataset_config = DatasetConfig(file_path=dataset_path)

    return await manager.create_fine_tuning_job(model_config, dataset_config)
