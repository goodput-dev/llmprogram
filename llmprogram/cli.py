import argparse
import asyncio
import json
import logging
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

# Add the parent directory to sys.path to import LLMProgram
sys.path.append(str(Path(__file__).parent.parent))

from llmprogram.analytics import get_analytics_engine
from llmprogram.finetuning import (
    DatasetValidator,
    FineTuningManager,
    FineTuningMethod,
    FineTuningProvider,
    FineTuningWorkflow,
    OpenAIFineTuningProvider,
    TogetherAIFineTuningProvider,
)
from llmprogram.LLMProgram import LLMProgram


def generate_dataset(db_path: str, output_path: str) -> None:
    """Generates a dataset for LLM fine-tuning from a SQLite database."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT llm_input, llm_output FROM program_logs")
    rows = cursor.fetchall()
    conn.close()

    with open(output_path, "w") as f:
        for row in rows:
            llm_input, llm_output = row
            # The llm_input is a combination of the system prompt and the user prompt.
            # We can use this as the "instruction" for fine-tuning.
            instruction = llm_input
            output = llm_output

            dataset_entry = {"instruction": instruction, "output": output}
            f.write(json.dumps(dataset_entry) + "\n")


def load_inputs(input_path: str) -> Any:
    """Load inputs from a JSON or YAML file."""
    try:
        if not Path(input_path).exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        with open(input_path) as f:
            if input_path.endswith(".yaml") or input_path.endswith(".yml"):
                return yaml.safe_load(f)
            else:
                return json.load(f)
    except FileNotFoundError:
        raise
    except (json.JSONDecodeError, yaml.YAMLError) as e:
        raise ValueError(f"Invalid file format in {input_path}: {str(e)}") from e
    except Exception as e:
        raise RuntimeError(f"Error loading input file {input_path}: {str(e)}") from e


async def run_program(
    program_path: str,
    inputs: str | dict[str, Any] | list[dict[str, Any]],
    output_path: str | None = None,
    stream: bool = False,
    **program_options: Any,
) -> None:
    """Run an LLM program with the given inputs.

    ``program_options`` are passed to ``LLMProgram``.
    """
    try:
        # Validate program path exists
        if not Path(program_path).exists():
            raise FileNotFoundError(f"Program file not found: {program_path}")
        # Load inputs from file if provided
        loaded: Any = load_inputs(inputs) if isinstance(inputs, str) else inputs

        # If inputs is a list, run in batch mode
        if isinstance(loaded, list):
            print(f"Running batch processing with {len(loaded)} inputs...")
            async with LLMProgram(program_path, **program_options) as program:
                results: Any = await program.batch_process(loaded)
        else:
            # Run in single mode
            async with LLMProgram(program_path, **program_options) as program:
                if stream:
                    print("Streaming response:")
                    streamed: list[Any] = []
                    async for chunk in program.stream(**loaded):
                        if chunk["type"] == "content":
                            print(json.dumps(chunk["data"], indent=2))
                            streamed.append(chunk["data"])
                        elif chunk["type"] == "tool_result":
                            print(f"Tool '{chunk['tool_name']}' result: {chunk['result']}")
                        elif chunk["type"] == "tool_error":
                            print(f"Tool '{chunk['tool_name']}' error: {chunk['error']}")
                    results = streamed
                else:
                    results = await program(**loaded)

        # Output results
        if output_path:
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)
            print(f"Results saved to {output_path}")
        else:
            if not stream:
                print(json.dumps(results, indent=2))

    except Exception as e:
        print(f"Error running program: {str(e)}", file=sys.stderr)
        sys.exit(1)


async def generate_yaml_program(
    description: str,
    example_input: str | None = None,
    example_output: str | None = None,
    output_path: str | None = None,
    api_key: str | None = None,
) -> None:
    """Generate a YAML program file based on user input."""
    try:
        # Use the built-in yaml_generator program
        yaml_generator_path = Path(__file__).parent.parent / "examples" / "yaml_generator.yaml"
        inline_config: dict[str, Any] | None = None
        if not yaml_generator_path.exists():
            # Installed packages don't ship examples/, so fall back to an inline config.
            inline_config = {
                "name": "yaml_generator",
                "description": "Generates LLM program YAML files based on user descriptions",
                "version": "1.0.0",
                "model": {
                    "provider": "openai",
                    "name": "gpt-4",
                    "temperature": 0.7,
                    "max_tokens": 2000,
                    "response_format": "json_object",
                },
                "system_prompt": """You are an expert at creating LLM program configurations in YAML format.
Your task is to generate a complete, valid YAML configuration for an LLM program based on a user's description.

The YAML should include:
1. A descriptive name (kebab-case)
2. A clear description
3. Version (starting at 1.0.0)
4. Model configuration with provider, name, temperature, max_tokens, and response_format
5. A well-crafted system prompt that guides the LLM
6. Input schema using JSON Schema to validate inputs
7. Output schema using JSON Schema to validate outputs
8. A Jinja2 template for the user prompt

Guidelines:
- Use gpt-4 or gpt-3.5-turbo as the model name
- Temperature should be between 0.0 and 1.0 (0.7 is a good default for creative tasks)
- max_tokens should be appropriate for the task (500-2000)
- response_format should be "json_object" for structured outputs
- System prompt should be detailed and specific
- Input schema should be comprehensive but not overly complex
- Output schema should define clear, structured responses
- Template should effectively use the input variables
- All fields should be properly formatted YAML

Return ONLY the YAML content as a JSON object with a single "yaml_content" field containing the YAML as a string.""",
                "input_schema": {
                    "type": "object",
                    "required": ["description"],
                    "properties": {
                        "description": {
                            "type": "string",
                            "description": "A detailed description of what the LLM program should do",
                        },
                        "example_input": {
                            "type": "string",
                            "description": "An example of the input the program will receive",
                        },
                        "example_output": {
                            "type": "string",
                            "description": "An example of the output the program should generate",
                        },
                    },
                },
                "output_schema": {
                    "type": "object",
                    "required": ["yaml_content"],
                    "properties": {
                        "yaml_content": {
                            "type": "string",
                            "description": "The generated YAML content for the LLM program",
                        }
                    },
                },
                "template": """Create an LLM program configuration based on this description:

Description: {{description}}
{% if example_input %}Example Input: {{example_input}}{% endif %}
{% if example_output %}Example Output: {{example_output}}{% endif %}

Generate a complete, valid YAML configuration following the specified format.""",
            }

        # Prepare inputs for the YAML generator
        generator_inputs = {"description": description}
        if example_input:
            generator_inputs["example_input"] = example_input
        if example_output:
            generator_inputs["example_output"] = example_output

        # LLMProgram loads programs from files, so write the inline config to a
        # temporary file (its execution log is written next to it and discarded).
        with tempfile.TemporaryDirectory() as tmp_dir:
            program_path = str(yaml_generator_path)
            if inline_config is not None:
                program_path = str(Path(tmp_dir) / "yaml_generator.yaml")
                with open(program_path, "w") as f:
                    yaml.safe_dump(inline_config, f, sort_keys=False)

            # Run the YAML generator
            async with LLMProgram(program_path, api_key=api_key) as generator:
                result = await generator(**generator_inputs)

        # Extract the YAML content
        yaml_content = result["yaml_content"]

        # Output the YAML content
        if output_path:
            with open(output_path, "w") as f:
                f.write(yaml_content)
            print(f"YAML program generated and saved to {output_path}")
        else:
            print(yaml_content)

    except Exception as e:
        print(f"Error generating YAML program: {str(e)}", file=sys.stderr)
        sys.exit(1)


async def show_analytics(
    analytics_db_path: str, program_name: str | None = None, model_name: str | None = None
) -> None:
    """Show analytics data."""
    try:
        analytics_engine = await get_analytics_engine(analytics_db_path)

        print("=== LLM Call Statistics ===")
        llm_stats = await analytics_engine.get_llm_call_stats(
            program_name=program_name, model_name=model_name
        )
        if llm_stats:
            for stat in llm_stats:
                print(f"Program: {stat['program_name']}")
                print(f"  Model: {stat['model_name']}")
                print(f"  Calls: {stat['call_count']}")
                print(
                    f"  Tokens: {stat['total_tokens']} (prompt: {stat['total_prompt_tokens']}, completion: {stat['total_completion_tokens']})"
                )
                print(f"  Avg Execution Time: {stat['avg_execution_time_ms']:.2f}ms")
                print(f"  Cache Hits: {stat['cache_hits']}")
                print(f"  Unique Users: {stat['unique_users']}")
                print()
        else:
            print("No LLM call data found.")

        print("=== Program Usage Statistics ===")
        program_stats = await analytics_engine.get_program_usage_stats(program_name=program_name)
        if program_stats:
            for stat in program_stats:
                print(f"Program: {stat['program_name']}")
                print(f"  Usage Count: {stat['usage_count']}")
                print(f"  Successful Calls: {stat['successful_calls']}")
                print(f"  Failed Calls: {stat['failed_calls']}")
                print(f"  Avg Execution Time: {stat['avg_execution_time_ms']:.2f}ms")
                print(f"  Unique Users: {stat['unique_users']}")
                print()
        else:
            print("No program usage data found.")

        print("=== Token Usage Statistics ===")
        token_stats = await analytics_engine.get_token_usage_stats(
            program_name=program_name, model_name=model_name
        )
        if token_stats:
            for stat in token_stats:
                print(f"Program: {stat['program_name']}")
                print(f"  Model: {stat['model_name']}")
                print(
                    f"  Tokens: {stat['total_tokens']} (prompt: {stat['total_prompt_tokens']}, completion: {stat['total_completion_tokens']})"
                )
                print(f"  Estimated Cost: ${stat['total_cost_estimate']:.4f}")
                print(f"  Unique Users: {stat['unique_users']}")
                print()
        else:
            print("No token usage data found.")

    except Exception as e:
        print(f"Error showing analytics: {str(e)}", file=sys.stderr)
        sys.exit(1)


async def finetune_start(
    db_path: str,
    model: str,
    output_dir: str,
    system_prompt: str | None,
    max_examples: int | None,
    n_epochs: int | None,
    batch_size: int | None,
    learning_rate: float | None,
    suffix: str | None,
    wait: bool,
    provider: str,
    method: str,
    api_key: str,
) -> None:
    """Start fine-tuning from program database."""
    try:
        print(f"🚀 Starting fine-tuning workflow for {db_path}")
        print(f"   Provider: {provider}")
        print(f"   Method: {method}")

        # Parse provider and method enums
        provider_enum = FineTuningProvider(provider)
        FineTuningMethod(method)  # validates the method name

        # Prepare hyperparameters
        hyperparameters: dict[str, Any] = {}
        if n_epochs:
            hyperparameters["n_epochs"] = n_epochs
        if batch_size:
            hyperparameters["batch_size"] = batch_size
        if learning_rate:
            if provider_enum == FineTuningProvider.OPENAI:
                hyperparameters["learning_rate_multiplier"] = learning_rate
            else:
                hyperparameters["learning_rate"] = learning_rate

        # Initialize workflow with API key
        workflow = FineTuningWorkflow(api_key=api_key)

        # Register additional providers if needed
        if provider_enum == FineTuningProvider.TOGETHER:
            together_provider = TogetherAIFineTuningProvider(api_key)
            workflow.manager.register_provider(FineTuningProvider.TOGETHER, together_provider)

        result = await workflow.finetune_from_program(
            program_db_path=db_path,
            model=model,
            output_dir=output_dir,
            system_prompt=system_prompt,
            max_examples=max_examples,
            hyperparameters=hyperparameters if hyperparameters else None,
            suffix=suffix,
            wait_for_completion=wait,
            provider=provider_enum,
        )

        print("\n" + "=" * 60)
        print("🎉 FINE-TUNING WORKFLOW COMPLETED")
        print("=" * 60)

        print("\n📊 Dataset Statistics:")
        print(f"   Total examples: {result['dataset_info']['total_examples']}")
        print(f"   Training examples: {result['dataset_info']['training_examples']}")
        print(f"   Validation examples: {result['dataset_info']['validation_examples']}")
        print(f"   Valid lines: {result['training_stats']['valid_lines']}")
        print(f"   Average tokens per example: {result['training_stats']['avg_tokens']:.1f}")

        print("\n🔧 Fine-tuning Job:")
        print(f"   Job ID: {result['job_id']}")
        print(f"   Provider: {result['provider']}")
        print(f"   Base Model: {result['model']}")
        print(f"   Suffix: {result['suffix']}")

        if "fine_tuned_model" in result:
            print("\n✅ Completed Model:")
            print(f"   Model ID: {result['fine_tuned_model']}")
            print(f"   Status: {result['status']}")
            print("\n💡 Usage:")
            print(f"   Update your program YAML to use: {result['fine_tuned_model']}")
            print(f"   Or use --model {result['fine_tuned_model']} with CLI")
        else:
            print("\n⏳ Job Status: In Progress")
            print(f"   Use 'llmprogram finetune status {result['job_id']}' to check progress")

    except Exception as e:
        print(f"❌ Error: {str(e)}", file=sys.stderr)
        sys.exit(1)


async def finetune_status(job_id: str, provider: str, api_key: str) -> None:
    """Check fine-tuning job status."""
    try:
        # Parse provider enum
        provider_enum = FineTuningProvider(provider)

        # Setup manager with appropriate provider
        manager = FineTuningManager()
        if provider_enum == FineTuningProvider.OPENAI:
            openai_provider = OpenAIFineTuningProvider(api_key)
            manager.register_provider(FineTuningProvider.OPENAI, openai_provider)
        elif provider_enum == FineTuningProvider.TOGETHER:
            together_provider = TogetherAIFineTuningProvider(api_key)
            manager.register_provider(FineTuningProvider.TOGETHER, together_provider)

        job = await manager.get_job_status(job_id, provider_enum)

        print(f"📋 Fine-tuning Job Status: {job_id}")
        print(f"   Provider: {job.provider.value}")
        print(f"   Status: {job.status.value}")
        print(f"   Model: {job.model_config.base_model}")
        print(f"   Created: {job.created_at}")

        if job.completed_at:
            print(f"   Completed: {job.completed_at}")

        if job.model_id:
            print(f"   Fine-tuned Model: {job.model_id}")

        if job.error_message:
            print(f"   Error: {job.error_message}")

        if job.download_url:
            print(f"   Download URL: {job.download_url}")

        if job.status.value == "succeeded":
            print("\n🎉 Fine-tuning completed successfully!")
            print(f"💡 Use model '{job.model_id}' in your programs")
        elif job.status.value == "failed":
            print("\n❌ Fine-tuning failed")
            if job.error_message:
                print(f"   Error: {job.error_message}")
        elif job.status.value in ["running", "pending"]:
            print("\n⏳ Fine-tuning in progress...")

    except Exception as e:
        print(f"❌ Error: {str(e)}", file=sys.stderr)
        sys.exit(1)


async def finetune_list(provider: str, api_key: str) -> None:
    """List recent fine-tuning jobs."""
    try:
        # Parse provider enum
        provider_enum = FineTuningProvider(provider)

        # Setup manager with appropriate provider
        manager = FineTuningManager()
        if provider_enum == FineTuningProvider.OPENAI:
            openai_provider = OpenAIFineTuningProvider(api_key)
            manager.register_provider(FineTuningProvider.OPENAI, openai_provider)
        elif provider_enum == FineTuningProvider.TOGETHER:
            together_provider = TogetherAIFineTuningProvider(api_key)
            manager.register_provider(FineTuningProvider.TOGETHER, together_provider)

        jobs = await manager.list_jobs(provider_enum)

        if not jobs:
            print(f"No fine-tuning jobs found for {provider}.")
            return

        print(f"📋 Recent Fine-tuning Jobs ({provider}):")
        print("-" * 90)
        print(f"{'Job ID':<25} {'Status':<12} {'Model':<20} {'Fine-tuned Model':<30}")
        print("-" * 90)

        for job in jobs:
            fine_tuned = job.model_id or "In progress"
            print(
                f"{job.job_id:<25} {job.status.value:<12} {job.model_config.base_model:<20} {fine_tuned:<30}"
            )

    except Exception as e:
        print(f"❌ Error: {str(e)}", file=sys.stderr)
        sys.exit(1)


async def finetune_cancel(job_id: str, provider: str, api_key: str) -> None:
    """Cancel a fine-tuning job."""
    try:
        # Parse provider enum
        provider_enum = FineTuningProvider(provider)

        # Setup manager with appropriate provider
        manager = FineTuningManager()
        if provider_enum == FineTuningProvider.OPENAI:
            openai_provider = OpenAIFineTuningProvider(api_key)
            manager.register_provider(FineTuningProvider.OPENAI, openai_provider)
        elif provider_enum == FineTuningProvider.TOGETHER:
            together_provider = TogetherAIFineTuningProvider(api_key)
            manager.register_provider(FineTuningProvider.TOGETHER, together_provider)

        success = await manager.cancel_job(job_id, provider_enum)
        if success:
            print(f"✅ Cancelled fine-tuning job: {job_id}")
        else:
            print(f"❌ Failed to cancel fine-tuning job: {job_id}")

    except Exception as e:
        print(f"❌ Error: {str(e)}", file=sys.stderr)
        sys.exit(1)


def validate_dataset(file_path: str) -> None:
    """Validate a JSONL dataset for fine-tuning."""
    try:
        print(f"🔍 Validating dataset: {file_path}")

        validator = DatasetValidator()
        stats = validator.validate_jsonl_format(file_path)

        print("\n" + "=" * 50)
        print("📊 DATASET VALIDATION RESULTS")
        print("=" * 50)

        print("\n📈 Statistics:")
        print(f"   Total lines: {stats['total_lines']}")
        print(f"   Valid lines: {stats['valid_lines']}")
        print(f"   Invalid lines: {stats['invalid_lines']}")
        print(f"   Average tokens: {stats['avg_tokens']:.1f}")
        print(
            f"   Token range: {stats['token_distribution']['min']} - {stats['token_distribution']['max']}"
        )

        if stats["warnings"]:
            print(f"\n⚠️  Warnings ({len(stats['warnings'])}):")
            for warning in stats["warnings"][:5]:  # Show first 5
                print(f"   {warning}")
            if len(stats["warnings"]) > 5:
                print(f"   ... and {len(stats['warnings']) - 5} more")

        if stats["errors"]:
            print(f"\n❌ Errors ({len(stats['errors'])}):")
            for error in stats["errors"][:5]:  # Show first 5
                print(f"   {error}")
            if len(stats["errors"]) > 5:
                print(f"   ... and {len(stats['errors']) - 5} more")
            print("\n💡 Fix these errors before fine-tuning")
        else:
            print("\n✅ Dataset validation passed!")
            print(f"💡 Ready for fine-tuning with {stats['valid_lines']} examples")

    except Exception as e:
        print(f"❌ Error: {str(e)}", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="LLM Program CLI")
    subparsers = parser.add_subparsers(dest="command")

    # generate-dataset command
    parser_generate_dataset = subparsers.add_parser(
        "generate-dataset", help="Generate an instruction dataset for LLM fine-tuning."
    )
    parser_generate_dataset.add_argument(
        "database_path", help="The path to the SQLite database file."
    )
    parser_generate_dataset.add_argument(
        "output_path", help="The path to write the generated dataset to."
    )

    # run command
    parser_run = subparsers.add_parser("run", help="Run an LLM program with inputs.")
    parser_run.add_argument("program_path", help="The path to the program YAML file.")
    parser_run.add_argument("--inputs", "-i", help="Path to JSON/YAML file containing inputs.")
    parser_run.add_argument("--output", "-o", help="Path to output file (default: stdout).")
    parser_run.add_argument("--stream", "-s", action="store_true", help="Stream the response.")
    parser_run.add_argument("--input-json", help="JSON string of inputs.")
    parser_run.add_argument("--base-url", help="Base URL of an OpenAI-compatible provider.")
    parser_run.add_argument("--api-key", help="API key (default: OPENAI_API_KEY env var).")
    parser_run.add_argument("--no-cache", action="store_true", help="Turn off response caching.")
    parser_run.add_argument(
        "--redis-url",
        default="redis://localhost:6379",
        help="Redis URL for caching (default: %(default)s).",
    )

    # generate-yaml command
    parser_generate_yaml = subparsers.add_parser(
        "generate-yaml", help="Generate an LLM program YAML file based on description."
    )
    parser_generate_yaml.add_argument(
        "description", help="Description of what the LLM program should do."
    )
    parser_generate_yaml.add_argument(
        "--example-input", help="Example of the input the program will receive."
    )
    parser_generate_yaml.add_argument(
        "--example-output", help="Example of the output the program should generate."
    )
    parser_generate_yaml.add_argument(
        "--output", "-o", help="Path to output YAML file (default: stdout)."
    )
    parser_generate_yaml.add_argument(
        "--api-key", help="OpenAI API key (optional, defaults to OPENAI_API_KEY env var)."
    )

    # analytics command
    parser_analytics = subparsers.add_parser("analytics", help="Show analytics data.")
    parser_analytics.add_argument(
        "--db-path", default="llmprogram_analytics.duckdb", help="Path to the analytics database."
    )
    parser_analytics.add_argument("--program", help="Filter by program name.")
    parser_analytics.add_argument("--model", help="Filter by model name.")

    # finetune command with subcommands
    parser_finetune = subparsers.add_parser("finetune", help="Fine-tune models using program data.")
    finetune_subparsers = parser_finetune.add_subparsers(dest="finetune_command")

    # finetune start
    parser_ft_start = finetune_subparsers.add_parser(
        "start", help="Start fine-tuning from program database."
    )
    parser_ft_start.add_argument("db_path", help="Path to program database (.db file).")
    parser_ft_start.add_argument(
        "--model", default="gpt-3.5-turbo", help="Base model to fine-tune (default: gpt-3.5-turbo)."
    )
    parser_ft_start.add_argument(
        "--method",
        default="supervised_fine_tuning",
        choices=[
            "supervised_fine_tuning",
            "direct_preference_optimization",
            "reinforcement_fine_tuning",
            "lora",
            "qlora",
            "continued_pretraining",
            "distillation",
        ],
        help="Fine-tuning method (default: supervised_fine_tuning).",
    )
    parser_ft_start.add_argument(
        "--output-dir", default="./finetuning", help="Output directory for dataset files."
    )
    parser_ft_start.add_argument(
        "--system-prompt", help="Custom system prompt for the fine-tuned model."
    )
    parser_ft_start.add_argument(
        "--max-examples", type=int, help="Maximum number of examples to use."
    )
    parser_ft_start.add_argument("--n-epochs", type=int, help="Number of training epochs.")
    parser_ft_start.add_argument("--batch-size", type=int, help="Training batch size.")
    parser_ft_start.add_argument("--learning-rate", type=float, help="Learning rate multiplier.")
    parser_ft_start.add_argument("--suffix", help="Suffix for the fine-tuned model name.")
    parser_ft_start.add_argument(
        "--no-wait", action="store_true", help="Don't wait for completion."
    )

    # finetune status
    parser_ft_status = finetune_subparsers.add_parser(
        "status", help="Check fine-tuning job status."
    )
    parser_ft_status.add_argument("job_id", help="Fine-tuning job ID.")

    # finetune list
    parser_ft_list = finetune_subparsers.add_parser("list", help="List recent fine-tuning jobs.")

    # finetune cancel
    parser_ft_cancel = finetune_subparsers.add_parser("cancel", help="Cancel a fine-tuning job.")
    parser_ft_cancel.add_argument("job_id", help="Fine-tuning job ID to cancel.")

    for command_parser in (parser_ft_start, parser_ft_status, parser_ft_list, parser_ft_cancel):
        command_parser.add_argument(
            "--provider",
            default=FineTuningProvider.OPENAI.value,
            choices=(FineTuningProvider.OPENAI.value, FineTuningProvider.TOGETHER.value),
            help="Fine-tuning provider (default: openai).",
        )
        command_parser.add_argument(
            "--api-key", help="API key for the provider (defaults to appropriate env var)."
        )

    # validate-dataset command
    parser_validate = subparsers.add_parser(
        "validate-dataset", help="Validate a JSONL dataset for fine-tuning."
    )
    parser_validate.add_argument("file_path", help="Path to the JSONL dataset file.")

    mcp_parser = subparsers.add_parser("mcp", help="Serve program YAML files as MCP tools.")
    mcp_parser.add_argument("directory")
    mcp_parser.add_argument("--api-key")
    mcp_parser.add_argument("--base-url")
    mcp_parser.add_argument("--no-cache", action="store_true")
    mcp_parser.add_argument("--http", action="store_true", help="Serve on localhost:8000/mcp.")
    args = parser.parse_args()
    if args.command == "mcp":
        try:
            from llmprogram.mcp_server import serve
        except ModuleNotFoundError as err:
            if err.name != "mcp":
                raise
            parser.error("Install llmprogram[mcp] to use the mcp command")
        asyncio.run(
            serve(
                args.directory,
                args.http,
                enable_cache=not args.no_cache,
                api_key=args.api_key,
                base_url=args.base_url,
            )
        )
        return

    if args.command == "generate-dataset":
        generate_dataset(args.database_path, args.output_path)
    elif args.command == "run":
        # Handle inputs
        inputs = {}
        source = "--input-json" if args.input_json is not None else "stdin"
        try:
            if args.input_json is not None:
                inputs = json.loads(args.input_json)
            elif args.inputs:
                inputs = args.inputs  # Will be loaded in run_program
            elif not sys.stdin.isatty():
                inputs = json.load(sys.stdin)
        except json.JSONDecodeError as exc:
            print(
                f"Error: {source} is not valid JSON: {exc.msg} "
                f"(line {exc.lineno} column {exc.colno})",
                file=sys.stderr,
            )
            sys.exit(1)

        # Run the program
        asyncio.run(
            run_program(
                args.program_path,
                inputs,
                args.output,
                args.stream,
                enable_cache=not args.no_cache,
                api_key=args.api_key,
                base_url=args.base_url,
                redis_url=args.redis_url,
            )
        )
    elif args.command == "generate-yaml":
        # Generate YAML program
        asyncio.run(
            generate_yaml_program(
                args.description, args.example_input, args.example_output, args.output, args.api_key
            )
        )
    elif args.command == "analytics":
        # Show analytics
        asyncio.run(show_analytics(args.db_path, args.program, args.model))
    elif args.command == "finetune":
        if args.finetune_command == "start":
            # Get API key from args or environment
            api_key = args.api_key
            if not api_key:
                import os

                if args.provider == "openai":
                    api_key = os.getenv("OPENAI_API_KEY")
                elif args.provider == "together":
                    api_key = os.getenv("TOGETHER_API_KEY")
                # Add other providers as needed

            if not api_key:
                print(
                    f"❌ Error: API key required for {args.provider}. Set --api-key or appropriate environment variable.",
                    file=sys.stderr,
                )
                sys.exit(1)

            # Start fine-tuning
            asyncio.run(
                finetune_start(
                    args.db_path,
                    args.model,
                    args.output_dir,
                    args.system_prompt,
                    args.max_examples,
                    args.n_epochs,
                    args.batch_size,
                    args.learning_rate,
                    args.suffix,
                    not args.no_wait,
                    args.provider,
                    args.method,
                    api_key,
                )
            )
        elif args.finetune_command == "status":
            # Get API key from args or environment
            api_key = args.api_key
            if not api_key:
                import os

                if args.provider == "openai":
                    api_key = os.getenv("OPENAI_API_KEY")
                elif args.provider == "together":
                    api_key = os.getenv("TOGETHER_API_KEY")

            if not api_key:
                print(
                    f"❌ Error: API key required for {args.provider}. Set --api-key or appropriate environment variable.",
                    file=sys.stderr,
                )
                sys.exit(1)

            # Check job status
            asyncio.run(finetune_status(args.job_id, args.provider, api_key))
        elif args.finetune_command == "list":
            # Get API key from args or environment
            api_key = args.api_key
            if not api_key:
                import os

                if args.provider == "openai":
                    api_key = os.getenv("OPENAI_API_KEY")
                elif args.provider == "together":
                    api_key = os.getenv("TOGETHER_API_KEY")

            if not api_key:
                print(
                    f"❌ Error: API key required for {args.provider}. Set --api-key or appropriate environment variable.",
                    file=sys.stderr,
                )
                sys.exit(1)

            # List jobs
            asyncio.run(finetune_list(args.provider, api_key))
        elif args.finetune_command == "cancel":
            # Get API key from args or environment
            api_key = args.api_key
            if not api_key:
                import os

                if args.provider == "openai":
                    api_key = os.getenv("OPENAI_API_KEY")
                elif args.provider == "together":
                    api_key = os.getenv("TOGETHER_API_KEY")

            if not api_key:
                print(
                    f"❌ Error: API key required for {args.provider}. Set --api-key or appropriate environment variable.",
                    file=sys.stderr,
                )
                sys.exit(1)

            # Cancel job
            asyncio.run(finetune_cancel(args.job_id, args.provider, api_key))
        else:
            parser_finetune.print_help()
    elif args.command == "validate-dataset":
        # Validate dataset
        validate_dataset(args.file_path)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
