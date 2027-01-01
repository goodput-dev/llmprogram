# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Fine-tuning dataset export and fine-tuning commands in the CLI (see `docs/FINE_TUNING.md`).
- MCP server that exposes validated YAML programs as MCP tools (#16).
- `llmprogram run` accepts `--base-url`, `--api-key`, `--no-cache` and `--redis-url` (#40).

### Changed

- Python 3.10 or newer is required; Python 3.9 support was dropped (#17).
- Raised the minimum versions of FastAPI, Uvicorn and DuckDB.
- Fine-tuning commands are limited to providers that support them, and pending OpenAI jobs are accepted (#25).

### Fixed

- `llmprogram-web --reload` no longer exits immediately (#33).
- The `llmprogram-web` command honours `--directory`, `--host`, `--port` and `--analytics-db` (#32).

- `response_format`, `temperature` and `max_tokens` are optional, and missing required fields are reported by name (#42).
- Invalid `--input-json` or stdin JSON gives an error message instead of a traceback (#43).
- Streamed tool calls are buffered, and the answer is streamed after the tool results (#9).
- Cache hits return a fresh `log_id` and a copy of the cached result (#15).
- The cache key includes the program, so an edited YAML file no longer serves stale answers (#21).
- Importing `llmprogram` no longer configures the root logger (#37).
- Without a reachable Redis, the cache stops retrying the connection on every call (#38).
- Calls no longer fail when the provider returns no token usage (#35).
- When one input fails, `batch_process` waits for its other calls instead of leaving them running (#54).
- The web service returns 422 for inputs that fail the input schema, instead of 500 (#39).
- `batch_process` respects `max_workers` instead of sending every request at once (#36).

## [0.1.2] - 2025-08-12

### Added

- `llmprogram` command-line interface for running programs.
- `llmprogram web` service.
- DuckDB-based analytics over the execution log.
- Generating a new LLM program from a description.

## [0.1.1] - 2025-08-11

### Changed

- Packaging moved to Poetry.

## [0.1.0] - 2025-08-11

### Added

- First release: LLM programs defined in YAML, with JSON-schema validated inputs and outputs, Jinja prompt templates, caching and execution logging.

[Unreleased]: https://github.com/goodput-dev/llmprogram/compare/0.1.2...HEAD
[0.1.2]: https://github.com/goodput-dev/llmprogram/compare/0.1.1...0.1.2
[0.1.1]: https://github.com/goodput-dev/llmprogram/compare/0.1.0...0.1.1
[0.1.0]: https://github.com/goodput-dev/llmprogram/releases/tag/0.1.0
