# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Fine-tuning dataset export and fine-tuning commands in the CLI (see `docs/FINE_TUNING.md`).
- MCP server that exposes validated YAML programs as MCP tools (#16).

### Changed

- Python 3.10 or newer is required; Python 3.9 support was dropped (#17).
- Raised the minimum versions of FastAPI, Uvicorn and DuckDB.
- Fine-tuning commands are limited to providers that support them, and pending OpenAI jobs are accepted (#25).

### Fixed

- Streamed tool calls are buffered, and the answer is streamed after the tool results (#9).
- Cache hits return a fresh `log_id` and a copy of the cached result (#15).
- The cache key includes the program, so an edited YAML file no longer serves stale answers (#21).
- Importing `llmprogram` no longer configures the root logger (#37).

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
