# Changelog

All notable changes to **DreamLocalRsi** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-21

### Added
- **Model Context Protocol (MCP) Server** (`dream-rsi-mcp` / `dream-rsi mcp`) exposing 6 JSON-RPC 2.0 STDIO tools: `dream_rsi_start_task`, `dream_rsi_get_tree`, `dream_rsi_get_best_attempt`, `dream_rsi_run_dreaming`, `dream_rsi_benchmark`, and `dream_rsi_status`.
- **Offline Policy Dreaming & Replay Simulator** implementing the Dream-RSI replay objective $V(\pi, \mathcal{T})$ with monotonic policy adoption guarantees.
- **CLI Harness** (`dream-rsi`) with `init`, `run`, `dream`, `tree`, `status`, `best`, `benchmark`, `export`, and `mcp` commands.
- **Isolated Workspaces & Pluggable Evaluators**: Git worktree isolation (with directory-copy fallback) plus `PytestEvaluator`, `CommandEvaluator`, `BenchmarkEvaluator`, and `CompositeEvaluator`.
- **Automated CI Pipeline** (`.github/workflows/ci.yml`) running `ruff` linting and `pytest` across Python 3.10, 3.11, and 3.12.
- **MCP & Evaluator Test Coverage**: Added `tests/test_mcp_server.py` (schema, offline lifecycle, and STDIO JSON-RPC handshake tests) and `test_benchmark_evaluator`.
- **Documentation & GitHub Pages**: Polished `README.md`, MIT `LICENSE`, `CHANGELOG.md`, and `docs/index.html` landing page.

### Fixed
- `PytestEvaluator` now invokes `sys.executable -m pytest` with `shell=False` instead of hardcoding `python3 -m pytest`, fixing test execution inside virtual environments.
- Added missing `Optional` import in `dream_rsi/cli.py`.
- Implemented latency-aware scoring in `BenchmarkEvaluator` (`metric: latency`).
- Cleaned up unused imports and variables across `dream_rsi/` and `tests/` for clean `ruff` checks.
- Updated `tests/test_cli.py` to use `tmp_path` + `monkeypatch.chdir` instead of deprecated `CliRunner.isolated_filesystem`.
