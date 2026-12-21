# DreamLocalRsi — Dream-RSI Coding Harness

[![CI](https://github.com/DumboDhruvi/DreamLocalRsi/actions/workflows/ci.yml/badge.svg)](https://github.com/DumboDhruvi/DreamLocalRsi/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB.svg)](https://www.python.org/downloads/)
[![Pages](https://img.shields.io/badge/docs-GitHub%20Pages-0ea5e9.svg)](https://dumbodhruvi.github.io/DreamLocalRsi/)

A local, general-purpose coding-agent orchestration and recursive self-improvement harness inspired by:

> **"Dream-RSI: Recursive Self-Improvement through Evolving Worlds"**  
> Tong Zheng et al., arXiv:2609.14858 (September 14, 2026) — https://arxiv.org/abs/2609.14858

---

## Overview

Testing which exploration decisions work best for LLM coding agents (broad root branching vs. deep leaf refinement, parallel worker allocation, early stopping) normally requires thousands of expensive, slow, and non-deterministic model invocations.

**DreamLocalRsi** introduces an explicit **Replay Loop** backed by SQLite so you can evaluate and evolve exploration policies offline with zero LLM calls:

```text
ONLINE DISCOVERY
       ↓
DISCOVERY TREE (trajectories & test results recorded in SQLite)
       ↓
REPLAY SIMULATOR (deterministic replay without calling coding LLMs)
       ↓
OFFLINE POLICY DREAMING (evaluating candidate policies on recorded trees)
       ↓
MONOTONIC POLICY SELECTION (guaranteed non-regression via objective V)
       ↓
NEW ONLINE DISCOVERY (redeployed with improved exploration policy)
```

---

## Key Features

- **Deterministic Replay Simulator**: Evaluates candidate policies over recorded discovery trees without invoking any external LLM APIs.
- **Monotonic Policy Selection**: Optimizes the Dream-RSI replay objective $V(\pi, \mathcal{T})$ and only adopts a candidate when it beats the active baseline by at least `min_improvement_margin`.
- **Isolated Workspaces**: Git worktree isolation per branch with automatic directory-copy fallback for non-git folders.
- **Pluggable Evaluators**: Built-in `PytestEvaluator`, `CommandEvaluator`, `BenchmarkEvaluator` (throughput & latency modes), and `CompositeEvaluator`.
- **Replaceable Agent Adapters**: Ships with a deterministic `MockAgent` (for offline demos and tests), `GenericCLIAgent` (Gemini, Claude, Codex, custom commands), and `AntigravityAgent`.
- **MCP STDIO Server**: Native Model Context Protocol server (`dream-rsi-mcp` / `dream-rsi mcp`) exposing 6 JSON-RPC 2.0 tools to AI coding assistants.
- **Offline-First & Lightweight**: Runs locally on standard CPU/RAM with SQLite storage and zero mandatory API keys.

---

## Mathematical Formulation

For a candidate exploration policy $\pi$ evaluated on an empirical discovery tree $\mathcal{T}$:

$$V(\pi, \mathcal{T}) = \max_{n \in \text{revealed}} \text{score}(n) - \beta_1 \cdot \text{revealed\_attempts} + \beta_2 \cdot \text{parallelism}$$

where $\text{parallelism} = \text{revealed\_attempts} / \max(1, \text{decision\_rounds})$, with defaults $\beta_1 = 0.01$ and $\beta_2 = 0.01$.

The active policy $\pi_{\text{curr}}$ is always candidate #0. A new candidate $\pi_{\text{new}}$ is adopted only if:

$$V(\pi_{\text{new}}) - V(\pi_{\text{curr}}) \ge \Delta_{\text{margin}}$$

---

## Architecture

```text
DreamLocalRsi/
├── dream_rsi/
│   ├── core/          # Data models, DiscoveryTree, BudgetManager, ReplaySimulator, Orchestrator
│   ├── workspace/     # Git worktree isolation with directory-copy fallback
│   ├── agents/        # AgentAdapter, MockAgent, GenericCLIAgent, AntigravityAgent
│   ├── evaluators/    # Pytest, Command, Benchmark (throughput/latency), Composite evaluators
│   ├── policies/      # FixedPolicy, AdaptivePolicy (UCB + diversity), EvolvedPolicy
│   ├── storage/       # SQLiteStore relational persistence & ArtifactManager
│   ├── dreaming/      # DreamingEngine, PolicyGenerator, PolicyEvaluator, Monotonic Selector
│   ├── benchmark.py   # Comparative baseline runner (Single-Agent, Best-of-N, Fixed, Adaptive, Evolved)
│   ├── cli.py         # Click-based CLI (`dream-rsi`)
│   └── mcp_server.py  # Model Context Protocol STDIO server (`dream-rsi-mcp`)
├── tests/             # Unit & integration tests (offline, mocked)
├── docs/              # GitHub Pages landing page
├── .github/workflows/ # CI pipeline (ruff + pytest on Python 3.10–3.12)
├── config.yaml        # Default configuration
├── pyproject.toml     # Package metadata, Ruff & Pytest configuration
└── LICENSE            # MIT License
```

---

## Quickstart

### Installation

```bash
git clone https://github.com/DumboDhruvi/DreamLocalRsi.git
cd DreamLocalRsi
pip install -e ".[dev]"
```

### CLI Usage

```bash
# 1. Initialize workspace, SQLite DB, and default config
dream-rsi init

# 2. Run online exploration (works offline with the built-in mock agent)
dream-rsi run --task "Fix bug in authentication module" --agent mock --evaluator pytest

# 3. Inspect the discovery tree
dream-rsi tree

# 4. Run offline policy dreaming across recorded trees
dream-rsi dream --candidates 16 --margin 0.001

# 5. View system status and highest-scoring attempt
dream-rsi status
dream-rsi best

# 6. Compare baseline exploration strategies
dream-rsi benchmark

# 7. Export discovery trees to JSON
dream-rsi export -o discovery_trees.json
```

### Running Tests & Lint

```bash
ruff check dream_rsi tests
pytest tests/ -v
```

---

## Configuration (`config.yaml`)

| Section | Key | Default | Description |
| :--- | :--- | :--- | :--- |
| `agent` | `command` | `mock` | Agent backend (`mock`, `gemini`, `claude`, `codex`, or custom CLI command). |
| `agent` | `timeout_seconds` | `600` | Per-invocation timeout for agent calls. |
| `exploration` | `max_rounds` | `10` | Maximum decision rounds per online rollout. |
| `exploration` | `max_agent_calls` | `40` | Maximum agent invocations per rollout. |
| `exploration` | `parallel_workers` | `2` | Concurrent worker budget per round. |
| `exploration` | `stop_when_score` | `1.0` | Early stopping threshold. |
| `dreaming` | `candidates` | `16` | Candidate policies evaluated per dreaming cycle. |
| `dreaming` | `min_improvement_margin` | `0.001` | Minimum $\Delta V$ required to adopt a new policy. |
| `replay` | `beta1`, `beta2` | `0.01`, `0.01` | Attempt penalty and parallelism bonus weights. |
| `evaluator` | `type` | `pytest` | Evaluator backend (`pytest`, `command`, `composite`). |
| `storage` | `database` | `.dream_rsi/dream_rsi.sqlite` | Path to SQLite persistence store. |

---

## Model Context Protocol (MCP) Integration

DreamLocalRsi exposes a JSON-RPC 2.0 STDIO MCP server for AI assistants (Antigravity, Claude Desktop, Cursor, VS Code).

### Exposed Tools

| Tool Name | Description |
| :--- | :--- |
| `dream_rsi_start_task` | Launches online exploration on a target coding task with sandboxing and evaluation. |
| `dream_rsi_get_tree` | Inspects the active discovery tree, branch hierarchy, and node scores. |
| `dream_rsi_get_best_attempt` | Retrieves the highest-scoring attempt, metrics, and changed files. |
| `dream_rsi_run_dreaming` | Triggers offline replay dreaming across historical trees to evolve the policy. |
| `dream_rsi_benchmark` | Runs a comparative benchmark across baseline exploration strategies. |
| `dream_rsi_status` | Shows database statistics, tree/node counts, and the active exploration policy. |

### MCP Client Configuration

```json
{
  "mcpServers": {
    "dream-rsi": {
      "command": "dream-rsi-mcp",
      "args": []
    }
  }
}
```

Or run directly via module:

```json
{
  "mcpServers": {
    "dream-rsi": {
      "command": "python3",
      "args": ["-m", "dream_rsi.cli", "mcp"]
    }
  }
}
```

---

## Documentation & Changelog

- Documentation site: [https://dumbodhruvi.github.io/DreamLocalRsi/](https://dumbodhruvi.github.io/DreamLocalRsi/)
- Release history: [CHANGELOG.md](CHANGELOG.md)
- End-to-end self-improvement loop test: [tests/test_integration.py](tests/test_integration.py)

---

## License

This project is licensed under the [MIT License](LICENSE).
