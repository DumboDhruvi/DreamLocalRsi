"""Unit tests for the Dream-RSI Model Context Protocol (MCP) STDIO server."""

from __future__ import annotations

import json
import os
import subprocess
import sys

from dream_rsi.mcp_server import TOOLS, handle_tool_call


def test_mcp_tool_schemas():
    names = {tool["name"] for tool in TOOLS}
    expected = {
        "dream_rsi_start_task",
        "dream_rsi_get_tree",
        "dream_rsi_get_best_attempt",
        "dream_rsi_run_dreaming",
        "dream_rsi_benchmark",
        "dream_rsi_status",
    }
    assert expected == names
    for tool in TOOLS:
        assert "description" in tool
        assert tool["inputSchema"]["type"] == "object"


def test_mcp_lifecycle_offline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "test_dummy.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")

    # Status before any runs
    status_empty = handle_tool_call("dream_rsi_status", {})
    assert status_empty["status"] == "success"
    assert status_empty["total_trees"] == 0

    # Missing required arg returns structured error
    err_res = handle_tool_call("dream_rsi_start_task", {})
    assert err_res["status"] == "error"

    # Unknown tool returns structured error
    unk_res = handle_tool_call("dream_rsi_nonexistent", {})
    assert unk_res["status"] == "error"

    # Start task with mock agent
    start_res = handle_tool_call(
        "dream_rsi_start_task",
        {
            "task": "Verify MCP exploration",
            "workspace": str(tmp_path),
            "agent": "mock",
            "evaluator": "pytest",
            "max_rounds": 1,
            "max_calls": 1,
        },
    )
    assert start_res["status"] == "success"
    tree_id = start_res["tree_id"]
    assert tree_id

    # Inspect tree (also verify dot-name normalization)
    tree_res = handle_tool_call("dream_rsi.get_tree", {"tree_id": tree_id})
    assert tree_res["status"] == "success"
    assert tree_res["tree_id"] == tree_id
    assert len(tree_res["nodes"]) >= 1

    # Get best attempt
    best_res = handle_tool_call("dream_rsi_get_best_attempt", {"tree_id": tree_id})
    assert best_res["status"] == "success"
    assert best_res["best_node"]["score"] == 1.0

    # Run offline dreaming
    dream_res = handle_tool_call("dream_rsi_run_dreaming", {"candidates": 4, "margin": 0.001})
    assert dream_res["status"] == "success"
    assert dream_res["candidates_evaluated"] >= 1


def test_mcp_stdio_jsonrpc_handshake(tmp_path):
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "ping", "params": {}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "dream_rsi_status", "arguments": {}}},
    ]
    payload = "\n".join(json.dumps(r) for r in requests) + "\n"
    env = dict(os.environ)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = repo_root

    proc = subprocess.run(
        [sys.executable, "-m", "dream_rsi.mcp_server"],
        input=payload,
        text=True,
        capture_output=True,
        cwd=str(tmp_path),
        env=env,
        timeout=15,
        check=True,
    )
    lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    assert len(lines) == 4  # notifications/initialized produces no response
    assert lines[0]["result"]["serverInfo"]["name"] == "dream-local-rsi"
    assert len(lines[1]["result"]["tools"]) == len(TOOLS)
    assert lines[2]["result"] == {}
    assert lines[3]["result"]["isError"] is False
    assert lines[3]["result"]["status"] == "success"


def test_mcp_stdio_edge_cases(tmp_path):
    lines_in = [
        "{invalid json",
        json.dumps([1, 2]),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 7}}),
        json.dumps({"jsonrpc": "2.0", "method": "custom/notify"}),
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": None}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "resources/list", "params": None}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "dream_rsi_status", "arguments": None}}),
    ]
    payload = "\n".join(lines_in) + "\n"
    env = dict(os.environ)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = repo_root

    proc = subprocess.run(
        [sys.executable, "-m", "dream_rsi.mcp_server"],
        input=payload,
        text=True,
        capture_output=True,
        cwd=str(tmp_path),
        env=env,
        timeout=15,
        check=True,
    )
    resps = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    assert len(resps) == 5
    assert resps[0]["error"]["code"] == -32700
    assert resps[1]["error"]["code"] == -32600
    assert resps[2]["id"] == 1
    assert resps[3]["error"]["code"] == -32601
    assert resps[4]["id"] == 3
    assert resps[4]["result"]["status"] == "success"


def test_mcp_dream_rsi_home_env(tmp_path, monkeypatch):
    home_dir = tmp_path / "custom_home"
    monkeypatch.setenv("DREAM_RSI_HOME", str(home_dir))
    status = handle_tool_call("dream_rsi_status", {})
    assert status["status"] == "success"
    assert status["database"] == str(home_dir / "dream_rsi.sqlite")
    assert (home_dir / "dream_rsi.sqlite").exists()
