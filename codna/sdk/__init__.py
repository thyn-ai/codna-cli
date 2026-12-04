"""Codna Python Coding-Agent SDK (`from codna.sdk import Agent, CustomTool, EvalSuite`).

Drives either:
1. Local/remote `codna-sidecar` (`/v1/sessions`, `/v1/sessions/:id/turns`, `/v1/sessions/:id/events`,
   `/v1/sessions/:id/steer`, `/sessions/:id/abort`, `/v1/sessions/:id/summarize`), OR
2. Durable `codna serve` Run API (`/runs`, `/runs/:id/events`, `/runs/:id/steer`, `/runs/:id/cancel`),

with unified sync (`Agent`, `AgentRun`) and async (`AsyncAgent`, `AsyncAgentRun`) interfaces,
in-process `CustomTool` callbacks (served over an ephemeral `127.0.0.1` loopback JSON-RPC MCP HTTP
server and/or inline tool-ask dispatch), and pluggable `FileSystem` (`RealFileSystem`, `VirtualFileSystem`).
"""
from __future__ import annotations

from codna.eval_cli import (
    EvalCase,
    EvalSuite,
    EvalSuiteReport,
    called_tool,
    define_eval,
    exit_code_zero,
    file_contains,
    hillclimb_eval_suite,
    max_cost_usd,
    max_turns,
    not_called_tool,
    output_matches,
    rubric_judge,
    run_eval_suite,
)
from codna.sdk.agent import (
    Agent,
    AgentEvent,
    AgentMode,
    AgentResult,
    AgentRun,
    AgentSdkError,
    AsyncAgent,
    AsyncAgentRun,
)
from codna.sdk.tools import (
    CustomTool,
    FileSystem,
    LoopbackMcpToolServer,
    RealFileSystem,
    VirtualFileSystem,
)

__all__ = [
    "Agent",
    "AgentEvent",
    "AgentMode",
    "AgentResult",
    "AgentRun",
    "AgentSdkError",
    "AsyncAgent",
    "AsyncAgentRun",
    "CustomTool",
    "EvalCase",
    "EvalSuite",
    "EvalSuiteReport",
    "FileSystem",
    "LoopbackMcpToolServer",
    "RealFileSystem",
    "VirtualFileSystem",
    "called_tool",
    "define_eval",
    "exit_code_zero",
    "file_contains",
    "hillclimb_eval_suite",
    "max_cost_usd",
    "max_turns",
    "not_called_tool",
    "output_matches",
    "rubric_judge",
    "run_eval_suite",
]
