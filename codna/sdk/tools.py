"""CustomTool definitions, Loopback MCP HTTP tool server, and FileSystem abstractions for `codna.sdk`."""
from __future__ import annotations

import inspect
import json
import os
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Protocol, Sequence

__all__ = [
    "CustomTool",
    "FileSystem",
    "LoopbackMcpToolServer",
    "RealFileSystem",
    "VirtualFileSystem",
]

ToolHandlerFn = Callable[[Mapping[str, Any]], Any | Awaitable[Any]]


@dataclass(frozen=True)
class CustomTool:
    """Typed in-process custom tool definition exposed to the Codna coding agent."""

    name: str
    description: str
    input_schema: Mapping[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}, "additionalProperties": True}
    )
    handler: ToolHandlerFn = field(default=lambda _args: "")

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("CustomTool.name must be non-empty")
        if not self.description or not self.description.strip():
            raise ValueError(f"CustomTool({self.name!r}) requires a non-empty description")

    def to_mcp_tool_descriptor(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": dict(self.input_schema),
        }

    def invoke_sync(self, arguments: Mapping[str, Any]) -> str:
        res = self.handler(dict(arguments))
        if inspect.isawaitable(res):
            import asyncio

            res = asyncio.run(res)  # type: ignore[arg-type]
        if isinstance(res, str):
            return res
        return json.dumps(res, sort_keys=True)

    async def invoke_async(self, arguments: Mapping[str, Any]) -> str:
        res = self.handler(dict(arguments))
        if inspect.isawaitable(res):
            res = await res
        if isinstance(res, str):
            return res
        return json.dumps(res, sort_keys=True)


class FileSystem(Protocol):
    """Pluggable real or virtual file system abstraction for `codna.sdk.Agent`."""

    def read_text(self, path: str) -> str: ...
    def write_text(self, path: str, content: str) -> None: ...
    def exists(self, path: str) -> bool: ...
    def list_files(self, directory: str = ".") -> list[str]: ...


class RealFileSystem:
    """Sandboxed host filesystem rooted at `root_dir` preventing path traversal outside `root_dir`."""

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir).resolve()

    @property
    def root(self) -> Path:
        return self._root

    def _resolve_safe(self, rel_path: str) -> Path:
        cand = (self._root / rel_path).resolve()
        try:
            cand.relative_to(self._root)
        except ValueError as exc:
            raise PermissionError(f"path {rel_path!r} escapes workspace root {self._root}") from exc
        return cand

    def read_text(self, path: str) -> str:
        return self._resolve_safe(path).read_text(encoding="utf-8")

    def write_text(self, path: str, content: str) -> None:
        target = self._resolve_safe(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)

    def exists(self, path: str) -> bool:
        return self._resolve_safe(path).exists()

    def list_files(self, directory: str = ".") -> list[str]:
        base = self._resolve_safe(directory)
        if not base.is_dir():
            return []
        out: list[str] = []
        for p in sorted(base.rglob("*")):
            if p.is_file():
                out.append(p.relative_to(self._root).as_posix())
        return out


class VirtualFileSystem:
    """Deterministic in-memory `FileSystem` for isolated unit tests, evals, and dry-run previews."""

    def __init__(self, initial_files: Mapping[str, str] | None = None) -> None:
        self._lock = threading.Lock()
        self._files: dict[str, str] = {
            self._norm(k): str(v) for k, v in (initial_files or {}).items()
        }

    @staticmethod
    def _norm(path: str) -> str:
        clean = Path(path).as_posix().lstrip("./")
        if ".." in clean.split("/"):
            raise PermissionError(f"path traversal not permitted in VirtualFileSystem: {path!r}")
        return clean

    def read_text(self, path: str) -> str:
        key = self._norm(path)
        with self._lock:
            if key not in self._files:
                raise FileNotFoundError(key)
            return self._files[key]

    def write_text(self, path: str, content: str) -> None:
        key = self._norm(path)
        with self._lock:
            self._files[key] = content

    def exists(self, path: str) -> bool:
        key = self._norm(path)
        with self._lock:
            return key in self._files

    def list_files(self, directory: str = ".") -> list[str]:
        prefix = "" if directory in ("", ".", "./") else self._norm(directory).rstrip("/") + "/"
        with self._lock:
            return sorted(k for k in self._files if not prefix or k.startswith(prefix))

    def snapshot(self) -> dict[str, str]:
        with self._lock:
            return dict(self._files)


def build_filesystem_tools(fs: FileSystem) -> tuple[CustomTool, ...]:
    """Expose a pluggable `FileSystem` to the agent as deterministic custom tools."""
    return (
        CustomTool(
            name="vfs_read_file",
            description="Read UTF-8 file contents from the configured SDK FileSystem.",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            handler=lambda args: fs.read_text(str(args["path"])),
        ),
        CustomTool(
            name="vfs_write_file",
            description="Write UTF-8 file contents to the configured SDK FileSystem.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            handler=lambda args: (
                fs.write_text(str(args["path"]), str(args["content"])) or {"ok": True, "path": str(args["path"])}
            ),
        ),
        CustomTool(
            name="vfs_list_files",
            description="List files under directory in the configured SDK FileSystem.",
            input_schema={
                "type": "object",
                "properties": {"directory": {"type": "string"}},
            },
            handler=lambda args: {"files": fs.list_files(str(args.get("directory") or "."))},
        ),
    )


class LoopbackMcpToolServer:
    """Ephemeral `127.0.0.1` JSON-RPC 2.0 MCP HTTP server bridging in-process `CustomTool` callbacks."""

    def __init__(self, tools: Sequence[CustomTool]) -> None:
        self._tools: dict[str, CustomTool] = {t.name: t for t in tools}
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        if self._httpd is None:
            raise RuntimeError("LoopbackMcpToolServer is not started")
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/mcp"

    def start(self) -> str:
        if self._httpd is not None:
            return self.url
        tools_map = self._tools

        class _McpHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                try:
                    req = json.loads(raw)
                except json.JSONDecodeError:
                    self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
                    return

                rpc_id = req.get("id")
                method = str(req.get("method") or "")
                params = req.get("params") or {}

                if method == "initialize":
                    self._send_json(
                        200,
                        {
                            "jsonrpc": "2.0",
                            "id": rpc_id,
                            "result": {
                                "protocolVersion": "2024-11-05",
                                "capabilities": {"tools": {}},
                                "serverInfo": {"name": "codna-sdk-custom-tools", "version": "1.0.0"},
                            },
                        },
                    )
                    return

                if method == "tools/list":
                    self._send_json(
                        200,
                        {
                            "jsonrpc": "2.0",
                            "id": rpc_id,
                            "result": {
                                "tools": [t.to_mcp_tool_descriptor() for t in tools_map.values()],
                            },
                        },
                    )
                    return

                if method == "tools/call":
                    t_name = str(params.get("name") or "")
                    t_args = params.get("arguments") or {}
                    tool = tools_map.get(t_name)
                    if tool is None:
                        self._send_json(
                            200,
                            {
                                "jsonrpc": "2.0",
                                "id": rpc_id,
                                "error": {"code": -32601, "message": f"Unknown tool: {t_name}"},
                            },
                        )
                        return
                    try:
                        output = tool.invoke_sync(t_args if isinstance(t_args, Mapping) else {})
                        self._send_json(
                            200,
                            {
                                "jsonrpc": "2.0",
                                "id": rpc_id,
                                "result": {
                                    "content": [{"type": "text", "text": output}],
                                    "isError": False,
                                },
                            },
                        )
                    except Exception as exc:  # noqa: BLE001
                        self._send_json(
                            200,
                            {
                                "jsonrpc": "2.0",
                                "id": rpc_id,
                                "result": {
                                    "content": [{"type": "text", "text": f"Tool error: {exc}"}],
                                    "isError": True,
                                },
                            },
                        )
                    return

                self._send_json(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": rpc_id,
                        "error": {"code": -32601, "message": f"Method not found: {method}"},
                    },
                )

            def _send_json(self, status: int, body: Mapping[str, Any]) -> None:
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _McpHandler)
        httpd.daemon_threads = True
        self._httpd = httpd
        t = threading.Thread(target=httpd.serve_forever, name="codna-sdk-mcp-loopback", daemon=True)
        t.start()
        self._thread = t
        return self.url

    def close(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
