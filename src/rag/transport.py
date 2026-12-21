"""Local MCP stdio client with a single deadline for the entire conversation."""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time


PACKAGE = Path(__file__).resolve().parents[1]
PROTOCOLS = ("2025-06-18", "2025-11-25", "2025-03-26", "2024-11-05")


class ToolError(RuntimeError):
    pass


class Client:
    def __init__(self, config_path, service, deadline):
        self.deadline = deadline
        self.seq = 0
        self.inbox = queue.Queue()
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "rag.mcp", "--config", str(Path(config_path).resolve()), service],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=PACKAGE, env=env, encoding="utf-8", errors="strict", bufsize=1,
        )
        self.reader = threading.Thread(target=self._receive, daemon=True)
        self.reader.start()
        try:
            hello = self.request("initialize", {
                "protocolVersion": PROTOCOLS[0], "capabilities": {},
                "clientInfo": {"name": "local-rag-python", "version": "1.0"},
            })
            if hello.get("protocolVersion") not in PROTOCOLS:
                raise ToolError("MCP server negotiated an unsupported version")
            self.send({"method": "notifications/initialized"})
            self.tools = {t["name"] for t in self.request("tools/list", {})["tools"]}
        except BaseException:
            self.close()
            raise

    def _receive(self):
        try:
            for line in self.proc.stdout:
                self.inbox.put(json.loads(line))
        except (OSError, UnicodeError, ValueError) as exc:
            self.inbox.put(ToolError(f"Invalid MCP stream: {type(exc).__name__}"))
        finally:
            self.inbox.put(ToolError("MCP process closed its stream"))

    def send(self, message):
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", **message}, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def request(self, method, params):
        self.seq += 1
        self.send({"id": self.seq, "method": method, "params": params})
        while True:
            try:
                value = self.inbox.get(timeout=max(0, self.deadline - time.monotonic()))
            except queue.Empty:
                raise TimeoutError("MCP deadline exceeded") from None
            if isinstance(value, Exception):
                raise value
            if value.get("id") != self.seq:
                continue
            if "error" in value:
                raise ToolError(str(value["error"].get("message", "MCP request failed")))
            return value["result"]

    def call(self, name, arguments):
        if name not in self.tools:
            raise ToolError(f"Tool was not advertised: {name}")
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        content = result.get("content") or []
        first = next((item["text"] for item in content if item.get("type") == "text"), "")
        if result.get("isError"):
            raise ToolError(first[:500] or f"Tool failed: {name}")
        if "structuredContent" in result:
            return result["structuredContent"]
        try:
            return json.loads(first)
        except ValueError:
            raise ToolError(f"Tool returned invalid JSON: {name}") from None

    def close(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.reader.join(timeout=1)
        self.proc.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
