"""Stdlib MCP stdio bridge to Wordfactory's vendored Domicile tools."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

from ._domicile import local_tools as LT


def _paths(name: str) -> list[Path]:
    try:
        raw = json.loads(os.environ.get(name, "[]"))
        if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
            return []
        return [Path(item).resolve() for item in raw]
    except (OSError, ValueError):
        return []


def _enabled() -> list[str]:
    value = os.environ.get("DOMICILE_TOOL_PHASE", "none")
    if value in LT.PHASE_ALIASES:
        return LT.resolve_phase(value)
    names = [part.strip() for part in value.split(",") if part.strip()]
    if names and all(name in LT.PHASE_FULL for name in names):
        return LT.resolve_phase(names)
    return []


def _log(name: str, args: dict, started: float, result: str) -> None:
    path = os.environ.get("WORDFACTORY_TOOL_LOG")
    if not path:
        return
    safe_args = {key: value for key, value in args.items()
                 if key not in {"content", "old", "new"}}
    event = {"time": time.time(), "tool": name, "args": safe_args,
             "elapsed_ms": round((time.monotonic() - started) * 1000),
             "result_chars": len(result)}
    try:
        target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            stream.flush(); os.fsync(stream.fileno())
    except OSError:
        pass


def _tool_round_limit_reached() -> tuple[bool, int]:
    """Enforce the per-assignment Wordfactory tool budget for CLI adapters."""
    try:
        limit = int(os.environ.get("DOMICILE_TOOL_MAX_ROUNDS", "24"))
    except ValueError:
        return True, 0
    path = os.environ.get("WORDFACTORY_TOOL_LOG")
    if not path:
        return False, limit
    try:
        with Path(path).open(encoding="utf-8") as stream:
            used = sum(1 for line in stream if line.strip())
    except FileNotFoundError:
        used = 0
    except OSError:
        # Fail closed if we cannot verify how many tool calls have already run.
        return True, limit
    return used >= limit, limit


def _reply(request: dict) -> dict | None:
    method = request.get("method")
    request_id = request.get("id")
    if method in ("notifications/initialized", "notifications/cancelled"):
        return None
    if method == "initialize":
        version = (request.get("params") or {}).get("protocolVersion", "2024-11-05")
        result = {"protocolVersion": version,
                  "capabilities": {"tools": {"listChanged": False}},
                  "serverInfo": {"name": "wordfactory-domicile-tools", "version": "0.1.0"}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        tools = []
        for spec in LT.schemas(_enabled()):
            fn = spec.get("function", {})
            tools.append({"name": fn.get("name"),
                          "description": fn.get("description", ""),
                          "inputSchema": fn.get("parameters", {"type": "object", "properties": {}})})
        result = {"tools": tools}
    elif method == "tools/call":
        params = request.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            text = "ERROR: tool arguments must be an object"
        else:
            started = time.monotonic()
            enabled = _enabled()
            write_roots = _paths("DOMICILE_WRITE_ROOTS")
            read_roots = _paths("DOMICILE_READ_ROOTS")
            reached, limit = _tool_round_limit_reached()
            if reached:
                text = f"ERROR: Wordfactory tool-round limit reached ({limit}); finish using the results already collected."
            else:
                try:
                    text = asyncio.run(LT.dispatch(name, args, enabled,
                                                   write_roots=write_roots,
                                                   read_roots=read_roots))
                except Exception as exc:
                    text = f"ERROR: {type(exc).__name__}: {exc}"
            _log(str(name), args, started, text)
        result = {"content": [{"type": "text", "text": text}],
                  "isError": text.startswith(("ERROR:", "DENIED:"))}
    else:
        if request_id is None:
            return None
        return {"jsonrpc": "2.0", "id": request_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": request_id, "result": result} if request_id is not None else None


def main() -> int:
    for line in sys.stdin:
        request = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                continue
            response = _reply(request)
            if response is not None:
                sys.stdout.write(json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n")
                sys.stdout.flush()
        except Exception as exc:
            request_id = request.get("id") if isinstance(request, dict) else None
            if request_id is not None:
                response = {"jsonrpc": "2.0", "id": request_id,
                            "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"}}
                sys.stdout.write(json.dumps(response, separators=(",", ":")) + "\n")
                sys.stdout.flush()
            else:
                print(f"Wordfactory MCP server error: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
