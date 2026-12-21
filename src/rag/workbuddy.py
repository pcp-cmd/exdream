"""Use the installed, signed-in WorkBuddy CLI for an explicitly authorized library."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from .handler import _worker_group
from .local_model import GenerationError


def authorize(settings, library, vault, base):
    libraries = settings.get("allowed_libraries")
    grant = settings.get("authorized_vault")
    if (not isinstance(libraries, list) or library not in libraries or not isinstance(grant, str)
            or not grant or (base / grant).resolve() != vault):
        raise ValueError("WorkBuddy requires an explicit grant for this library and vault")
    if ("url" in settings or "model_file" in settings or not isinstance(settings.get("model"), str)
            or not settings["model"].strip()):
        raise ValueError("WorkBuddy uses the installed host and its own model selection")
    cli = (base / settings.get("cli", "")).resolve()
    if cli.name != "codebuddy-lite-wb.mjs" or not cli.is_file():
        raise ValueError("set local_planner.cli to the installed WorkBuddy codebuddy-lite-wb.mjs")
    settings.update(cli=str(cli), _workbuddy_library=library, _workbuddy_vault=str(vault))


def _matches(value, schema):
    kind = {"object": dict, "array": list, "string": str, "integer": int, "boolean": bool}.get(schema.get("type"))
    if kind is None or type(value) is not kind or ("enum" in schema and value not in schema["enum"]):
        return False
    if kind is dict:
        props = schema["properties"]
        return (set(schema.get("required", [])) <= value.keys() <= props.keys()
                and all(_matches(item, props[key]) for key, item in value.items()))
    if kind is list:
        return (schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", 4096)
                and all(_matches(item, schema["items"]) for item in value))
    if kind is str:
        return schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", 65536)
    if kind is int:
        return schema.get("minimum", value) <= value <= schema.get("maximum", value)
    return True


def _result(events, receipt, schema, selected_model):
    results = [e for e in events if e.get("type") == "result"]
    if len(results) != 1:
        raise GenerationError("unavailable", "WorkBuddy returned no unique terminal result")
    result = results[0]
    receipt["host_result"] = result.get("subtype")
    receipt["host_duration_ms"] = result.get("duration_ms")
    receipt["host_api_ms"] = result.get("duration_api_ms")
    cost = result.get("total_cost_usd")
    receipt["host_cost_usd"] = cost if type(cost) in (int, float) and math.isfinite(cost) and cost >= 0 else None
    if result.get("is_error") is not False or result.get("subtype") != "success" or receipt["exit_code"]:
        error = str(result.get("errors", "")) + str(result.get("result", ""))
        if "authentication required" in error.lower() or "/login" in error.lower():
            raise GenerationError("unavailable", "WorkBuddy requires sign-in in its own CLI")
        raise GenerationError("unavailable", "WorkBuddy did not complete the request")
    messages = [e.get("message", {}) for e in events if e.get("type") == "assistant"]
    if (not messages or any(b.get("type") in {"tool_use", "server_tool_use"} for m in messages
                            for b in m.get("content", [])) or result.get("num_turns") != 1):
        raise GenerationError("invalid", "WorkBuddy result was not an independent tool-free turn")
    last = messages[-1]
    receipt.update(host_message_id=last.get("id"), host_result_id=result.get("uuid"),
                   host_reported_model=last.get("model"), host_model_usage=result.get("modelUsage"))
    if last.get("stop_reason") not in (None, "end_turn", "stop") or result.get("stop_reason") not in (None, "end_turn", "stop"):
        raise GenerationError("invalid", "incomplete WorkBuddy response")
    model = last.get("model")
    model_usage = result.get("modelUsage") or {}
    if not model or model == "auto":
        model = next(iter(model_usage)) if len(model_usage) == 1 else None
    if not model or model == "auto" or (selected_model != "auto" and selected_model != model):
        raise GenerationError("invalid", "WorkBuddy returned no matching actual model identity")
    usage = result.get("usage") or {}
    prompt, completion = usage.get("input_tokens"), usage.get("output_tokens")
    if type(prompt) is not int or prompt < 0 or type(completion) is not int or completion <= 0:
        raise GenerationError("invalid", "WorkBuddy did not attest model token usage")
    request_id = last.get("id") or result.get("uuid")
    if not isinstance(request_id, str) or not request_id:
        raise GenerationError("invalid", "WorkBuddy did not identify the generation")
    receipt.update(request_id=request_id, session_id=result.get("session_id"), actual_model=model,
                   finish_reason=last.get("stop_reason") or result.get("stop_reason"),
                   usage=dict(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt+completion),
                   host_usage=usage)
    output = json.loads(result["result"])
    message_text = "".join(block["text"] for block in last.get("content", []) if block.get("type") == "text")
    if not message_text or json.loads(message_text) != output:
        raise GenerationError("invalid", "WorkBuddy final result does not match its assistant message")
    if not _matches(output, schema):
        raise GenerationError("invalid", "WorkBuddy output does not match the requested JSON schema")
    return output


def complete(settings, system, data, schema, deadline, log):
    if not settings.get("_workbuddy_vault") or settings.get("_workbuddy_library") not in settings.get("allowed_libraries", []):
        raise GenerationError("unavailable", "WorkBuddy library has no export grant")
    remaining = min(float(settings.get("timeout", 75)), deadline - time.monotonic() - 2)
    if remaining <= 0:
        raise GenerationError("timeout", "no WorkBuddy time remaining")
    node = shutil.which("node")
    if not node:
        raise GenerationError("unavailable", "WorkBuddy requires Node.js")
    packet = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    instruction = system + "\nReturn only JSON matching this schema: " + json.dumps(schema, separators=(",", ":"))
    cmd = [node, settings["cli"], "-p", "--model", settings["model"], "--tools", "", "--strict-mcp-config",
           "--mcp-config", '{"mcpServers":{}}', "--setting-sources", "", "--no-session-persistence",
           "--permission-mode", "dontAsk", "--max-turns", "1", "--output-format", "stream-json",
           "--verbose", "--system-prompt", instruction]
    receipt = dict(provider="workbuddy", requested_model=settings["model"], started_ns=time.monotonic_ns(),
                   prompt_sha256=hashlib.sha256((instruction+"\n"+packet).encode()).hexdigest(),
                   request_context_chars=len(packet))
    log.append(receipt)
    started = time.monotonic()
    env = dict(os.environ, CODEBUDDY_CODE_DISABLE_AUTO_MEMORY="1", CODEBUDDY_CODE_DISABLE_BACKGROUND_TASKS="1",
               CODEBUDDY_CODE_MAX_OUTPUT_TOKENS=str(int(settings.get("max_tokens", 800))),
               DISABLE_AUTOUPDATER="1", DISABLE_TELEMETRY="1", DISABLE_ERROR_REPORTING="1")
    # An inherited test bridge or custom API redirect must not replace the
    # configured native host. Keep the normal user's own WorkBuddy sign-in.
    for name in ("CODEBUDDY_BASE_URL", "CODEBUDDY_MODEL", "CODEBUDDY_SMALL_FAST_MODEL",
                 "CODEBUDDY_BIG_SLOW_MODEL", "ANTHROPIC_BASE_URL", "OPENAI_BASE_URL"):
        env.pop(name, None)
    try:
        with tempfile.TemporaryDirectory(prefix="rag-workbuddy-") as workspace:
            proc = subprocess.Popen(cmd, cwd=workspace, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, env=env, start_new_session=os.name != "nt",
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            with _worker_group(proc) as terminate:
                try:
                    stdout, _ = proc.communicate(packet.encode("utf-8"), timeout=remaining)
                except subprocess.TimeoutExpired:
                    terminate()
                    proc.communicate()
                    raise GenerationError("timeout", "WorkBuddy exceeded its deadline") from None
        receipt["exit_code"] = proc.returncode
        if len(stdout) > 2_000_000:
            raise GenerationError("invalid", "WorkBuddy returned too much output")
        events = [json.loads(line) for line in stdout.splitlines() if line.strip()]
        return _result(events, receipt, schema, settings["model"])
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise GenerationError("invalid", "invalid WorkBuddy process or response") from exc
    finally:
        receipt["elapsed_ms"] = round(1000 * (time.monotonic() - started))
