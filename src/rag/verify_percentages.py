"""Host-callable percentage check. The launcher owns the config and source scope."""
import json
import time

from .percentage_facts import check_percentages, located_lines
from .scope import SHA, compile_scope
from .transport import Client, ToolError


def verify(config_path,config,scope,stream,remaining_reads=None,remaining_ms=None):
    report = {"check":"percentage_bindings","reads_used":0}
    limit = min(12,config["tool_limit"])
    timeout_ms = config["timeout"]*1000
    if remaining_reads is not None:
        limit = min(limit,remaining_reads)
    if remaining_ms is not None:
        timeout_ms = min(timeout_ms,remaining_ms)
    deadline = time.monotonic()+timeout_ms/1000
    try:
        if limit<1 or timeout_ms<=0:
            raise ValueError("no remaining read or time budget")
        if not isinstance(scope,dict):
            raise ValueError("launch scope must be an object")
        bounds = compile_scope(scope)
        raw = stream.read(16385)
        if len(raw)>16384:
            raise ValueError("request exceeds 16384 bytes")
        data = json.loads(raw)
        if not isinstance(data,dict) or set(data)!={"claim","evidence"}:
            raise ValueError("expected only claim and evidence")
        claim = data["claim"]
        anchors = data["evidence"]
        if not isinstance(claim,str) or not 1<=len(claim.strip())<=2000:
            raise ValueError("claim must contain 1..2000 characters")
        if not isinstance(anchors,list) or not 1<=len(anchors)<=limit:
            raise ValueError("evidence count outside read budget")
        lines = 0
        for a in anchors:
            if not isinstance(a,dict) or set(a)!={"path","version","start","end"}:
                raise ValueError("evidence must contain only path, version, start and end")
            if not isinstance(a["version"],str) or not SHA.fullmatch(a["version"]) or not isinstance(a["path"],str):
                raise ValueError("expected a path and SHA-256")
            if type(a["start"])!=int or type(a["end"])!=int or not 1<=a["start"]<=a["end"]:
                raise ValueError("invalid evidence range")
            lines += a["end"]-a["start"]+1
        if lines>48:
            raise ValueError("combined evidence exceeds 48 lines")
        if time.monotonic()>=deadline:
            raise TimeoutError("verification deadline exceeded")
        witnesses = []
        with Client(config_path,"knowledge",deadline) as client:
            for a in anchors:
                if time.monotonic()>=deadline:
                    raise TimeoutError("verification deadline exceeded")
                report["reads_used"] += 1
                parent = client.call("read_source",dict(path=a["path"],expected_version=a["version"],scope=bounds,
                                                       start=a["start"],end=a["end"]))
                if any(parent.get(k)!=v for k,v in a.items()):
                    raise ValueError("requested evidence was not returned exactly")
                witnesses.extend(located_lines(parent,parent))
        status = check_percentages(claim,witnesses)
        if time.monotonic()>=deadline:
            raise TimeoutError("verification deadline exceeded")
        return (0 if status=="supported_bindings" else 2),dict(report,status=status,evidence=anchors)
    except (KeyError,ValueError,OSError,ToolError,RecursionError) as exc:
        return 1,dict(report,status="invalid",reason=str(exc)[:300])
