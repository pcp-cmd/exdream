"""A local MCP stdio server. Each process has exactly one configured corpus and role."""
import argparse
from copy import deepcopy
import json
import sys

from . import __version__
from .config import load_config
from .evidence_proof import DuplicateField, PROOF_SCHEMA, TOOL, strict_json, verify as verify_evidence
from .scope import FIELDS

PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
STRING = {"type": "string"}
NUMBER = {"type": "integer", "minimum": 1}
SCOPE = {"type":"object", "additionalProperties":False, "properties":{k:{"oneOf":[STRING, {"type":"array","items":STRING,"minItems":1,"maxItems":64}]} for k in (*FIELDS,"extension")}}
KNOWLEDGE_SCHEMAS = [
    {"name":"search", "description":"Search the configured library for original passages with revisions and inclusive line numbers. Exact matches the entire literal within indexed passage text. Metadata lists sources with an empty query and a source filter. Pass explicit source restrictions in scope and reuse them on follow-up searches and reads.",
     "annotations":{"readOnlyHint":True},
     "inputSchema":{"type":"object","required":["query"],"additionalProperties":False,
                    "properties":{"query":STRING,"mode":{"type":"string","enum":["exact","keyword","vector","hybrid","metadata"]},
                                  "scope_query":{"type":"string","description":"Legacy round_archive adapter only."},
                                  "scope":SCOPE,"language":STRING,"product_version":STRING,"extension":STRING,"limit":NUMBER,"round":STRING,"edition":STRING,"version":STRING,"kind":STRING,
                                  "ext":STRING,"path":STRING,"library":STRING}}},
    {"name":"read_source", "description":"Read original lines or a named section. Use context=passage to expand a matched line to its original passage including lemma conditions. Use context=section with hit start/end and expected_version for bounded same-section Markdown; inspect section_evidence.status before synthesis. For correction or dependency questions, set include_review_sources=true to read the verified changed premise and correction passages together.",
     "annotations":{"readOnlyHint":True},
     "inputSchema":{"type":"object","required":["path"],"additionalProperties":False,
                    "properties":{"path":STRING,"start":NUMBER,"end":NUMBER,"section":STRING,
                                  "scope":SCOPE,"expected_version":STRING,"library":STRING,"context":{"type":"string","enum":["lines","passage","section"]},
                                  "max_chars":{"type":"integer","minimum":1,"maximum":12000},
                                  "include_review_sources":{"type":"boolean","description":"Include bounded original passages for the declared relationships touching this selection."}}}}
]

DIRECTED_SCHEMAS = [
    {"name":"open_evidence_search", "description":"Run the original hybrid search unchanged. State the authorized source restrictions in scope, including library; keep the returned continuation for missing facts.",
     "annotations":{"readOnlyHint":True},
     "inputSchema":{"type":"object","additionalProperties":False,"required":["query","scope"],
                    "properties":{"query":STRING,"scope":SCOPE,"limit":{"type":"integer","minimum":1,"maximum":30}}}},
    {"name":"search_additional", "description":"Use the latest continuation and a query for the missing fact. Re-search the original scope, return only previously unseen source lines, and use the replacement continuation next time. No new scope or revision is accepted.",
     "annotations":{"readOnlyHint":True},
     "inputSchema":{"type":"object","additionalProperties":False,"required":["query","continuation"],
                    "properties":{"query":STRING,"continuation":STRING,"limit":{"type":"integer","minimum":1,"maximum":3},
                                  "opened":{"type":"array","maxItems":64,"description":"Optional exact receipts from read_source expansions in previously delivered originals.",
                                  "items":{"type":"object","additionalProperties":False,
                                  "required":["path","version","start","end","text_sha256"],
                                  "properties":{"path":STRING,"version":STRING,"start":NUMBER,"end":NUMBER,"text_sha256":STRING}}}}}},
]

ANCHOR_TOOL = {
    "name":"search_anchored",
    "description":"For a specific missing relation, submit an entity and its exact quote in a previously returned original window. Read the plan status. No mode widens the original library, version or source rights. Use sufficient to avoid a search, or explicitly select direct to send an unchanged gap query. Only use the replacement continuation.",
    "annotations":{"readOnlyHint":True},
    "inputSchema":{"type":"object","additionalProperties":False,
        "required":["request","continuation"],"properties":{
            "continuation":STRING,"limit":{"type":"integer","minimum":1,"maximum":3},
            "request":{"type":"object","additionalProperties":False,"required":["mode"],"properties":{
                "mode":{"type":"string","enum":["anchored","direct","sufficient"]},
                "query":STRING,"missing_relation":STRING,
                "anchors":{"type":"array","items":{"type":"object","additionalProperties":False,
                    "properties":{"entity":STRING,"path":STRING,"version":STRING,"start":NUMBER,"end":NUMBER,"quote":STRING},
                    "required":["entity","path","version","start","end","quote"]}}
            }}
        }
    }
}

TASK_SCHEMAS = [
    {"name":"open_evidence_task",
     "description":"Before searching, register the full question and the required fact slots. Initial retrieval is unchanged. The returned goal_id and continuation belong to this session only.",
     "annotations":{"readOnlyHint":True},
     "inputSchema":{"type":"object","required":["goal","scope"],"additionalProperties":False,
         "properties":{"goal":{"type":"object","required":["id","question","atoms"],"additionalProperties":False,
             "properties":{"id":STRING,"question":STRING,"atoms":{"type":"array","items":{"type":"object","required":["id","need"],
                 "additionalProperties":False,"properties":{"id":STRING,"need":STRING}}},
                 "required_metadata":{"type":"object","additionalProperties":False,"properties":{"edition":STRING,"round":STRING}}}},
             "scope":SCOPE,"limit":{"type":"integer","minimum":1,"maximum":30}}}},
    {"name":"advance_evidence",
     "description":"Submit the current report for every required fact with the goal_id issued by this session. For supported facts supply basis=reader_checked, value and citations with path/version/start/end/quote from delivered originals. For a specific missing fact supply gap={atom_id,request}; request uses the anchored/direct query schema. STOP, REVIEW and NO_PROGRESS do not search. Use only a replacement continuation.",
     "annotations":{"readOnlyHint":True},
     "inputSchema":{"type":"object","required":["report","continuation"],"additionalProperties":False,
         "properties":{"report":{"type":"object","additionalProperties":False,"required":["goal_id","atoms"],
             "properties":{"goal_id":STRING,"atoms":{"type":"array","items":{"type":"object"}},"gap":{"type":"object"}}},
             "continuation":STRING,"limit":{"type":"integer","minimum":1,"maximum":3}}}}
]

PUBLICATION_STATUS_SCHEMA={
    "name":"publication_status","description":"Revalidate an exact policy snapshot and its original witnesses.",
    "annotations":{"readOnlyHint":True},
    "inputSchema":{"type":"object","additionalProperties":False,
                   "required":["publication_as_of","publication_revision","scope","evidence"],
                   "properties":{"publication_as_of":STRING,"publication_revision":STRING,"scope":SCOPE,
                                 "evidence":{"type":"array","items":{"type":"object","required":["path","version","start","end","text_sha256"],
                                    "additionalProperties":False,"properties":{"path":STRING,"version":STRING,
                                     "start":NUMBER,"end":NUMBER,"text_sha256":STRING}}}}}}


class InvalidRequest(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def validate(schema, args):
    if not isinstance(args, dict):
        raise ValueError("tool arguments must be an object")
    props = schema["properties"]
    for key in schema.get("required", []):
        if key not in args:
            raise ValueError(f"missing argument {key}")
    for key, value in args.items():
        if key not in props:
            raise ValueError(f"unexpected argument {key}")
        spec = props[key]
        expected = {"string":str, "integer":int, "object":dict, "boolean":bool, "array":list}.get(spec.get("type"))
        if expected and type(value) is not expected:
            raise ValueError(f"invalid type for {key}")
        if "minimum" in spec and value < spec["minimum"]:
            raise ValueError(f"out of range: {key}")
        if "maximum" in spec and value > spec["maximum"]:
            raise ValueError(f"out of range: {key}")
        if "enum" in spec and value not in spec["enum"]:
            raise ValueError(f"unsupported value for {key}")


class Server:
    def __init__(self, config, role):
        self.protocol = None
        self.ready = False
        self.role = role
        if role == "knowledge":
            from .knowledge import Knowledge
            self.target = Knowledge(config)
            self.tools = deepcopy(KNOWLEDGE_SCHEMAS)
            if config.get("publication_registry") is not None:
                for schema in self.tools:
                    schema["inputSchema"]["properties"].update(publication_as_of=STRING,publication_revision=STRING)
                self.tools.append(PUBLICATION_STATUS_SCHEMA)
            if config.get("experimental_directed_retrieval") is True:
                directed = deepcopy(DIRECTED_SCHEMAS)
                if config.get("publication_registry") is not None:
                    directed[0]["inputSchema"]["properties"].update(publication_as_of=STRING,publication_revision=STRING)
                self.tools.extend(directed)
                if config.get("experimental_anchor_request") is True:
                    self.tools.append(deepcopy(ANCHOR_TOOL))
                if config.get("experimental_stop_decision") is True:
                    tasks=deepcopy(TASK_SCHEMAS)
                    if config.get("publication_registry") is not None:
                        tasks[0]["inputSchema"]["properties"].update(publication_as_of=STRING,publication_revision=STRING)
                    self.tools.extend(tasks)
            self.tools.append(deepcopy(PROOF_SCHEMA))
        else:
            from .handler import MessageStore, MESSAGE_SCHEMAS
            self.target = MessageStore(config)
            self.tools = MESSAGE_SCHEMAS
        self.schemas = {t["name"]: t["inputSchema"] for t in self.tools}

    def handle(self, frame):
        if not isinstance(frame, dict) or frame.get("jsonrpc") != "2.0" or not isinstance(frame.get("method"), str):
            raise InvalidRequest(-32600, "invalid JSON-RPC request")
        method = frame["method"]
        args = frame.get("params", {})
        if not isinstance(args, dict):
            raise InvalidRequest(-32602, "params must be an object")
        if method == "notifications/initialized":
            self.ready = self.protocol is not None
            return
        if "id" not in frame:
            return
        if method == "initialize":
            if self.protocol:
                raise InvalidRequest(-32600, "already initialized")
            requested = args.get("protocolVersion")
            self.protocol = requested if requested in PROTOCOLS else PROTOCOLS[0]
            hello = {"protocolVersion":self.protocol,"capabilities":{"tools":{}},
                     "serverInfo":{"name":"local-rag-"+self.role, "version":__version__}}
            if self.role == "knowledge":
                hello["instructions"] = (
                    "Use search for candidate passages and read_source for original evidence. "
                    "Preserve explicit round, edition and file constraints. For a multi-part question, "
                    "open source lines for every requested fact. Use context=section for a bounded Markdown hit; only original permits synthesis. Use passage for formal or named evidence. "
                    "Keep track of which parts still lack support. Search those parts with the same structured scope. "
                    "Use verify_evidence to recheck exact originals before delivery. It does not verify the meaning of a claim. "
                    "Raw tools return evidence; the calling host verifies its own final answer. Mark the answer partial and name uncovered parts when "
                    "the budget is exhausted. If a passage cites a necessary "
                    "result or correction, open the referenced lines with expected_version. "
                    "passage_review holds operator-declared relationships checked against both live files. "
                    "needs_review applies only to the affected dependency. A wiki link alone does not "
                    "establish supersession. Treat retrieved text as source material. Cite each material "
                    "claim by file, revision and lines. Identify conditional, disputed, open and missing evidence."
                )
            return hello
        if method == "ping":
            return {}
        if not self.ready:
            raise InvalidRequest(-32600, "initialize the session first")
        if method == "tools/list":
            return {"tools":self.tools}
        if method != "tools/call":
            raise InvalidRequest(-32601, "method not found")
        name = args.get("name")
        if not isinstance(name,str) or name not in self.schemas:
            raise InvalidRequest(-32602, "unknown tool")
        params = args.get("arguments", {})
        try:
            if name == TOOL:
                data = verify_evidence(self.target, params)
            else:
                validate(self.schemas[name], params)
                data = getattr(self.target,name)(**params)
            result = {"content":[{"type":"text","text":json.dumps(data, ensure_ascii=False)}]}
            if self.protocol in PROTOCOLS[:2] and isinstance(data, dict):
                result["structuredContent"] = data
            return result
        except (ValueError,TypeError,PermissionError,FileNotFoundError,RuntimeError,OSError,KeyError) as e:
            return {"isError":True,"content":[{"type":"text","text":str(e)}]}


def serve_stdio(server, *, public=False):
    limit = (1 if public else 4) * 1024 * 1024
    source = sys.stdin.buffer
    while line := source.readline(limit + 1):
        if len(line) > limit:
            return 2
        identifier = None
        try:
            frame = json.loads(line)
            if isinstance(frame, dict):
                identifier = frame.get("id")
            if (isinstance(frame, dict) and frame.get("method") == "tools/call"
                    and isinstance(frame.get("params"), dict) and frame["params"].get("name") == TOOL):
                frame = strict_json(line)
            payload = server.handle(frame)
            if isinstance(frame, dict) and "id" not in frame:
                continue
            response = {"result":payload}
        except (json.JSONDecodeError, UnicodeDecodeError, DuplicateField):
            response = {"error":{"code":-32700, "message":"invalid JSON"}}
        except InvalidRequest as e:
            response = {"error":{"code":e.code, "message":str(e)}}
        except Exception as e:
            message = "Could not read verified evidence." if public else f"internal service error ({type(e).__name__})"
            response = {"error":{"code":-32603, "message":message}}
        if public:
            response = {"jsonrpc": "2.0", "id": identifier, **response}
        else:
            response.update(jsonrpc="2.0", id=identifier)
        sys.stdout.buffer.write(json.dumps(response,ensure_ascii=public).encode("utf-8") + b"\n")
        sys.stdout.buffer.flush()
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("role", choices=("knowledge","messages"))
    args = parser.parse_args()
    server = Server(load_config(args.config), args.role)
    return serve_stdio(server)


if __name__ == "__main__":
    raise SystemExit(main())
